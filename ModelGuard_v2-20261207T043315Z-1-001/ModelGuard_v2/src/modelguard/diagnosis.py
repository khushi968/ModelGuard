"""PyTorch multi-label diagnosis model + training / evaluation utilities."""
import json, pathlib
import numpy as np
import torch, torch.nn as nn
from sklearn.metrics import precision_recall_fscore_support, f1_score
from .schema import load_labels


class DiagnosisNet(nn.Module):
    """1D-CNN over curves + MLP over tabular features -> fused multi-label head."""
    def __init__(self, n_curve_ch=6, n_tab=16, n_labels=7, use_curves=True, use_tab=True, hidden=64, p=0.3):
        super().__init__()
        self.use_curves, self.use_tab = use_curves, use_tab
        d = 0
        if use_curves:
            self.cnn = nn.Sequential(
                nn.Conv1d(n_curve_ch, 32, 5, padding=2), nn.BatchNorm1d(32), nn.ReLU(),
                nn.Conv1d(32, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
                nn.Conv1d(64, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU())
            d += 128                                    # mean-pool (64) + max-pool (64)
        if use_tab:
            self.mlp = nn.Sequential(nn.Linear(n_tab, 64), nn.ReLU(), nn.Dropout(p),
                                     nn.Linear(64, 64), nn.ReLU())
            d += 64
        self.head = nn.Sequential(nn.Dropout(p), nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, n_labels))

    def forward(self, curves, tab):
        parts = []
        if self.use_curves:
            h = self.cnn(curves)
            parts += [h.mean(-1), h.amax(-1)]
        if self.use_tab:
            parts.append(self.mlp(tab))
        return self.head(torch.cat(parts, 1))


class CurveScaler:
    """Per-channel standardisation of curves; fit on TRAIN only."""
    def fit(self, x):
        self.mu = x.mean(axis=(0, 2), keepdims=True)
        self.sd = x.std(axis=(0, 2), keepdims=True) + 1e-6
        return self

    def transform(self, x):
        return ((x - self.mu) / self.sd).astype(np.float32)


def train_one(A, tr, va, use_curves=True, use_tab=True, seed=0, epochs=80, lr=2e-3,
              patience=12, batch=64):
    torch.manual_seed(seed); np.random.seed(seed)
    cs = CurveScaler().fit(A["curves"][tr])
    C = torch.as_tensor(cs.transform(A["curves"]))
    X = torch.as_tensor(A["tabular_std"].astype(np.float32))
    Y = torch.as_tensor(A["y"].astype(np.float32))
    model = DiagnosisNet(n_curve_ch=C.shape[1], n_tab=X.shape[1], n_labels=Y.shape[1],
                         use_curves=use_curves, use_tab=use_tab)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    loss_fn = nn.BCEWithLogitsLoss()
    trt, vat = torch.as_tensor(tr), torch.as_tensor(va)
    best, best_state, bad = 1e9, None, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(trt))
        for i in range(0, len(trt), batch):
            b = trt[perm[i:i + batch]]
            if len(b) < 2:          # BatchNorm needs more than one sample
                continue
            opt.zero_grad()
            loss_fn(model(C[b], X[b]), Y[b]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vloss = loss_fn(model(C[vat], X[vat]), Y[vat]).item()
        if vloss < best - 1e-4:
            best, bad = vloss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, cs, ep + 1


def predict_proba(model, cs, A, idx):
    model.eval()
    with torch.no_grad():
        C = torch.as_tensor(cs.transform(A["curves"][idx]))
        X = torch.as_tensor(A["tabular_std"][idx].astype(np.float32))
        return torch.sigmoid(model(C, X)).numpy()


def tune_thresholds(Y, P, grid=np.arange(0.1, 0.91, 0.05)):
    """Per-label threshold maximising F1 on VALIDATION data."""
    return np.array([max(grid, key=lambda t: f1_score(Y[:, j], P[:, j] >= t, zero_division=0))
                     for j in range(Y.shape[1])])


def metrics(Y, P):
    """Same output format as baseline.evaluate, so print_report works for both."""
    labels = load_labels()
    p, r, f, s = precision_recall_fscore_support(Y, P, zero_division=0)
    rows = {l: dict(precision=p[i], recall=r[i], f1=f[i], support=int(s[i])) for i, l in enumerate(labels)}
    return dict(per_label=rows, macro_f1=float(f.mean()),
                exact_match=float((Y == P).all(1).mean()), hamming_acc=float((Y == P).mean()))


def run_config(A, name, use_curves, use_tab, seeds=(0, 1, 2)):
    tr, va, te = A["train_idx"], A["val_idx"], A["test_idx"]
    Y = A["y"].astype(int)
    f1s, best = [], None
    for sd in seeds:
        model, cs, n_ep = train_one(A, tr, va, use_curves, use_tab, seed=sd)
        pv = predict_proba(model, cs, A, va)
        thr = tune_thresholds(Y[va], pv)
        val_f1 = metrics(Y[va], (pv >= thr).astype(int))["macro_f1"]
        rep = metrics(Y[te], (predict_proba(model, cs, A, te) >= thr).astype(int))
        f1s.append(rep["macro_f1"])
        print(f"  [{name}] seed {sd}: {n_ep} epochs | val F1 {val_f1:.3f} | test F1 {rep['macro_f1']:.3f}")
        if best is None or val_f1 > best["val_f1"]:      # pick the seed by VALIDATION, never by test
            best = dict(model=model, cs=cs, thr=thr, val_f1=val_f1, report=rep)
    best["f1s"], best["name"] = f1s, name
    return best


def save_model(res, path):
    p = pathlib.Path(path); p.mkdir(parents=True, exist_ok=True)
    m = res["model"]
    torch.save(m.state_dict(), p / "model.pt")
    json.dump(dict(labels=load_labels(), thresholds=res["thr"].tolist(),
                   curve_mu=res["cs"].mu.tolist(), curve_sd=res["cs"].sd.tolist(),
                   use_curves=m.use_curves, use_tab=m.use_tab, val_f1=res["val_f1"]),
              open(p / "meta.json", "w"), indent=2)
    print("saved to", p)


def load_model(path):
    """Load a saved model -> (model, curve_scaler, thresholds, meta)."""
    p = pathlib.Path(path)
    meta = json.load(open(p / "meta.json"))
    m = DiagnosisNet(n_curve_ch=6, n_tab=16, n_labels=len(meta["labels"]),
                     use_curves=meta["use_curves"], use_tab=meta["use_tab"])
    m.load_state_dict(torch.load(p / "model.pt", map_location="cpu"))
    m.eval()
    cs = CurveScaler()
    cs.mu = np.array(meta["curve_mu"], dtype=np.float32)
    cs.sd = np.array(meta["curve_sd"], dtype=np.float32)
    return m, cs, np.array(meta["thresholds"]), meta


def predict_records(model, cs, records, tab_mu, tab_sd):
    """Raw experiment records -> (true labels, probabilities). Uses TRAIN-set tabular stats."""
    from .features import build_arrays, Standardizer
    A = build_arrays(records)
    sc = Standardizer(); sc.mu, sc.sd = tab_mu, tab_sd          # same bounded, NaN-safe path as training
    A["tabular_std"] = sc.transform(A["tabular"])
    return A["y"].astype(int), predict_proba(model, cs, A, np.arange(len(records)))
