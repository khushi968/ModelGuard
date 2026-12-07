"""Generate labelled ML experiments by deliberately inducing failures.

Usage:
    python -m modelguard.generate --n 500 --out dataset/raw/experiments.jsonl --seed 0

Each experiment: sample a dataset + healthy config, apply 0-2 failure "recipes"
(taxonomy.yaml), train an MLP epoch by epoch, record curves, stats, logs and labels.
Labels are known by construction.
"""
import argparse, json, warnings, pathlib, itertools
import numpy as np
from sklearn.datasets import make_classification
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss

from .schema import (ExperimentRecord, Curves, DatasetStats, Hyperparams, load_labels)

LOSS_CAP = 50.0  # NaN / inf losses are recorded as this value (+ a log warning)


# ---------- 1. sample a healthy spec, then apply fault recipes ----------
def healthy_spec(rng):
    n_features = int(rng.integers(8, 31))
    return dict(
        n_samples=int(rng.integers(1500, 4001)),
        n_features=n_features,
        n_informative=max(3, int(n_features * rng.uniform(0.4, 0.8))),
        n_classes=int(rng.choice([2, 2, 3])),
        class_sep=float(rng.uniform(0.6, 1.4)),
        clusters=2,
        weights=None,
        natural_noise=float(rng.uniform(0.02, 0.08)),
        val_frac=0.3,
        hidden=[int(rng.choice([16, 32, 64])), int(rng.choice([8, 16, 32]))],
        solver="adam", lr=float(10 ** rng.uniform(-3, -2.3)), alpha=float(10 ** rng.uniform(-4, -2.5)),
        batch_size=int(rng.choice([32, 64, 128])), epochs=int(rng.integers(30, 61)),
        label_flip=0.0, leak=False, shift=0.0,
    )


def apply_failure(spec, name, rng):
    if name == "overfitting":
        spec.update(n_samples=int(rng.integers(150, 401)),
                    hidden=[int(rng.choice([128, 256])), int(rng.choice([128, 256]))],
                    alpha=0.0, epochs=int(rng.integers(60, 101)),
                    n_features=int(rng.integers(25, 41)))
        spec["n_informative"] = max(3, spec["n_features"] // 6)
        spec["class_sep"] = float(rng.uniform(0.6, 1.0))
        spec["natural_noise"] = max(spec["natural_noise"], 0.05)
    elif name == "underfitting":
        spec.update(hidden=[int(rng.integers(1, 4))], lr=float(10 ** rng.uniform(-5, -4)),
                    epochs=int(rng.integers(5, 16)), alpha=1e-2)
        spec["class_sep"] = float(rng.uniform(0.5, 0.9))
    elif name == "divergence":
        spec.update(solver="sgd", lr=float(rng.uniform(2, 50)), hidden=[64, 32])
    elif name == "class_imbalance":
        maj = float(rng.uniform(0.9, 0.98))
        spec["weights"] = [maj] + [(1 - maj) / (spec["n_classes"] - 1)] * (spec["n_classes"] - 1)
    elif name == "label_noise":
        spec["label_flip"] = float(rng.uniform(0.15, 0.4))
    elif name == "data_leakage":
        spec["leak"] = True
    elif name == "distribution_shift":
        spec["shift"] = float(rng.uniform(1.5, 3.5))
    return spec


# ---------- 2. build data ----------
def build_data(spec, rng):
    X, y = make_classification(
        n_samples=spec["n_samples"], n_features=spec["n_features"], n_informative=spec["n_informative"],
        n_redundant=0, n_classes=spec["n_classes"], n_clusters_per_class=spec["clusters"], class_sep=spec["class_sep"],
        weights=spec["weights"], flip_y=spec["natural_noise"], random_state=int(rng.integers(1 << 30)))
    if spec["leak"]:  # feature that encodes the target
        X = np.hstack([X, (y + rng.normal(0, spec.get("leak_noise", 0.05), len(y)))[:, None]])
    idx = rng.permutation(len(y))
    n_val = int(len(y) * spec["val_frac"])
    va, tr = idx[:n_val], idx[n_val:]
    Xtr, Xva, ytr, yva = X[tr], X[va], y[tr].copy(), y[va]
    if spec["label_flip"] > 0:  # corrupt TRAIN labels only
        flip = rng.random(len(ytr)) < spec["label_flip"]
        ytr[flip] = rng.integers(0, spec["n_classes"], flip.sum())
    if spec["shift"] > 0:  # shift validation distribution only
        sd = Xtr.std(0)
        Xva = Xva * (1 + 0.5 * spec["shift"]) + spec["shift"] * rng.normal(0, 1, Xva.shape[1]) * sd
    return Xtr, Xva, ytr, yva


def dataset_stats(Xtr, Xva, ytr):
    sc = StandardScaler().fit(Xtr)
    sd = Xtr.std(0)
    sd_safe = np.maximum(sd, 0.05 * sd.mean() + 1e-12)      # near-constant features must not explode the score
    shift = float(min(np.mean(np.abs(Xva.mean(0) - Xtr.mean(0)) / sd_safe), 20.0))
    with np.errstate(all="ignore"):
        corrs = [abs(np.corrcoef(Xtr[:, j], ytr)[0, 1]) for j in range(Xtr.shape[1]) if Xtr[:, j].std() > 0]
    corrs = np.nan_to_num(np.asarray(corrs, dtype=float))
    return DatasetStats(
        n_train=len(ytr), n_val=0, n_features=Xtr.shape[1], n_classes=len(np.unique(ytr)),
        majority_class_frac=float(np.bincount(ytr).max() / len(ytr)), missing_frac=0.0,
        feature_shift_score=shift, max_feature_target_corr=float(corrs.max()) if len(corrs) else 0.0), sc


# ---------- 3. train and record ----------
EVAL_ROWS = 1000  # curves are measured on <=1000-row subsamples (keeps runs fast)


def eval_split(model, X, y, classes):
    """One forward pass -> (loss, accuracy, had_nan)."""
    with np.errstate(all="ignore"):
        p = model.predict_proba(X)
    bad = not np.all(np.isfinite(p))
    p = np.nan_to_num(p, nan=0.0, posinf=0.0, neginf=0.0)
    acc = float(np.mean(classes[p.argmax(1)] == y))
    if bad:
        return LOSS_CAP, acc, True
    return float(min(log_loss(y, p, labels=classes), LOSS_CAP)), acc, False


def run_experiment(spec, labels, rng, exp_id, dataset_id, data_fn=None):
    Xtr, Xva, ytr, yva = (data_fn or build_data)(spec, rng)
    stats, sc = dataset_stats(Xtr, Xva, ytr)
    stats.n_val = len(yva)
    Xtr_s, Xva_s = sc.transform(Xtr), sc.transform(Xva)
    classes = np.arange(spec["n_classes"])
    et = rng.choice(len(ytr), size=min(len(ytr), EVAL_ROWS), replace=False)
    ev = rng.choice(len(yva), size=min(len(yva), EVAL_ROWS), replace=False)

    model = MLPClassifier(hidden_layer_sizes=tuple(spec["hidden"]), solver=spec["solver"],
                          learning_rate_init=spec["lr"], alpha=spec["alpha"],
                          batch_size=spec["batch_size"], random_state=int(rng.integers(1 << 30)))
    curves = dict(train_loss=[], val_loss=[], train_acc=[], val_acc=[])
    logs, nan_seen = [], False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for ep in range(1, spec["epochs"] + 1):
            try:
                with np.errstate(all="ignore"):
                    model.partial_fit(Xtr_s, ytr, classes=classes)
            except ValueError:  # sklearn raises when weights become inf/nan = divergence
                logs.append(f"ERROR epoch {ep}: weights became non-finite, training diverged")
                for _ in range(ep, spec["epochs"] + 1):  # pad remaining epochs
                    curves["train_loss"].append(LOSS_CAP); curves["val_loss"].append(LOSS_CAP)
                    curves["train_acc"].append(1.0 / spec["n_classes"]); curves["val_acc"].append(1.0 / spec["n_classes"])
                break
            tl, ta, n1 = eval_split(model, Xtr_s[et], ytr[et], classes)
            vl, va, n2 = eval_split(model, Xva_s[ev], yva[ev], classes)
            curves["train_loss"].append(tl); curves["val_loss"].append(vl)
            curves["train_acc"].append(ta); curves["val_acc"].append(va)
            if (n1 or n2) and not nan_seen:
                nan_seen = True
                logs.append(f"WARNING epoch {ep}: loss is NaN/inf, training unstable")
            if ep == 1 or ep % 10 == 0 or ep == spec["epochs"]:
                logs.append(f"epoch {ep}/{spec['epochs']} train_loss={tl:.4f} val_loss={vl:.4f} "
                            f"train_acc={ta:.3f} val_acc={va:.3f}")
    n_params = sum(w.size for w in model.coefs_) + sum(b.size for b in model.intercepts_)
    hp = Hyperparams(model="mlp", hidden_layers=spec["hidden"], learning_rate=spec["lr"],
                     solver=spec["solver"], alpha=spec["alpha"], batch_size=spec["batch_size"],
                     epochs=spec["epochs"], n_params=int(n_params))
    rec = ExperimentRecord(experiment_id=exp_id, dataset_id=dataset_id, hyperparams=hp, dataset=stats,
                           curves=Curves(**curves), logs=logs, labels=sorted(labels),
                           meta=dict(final_train_acc=curves["train_acc"][-1],
                                     final_val_acc=curves["val_acc"][-1]))
    rec.validate()
    return rec


def sample_labels(rng, all_labels, p_healthy=0.2, p_double=0.3):
    r = rng.random()
    if r < p_healthy:
        return []
    k = 2 if r > 1 - p_double else 1
    w = np.array([2.0 if l == "divergence" else 1.0 for l in all_labels]); w /= w.sum()
    for _ in range(50):
        combo = [str(c) for c in rng.choice(all_labels, size=k, replace=False, p=w)]
        # incompatible pairs: divergence makes most other signals meaningless
        if "divergence" in combo and k == 2:
            continue
        return combo
    return [str(rng.choice(all_labels))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--out", default="dataset/raw/experiments.jsonl")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    all_labels = load_labels()
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for i in range(a.n):
            labels = sample_labels(rng, all_labels)
            spec = healthy_spec(rng)
            for lab in labels:
                spec = apply_failure(spec, lab, rng)
            rec = run_experiment(spec, labels, rng, f"exp_{i:05d}", dataset_id=i // 10)
            f.write(json.dumps(rec.to_dict()) + "\n"); f.flush()
            if (i + 1) % 50 == 0:
                print(f"generated {i + 1}/{a.n}")


if __name__ == "__main__":
    main()
