"""Rule-based baseline diagnoser + evaluation helpers.

The learned ModelGuard model must beat this. Rules are deliberately simple,
the kind of heuristics an experienced practitioner would apply by eye.
"""
import json
import numpy as np
from .schema import load_labels

THRESH = dict(gap=0.15, up_frac=0.30, shift=0.5, majority=0.85, corr=0.80, underfit_acc=0.65,
              loss_cap=50.0, noise_loss=0.45)


def basic_features(rec: dict) -> dict:
    c, d, h = rec["curves"], rec["dataset"], rec["hyperparams"]
    tl, vl, ta, va = (np.array(c[k]) for k in ("train_loss", "val_loss", "train_acc", "val_acc"))
    logs = " ".join(rec.get("logs", []))
    k = d["n_classes"]
    chance_loss = float(np.log(k))
    up_frac = float(np.mean(np.diff(tl) > 0)) if len(tl) > 1 else 0.0   # share of epochs where train loss rose
    erratic = up_frac > THRESH["up_frac"] and tl.min() > 0.7 * chance_loss
    return dict(
        train_acc=ta[-1], val_acc=va[-1], gap=ta[-1] - va[-1],
        train_loss=tl[-1], val_loss=vl[-1], up_frac=up_frac,
        diverged=bool(max(tl.max(), vl.max()) >= THRESH["loss_cap"] or "NaN" in logs
                      or "non-finite" in logs or erratic),
        majority=d["majority_class_frac"], shift=d["feature_shift_score"], corr=d["max_feature_target_corr"],
        params_per_sample=h["n_params"] / d["n_train"],
    )


def diagnose(rec: dict) -> list:
    f, T = basic_features(rec), THRESH
    out = []
    if f["diverged"]:
        return ["divergence"]  # other signals are meaningless once training blew up
    if f["corr"] > T["corr"]:
        out.append("data_leakage")
    if f["shift"] > T["shift"]:
        out.append("distribution_shift")
    if f["majority"] > T["majority"]:
        out.append("class_imbalance")
    if f["gap"] > T["gap"] and f["train_acc"] > 0.85 and f["shift"] <= T["shift"]:
        out.append("overfitting")
    if f["train_acc"] < T["underfit_acc"] and f["majority"] <= T["majority"]:
        out.append("underfitting")
    if (T["underfit_acc"] <= f["train_acc"] < 0.93 and f["train_loss"] > T["noise_loss"]
            and f["gap"] < T["gap"]):
        out.append("label_noise")
    return out


def load_jsonl(path):
    return [json.loads(l) for l in open(path)]


def evaluate(records, predict=diagnose):
    from sklearn.metrics import precision_recall_fscore_support
    labels = load_labels()
    Y = np.array([[l in r["labels"] for l in labels] for r in records], dtype=int)
    P = np.array([[l in predict(r) for l in labels] for r in records], dtype=int)
    p, r, f, s = precision_recall_fscore_support(Y, P, zero_division=0)
    rows = {l: dict(precision=p[i], recall=r[i], f1=f[i], support=int(s[i])) for i, l in enumerate(labels)}
    return dict(per_label=rows, macro_f1=float(f.mean()),
                exact_match=float((Y == P).all(1).mean()), hamming_acc=float((Y == P).mean()))


def print_report(res):
    print(f"{'label':20s} prec   rec    f1    n")
    for l, m in res["per_label"].items():
        print(f"{l:20s} {m['precision']:.2f}   {m['recall']:.2f}   {m['f1']:.2f}  {m['support']}")
    print(f"\nmacro-F1 {res['macro_f1']:.3f} | exact-match {res['exact_match']:.3f} | hamming-acc {res['hamming_acc']:.3f}")
