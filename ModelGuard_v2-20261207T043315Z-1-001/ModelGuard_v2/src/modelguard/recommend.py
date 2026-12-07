"""Repair recommender: model probabilities -> ranked, evidence-backed fixes.

The fixes come from the structured knowledge base in configs/taxonomy.yaml.
The evidence lines are computed from the experiment itself, so every
recommendation can be traced to concrete numbers.
"""
import yaml
import numpy as np
from .schema import TAXONOMY_PATH, load_labels
from .baseline import basic_features


def _kb():
    return yaml.safe_load(open(TAXONOMY_PATH))["failures"]


def evidence(label: str, rec: dict) -> list:
    f, d, h = basic_features(rec), rec["dataset"], rec["hyperparams"]
    ev = {
        "overfitting": [
            f"train accuracy {f['train_acc']:.2f} vs validation {f['val_acc']:.2f} (gap {f['gap']:.2f})",
            f"{d['n_train']} training rows for {h['n_params']} parameters ({f['params_per_sample']:.1f} parameters per sample)",
            f"L2 regularisation alpha = {h['alpha']:g}"],
        "underfitting": [
            f"train accuracy only {f['train_acc']:.2f} (validation {f['val_acc']:.2f})",
            f"{h['n_params']} parameters, learning rate {h['learning_rate']:g}, {h['epochs']} epochs"],
        "divergence": [
            f"training loss rose in {f['up_frac'] * 100:.0f}% of epochs; final train loss {f['train_loss']:.2f}",
            f"optimiser {h['solver']} with learning rate {h['learning_rate']:g}"],
        "class_imbalance": [
            f"majority class is {d['majority_class_frac'] * 100:.0f}% of the training set",
            f"validation accuracy {f['val_acc']:.2f} may hide poor minority-class performance"],
        "label_noise": [
            f"train accuracy plateaus at {f['train_acc']:.2f} with final train loss {f['train_loss']:.2f}",
            f"train/validation gap is only {f['gap']:.2f}, so this is not a classic overfit"],
        "data_leakage": [
            f"one feature has |correlation| {d['max_feature_target_corr']:.2f} with the target",
            f"validation accuracy is {f['val_acc']:.2f}"],
        "distribution_shift": [
            f"validation feature means differ from training by {d['feature_shift_score']:.2f} standard deviations on average",
            f"train accuracy {f['train_acc']:.2f} vs validation {f['val_acc']:.2f}"],
    }
    return ev.get(label, [])


def recommend(rec: dict, probs, thresholds, top_k: int = 3) -> list:
    """Return flagged problems (most likely first), each with evidence and ranked fixes."""
    kb, labels = _kb(), load_labels()
    flagged = [(l, float(p)) for l, p, t in zip(labels, probs, thresholds) if p >= t]
    flagged.sort(key=lambda x: -x[1])
    return [dict(label=l, probability=p, definition=kb[l]["definition"],
                 evidence=evidence(l, rec), fixes=kb[l]["fixes"][:top_k]) for l, p in flagged]


def format_report(result: list) -> str:
    if not result:
        return "No failure detected: this experiment looks healthy."
    out = []
    for i, r in enumerate(result, 1):
        out.append(f"{i}. {r['label'].upper()}  (confidence {r['probability']:.0%})")
        out.append(f"   {r['definition']}")
        out += [f"   evidence: {e}" for e in r["evidence"]]
        out += [f"   fix {j}: {fx}" for j, fx in enumerate(r["fixes"], 1)]
        out.append("")
    return "\n".join(out)
