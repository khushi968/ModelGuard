"""Turn experiment records into model-ready arrays.

Two modalities for now:
  curves  -> (N, 6, T)  resampled per-epoch curves
  tabular -> (N, F)     hyperparameters + dataset statistics (standardised)
Targets   -> (N, L)     multi-hot labels (L = number of failure types)
"""
import numpy as np
from .schema import load_labels

T_STEPS = 64
CURVE_CHANNELS = ["log_train_loss", "log_val_loss", "train_acc", "val_acc", "acc_gap", "log_loss_gap"]
TABULAR_NAMES = ["log_n_train", "log_n_val", "n_features", "n_classes", "majority_class_frac",
                 "missing_frac", "feature_shift_score", "max_feature_target_corr",
                 "log10_lr", "log10_alpha", "log_batch_size", "epochs", "log_n_params",
                 "log_params_per_sample", "n_hidden_layers", "is_sgd"]


def _resample(x, t=T_STEPS):
    x = np.asarray(x, dtype=np.float32)
    if len(x) == 1:
        return np.full(t, x[0], dtype=np.float32)
    return np.interp(np.linspace(0, 1, t), np.linspace(0, 1, len(x)), x).astype(np.float32)


def curve_tensor(rec: dict) -> np.ndarray:
    c = rec["curves"]
    tl, vl = np.log1p(np.clip(c["train_loss"], 0, 50)), np.log1p(np.clip(c["val_loss"], 0, 50))
    ta, va = np.asarray(c["train_acc"]), np.asarray(c["val_acc"])
    chans = [tl, vl, ta, va, ta - va, vl - tl]
    return np.stack([_resample(ch) for ch in chans])           # (6, T)


def tabular_vector(rec: dict) -> np.ndarray:
    d, h = rec["dataset"], rec["hyperparams"]
    v = [np.log(d["n_train"]), np.log(max(d["n_val"], 1)), d["n_features"], d["n_classes"],
         d["majority_class_frac"], d["missing_frac"], d["feature_shift_score"], d["max_feature_target_corr"],
         np.log10(h["learning_rate"]), np.log10(h["alpha"] + 1e-8), np.log(h["batch_size"]), h["epochs"],
         np.log(h["n_params"]), np.log(h["n_params"] / d["n_train"]), len(h["hidden_layers"]),
         float(h["solver"] == "sgd")]
    return np.asarray(v, dtype=np.float32)


def label_vector(rec: dict, labels=None) -> np.ndarray:
    labels = labels or load_labels()
    return np.asarray([l in rec["labels"] for l in labels], dtype=np.float32)


def build_arrays(records):
    return dict(
        curves=np.stack([curve_tensor(r) for r in records]),
        tabular=np.stack([tabular_vector(r) for r in records]),
        y=np.stack([label_vector(r) for r in records]),
        group=np.asarray([r["dataset_id"] for r in records]),
        ids=np.asarray([r["experiment_id"] for r in records]),
    )


def split_by_group(groups, seed=0, frac=(0.7, 0.15, 0.15)):
    """Train/val/test split where all experiments of a dataset_id stay together."""
    rng = np.random.default_rng(seed)
    ug = rng.permutation(np.unique(groups))
    n1, n2 = int(len(ug) * frac[0]), int(len(ug) * (frac[0] + frac[1]))
    sets = [set(ug[:n1]), set(ug[n1:n2]), set(ug[n2:])]
    return [np.where(np.isin(groups, list(s)))[0] for s in sets]


class Standardizer:
    """Fit on TRAIN only, apply everywhere (no leakage from val/test)."""
    def fit(self, x):
        self.mu, self.sd = x.mean(0), x.std(0) + 1e-6
        return self

    def transform(self, x):
        return np.clip(np.nan_to_num((x - self.mu) / self.sd), -10, 10).astype(np.float32)
