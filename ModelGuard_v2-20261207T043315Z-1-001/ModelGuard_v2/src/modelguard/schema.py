"""Experiment record schema: the single format every module reads and writes.

One experiment = one JSON object (stored as one line in a .jsonl file).
"""
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional
import yaml, pathlib

TAXONOMY_PATH = pathlib.Path(__file__).resolve().parents[2] / "configs" / "taxonomy.yaml"


def load_labels() -> List[str]:
    with open(TAXONOMY_PATH) as f:
        return list(yaml.safe_load(f)["failures"].keys())


@dataclass
class Curves:
    """Per-epoch curves. Same length for all lists."""
    train_loss: List[float]
    val_loss: List[float]
    train_acc: List[float]
    val_acc: List[float]


@dataclass
class DatasetStats:
    n_train: int
    n_val: int
    n_features: int
    n_classes: int
    majority_class_frac: float      # of training set
    missing_frac: float
    feature_shift_score: float      # mean |mean_val - mean_train| / std_train
    max_feature_target_corr: float  # max |corr(feature, label)|, leakage signal


@dataclass
class Hyperparams:
    model: str                      # e.g. "mlp"
    hidden_layers: List[int]
    learning_rate: float
    solver: str
    alpha: float                    # L2 regularisation
    batch_size: int
    epochs: int
    n_params: int


@dataclass
class ExperimentRecord:
    experiment_id: str
    dataset_id: int                 # for dataset-level hold-out splits
    hyperparams: Hyperparams
    dataset: DatasetStats
    curves: Curves
    logs: List[str]                 # text modality (Week 4)
    labels: List[str]               # injected failures; [] means healthy
    meta: Dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    def validate(self) -> None:
        c = self.curves
        n = len(c.train_loss)
        assert n > 0 and all(len(x) == n for x in (c.val_loss, c.train_acc, c.val_acc)), "curve length mismatch"
        valid = set(load_labels())
        assert set(self.labels) <= valid, f"unknown labels {set(self.labels) - valid}"
