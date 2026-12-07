"""Out-of-distribution (OOD) experiment generator.

Same failure *semantics* as generate.py, but built to break shortcuts a model could
learn from the training generator:
  - wider / different ranges (data size, features, classes up to 4, 1-3 layers, epochs)
  - decoy hyperparameters: healthy runs may use alpha=0, SGD, tiny/huge batch sizes
  - failures induced through different mechanisms (e.g. underfitting via heavy
    regularisation, divergence under Adam, noisier leakage, milder shift/imbalance)
Run:  python -m modelguard.generate_ood --n 250 --out out.jsonl --seed 900
"""
import argparse, json, pathlib
import numpy as np
from .generate import run_experiment, sample_labels
from .schema import load_labels


def healthy_spec_ood(rng):
    nf = int(rng.integers(5, 61))
    k = int(rng.choice([2, 3, 4]))
    sgd = rng.random() < 0.3                                   # decoy: healthy SGD runs
    return dict(
        n_samples=int(rng.integers(800, 4001)), n_features=nf,
        n_informative=max(3, int(nf * rng.uniform(0.3, 0.8))), n_classes=k,
        class_sep=float(rng.uniform(0.5, 1.6)), clusters=2, weights=None,
        natural_noise=float(rng.uniform(0.01, 0.10)), val_frac=float(rng.uniform(0.2, 0.4)),
        hidden=[int(rng.choice([8, 16, 32, 64, 128])) for _ in range(int(rng.integers(1, 4)))],
        solver="sgd" if sgd else "adam",
        lr=float(rng.uniform(0.01, 0.1)) if sgd else float(10 ** rng.uniform(-3.5, -2)),
        alpha=0.0 if rng.random() < 0.3 else float(10 ** rng.uniform(-5, -1)),   # decoy: healthy alpha=0
        batch_size=int(rng.choice([32, 64, 128, 256])), epochs=int(rng.integers(20, 121)),
        label_flip=0.0, leak=False, shift=0.0, leak_noise=0.05)


def apply_failure_ood(spec, name, rng):
    k = spec["n_classes"]
    if name == "overfitting":
        nf = int(rng.integers(20, 51))
        spec.update(n_samples=int(rng.integers(200, 701)), n_features=nf,
                    hidden=[int(rng.choice([64, 128, 256])) for _ in range(int(rng.integers(1, 4)))],
                    alpha=0.0 if rng.random() < 0.5 else float(10 ** rng.uniform(-6, -4.5)),
                    epochs=int(rng.integers(60, 151)))
        spec["n_informative"] = max(3, nf // int(rng.integers(4, 8)))
        spec["class_sep"] = float(rng.uniform(0.5, 1.0))
        spec["natural_noise"] = max(spec["natural_noise"], 0.05)
    elif name == "underfitting":
        if rng.random() < 0.5:   # mechanism A: tiny learning rate / few epochs
            spec.update(lr=float(10 ** rng.uniform(-5, -3.7)), epochs=int(rng.integers(4, 16)),
                        hidden=[int(rng.integers(1, 5))])
        else:                    # mechanism B: crushing regularisation + tiny net
            spec.update(alpha=float(10 ** rng.uniform(-0.5, 0.5)), hidden=[int(rng.integers(1, 3))],
                        solver="adam", lr=float(10 ** rng.uniform(-3, -2.5)))
        spec["class_sep"] = float(rng.uniform(0.5, 0.9))
    elif name == "divergence":
        if rng.random() < 0.5:
            spec.update(solver="sgd", lr=float(10 ** rng.uniform(0.2, 2.0)))
        else:
            spec.update(solver="adam", lr=float(rng.uniform(0.3, 3.0)))
    elif name == "class_imbalance":
        maj = float(rng.uniform(0.85, 0.99))
        spec["weights"] = [maj] + [(1 - maj) / (k - 1)] * (k - 1)
    elif name == "label_noise":
        spec["label_flip"] = float(rng.uniform(0.10, 0.45))
    elif name == "data_leakage":
        spec["leak"], spec["leak_noise"] = True, float(rng.uniform(0.02, 0.4))
    elif name == "distribution_shift":
        spec["shift"] = float(rng.uniform(1.0, 3.0))
    return spec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=250)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=900)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    all_labels = load_labels()
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for i in range(a.n):
            labels = sample_labels(rng, all_labels)
            spec = healthy_spec_ood(rng)
            for lab in labels:
                spec = apply_failure_ood(spec, lab, rng)
            rec = run_experiment(spec, labels, rng, f"ood_{a.seed}_{i:05d}", dataset_id=10_000 + a.seed * 1000 + i)
            rec.meta["split"] = "ood"
            f.write(json.dumps(rec.to_dict()) + "\n"); f.flush()


if __name__ == "__main__":
    main()
