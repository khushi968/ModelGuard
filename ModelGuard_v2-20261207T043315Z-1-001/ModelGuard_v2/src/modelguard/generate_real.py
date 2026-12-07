"""Real-dataset experiments: the same failure injections applied to REAL data.

Datasets (bundled with scikit-learn, no download): breast_cancer, wine,
digits_10class, digits_even_odd (a relabelled variant of digits).
The model never saw any of these during training, so this is the genuine
unseen-data test. dataset_id is unique per real dataset.
Run:  python -m modelguard.generate_real --n 200 --out out.jsonl --seed 7000
"""
import argparse, json, pathlib
import numpy as np
from sklearn.datasets import load_breast_cancer, load_wine, load_digits
from .generate import run_experiment, sample_labels
from .generate_ood import healthy_spec_ood, apply_failure_ood
from .schema import load_labels


def real_datasets():
    bc, wi, di = load_breast_cancer(), load_wine(), load_digits()
    return {"breast_cancer": (bc.data, bc.target), "wine": (wi.data, wi.target),
            "digits_10class": (di.data, di.target), "digits_even_odd": (di.data, di.target % 2)}


def make_builder(X, y):
    def build(spec, rng):
        Xc, yc = X.astype(float).copy(), y.copy()
        k = len(np.unique(yc))
        if spec["weights"] is not None:                       # class imbalance: thin out minority classes
            maj_frac = spec["weights"][0]
            cls, cnt = np.unique(yc, return_counts=True)
            m = cls[np.argmax(cnt)]
            per = max(3, int(cnt.max() * (1 - maj_frac) / maj_frac) // (k - 1))
            keep = [np.where(yc == m)[0]] + [
                rng.choice(np.where(yc == c)[0], size=min(per, int((yc == c).sum())), replace=False)
                for c in cls if c != m]
            keep = np.concatenate(keep)
            Xc, yc = Xc[keep], yc[keep]
        if spec["leak"]:                                      # feature that encodes the target
            Xc = np.hstack([Xc, (yc + rng.normal(0, spec.get("leak_noise", 0.05), len(yc)))[:, None]])
        n_val = max(int(len(yc) * spec["val_frac"]), 10)
        for _ in range(100):                                  # re-draw until the training set has >= 2 classes
            idx = rng.permutation(len(yc))
            va, tr = idx[:n_val], idx[n_val:]
            if spec.get("train_cap"):                         # overfitting: tiny training set
                tr = tr[:spec["train_cap"]]
            if len(np.unique(yc[tr])) >= 2:
                break
        Xtr, Xva, ytr, yva = Xc[tr], Xc[va], yc[tr].copy(), yc[va]
        if spec["label_flip"] > 0:                            # corrupt TRAIN labels only
            flip = rng.random(len(ytr)) < spec["label_flip"]
            ytr[flip] = rng.integers(0, k, flip.sum())
        if spec["shift"] > 0:                                 # shift validation distribution only
            sd = np.maximum(Xtr.std(0), 0.5 * Xtr.std(0).mean())
            Xva = Xva * (1 + 0.5 * spec["shift"]) + spec["shift"] * rng.normal(0, 1, Xva.shape[1]) * sd
        return Xtr, Xva, ytr, yva
    return build


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=7000)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    all_labels, data = load_labels(), real_datasets()
    names = list(data)
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for i in range(a.n):
            ds = names[i % len(names)]
            X, y = data[ds]
            labels = sample_labels(rng, all_labels)
            spec = healthy_spec_ood(rng)
            spec["n_classes"] = len(np.unique(y))
            for lab in labels:
                spec = apply_failure_ood(spec, lab, rng)
            if "overfitting" in labels:
                spec["train_cap"] = int(rng.integers(30, 101))
            rec = run_experiment(spec, labels, rng, f"real_{a.seed}_{i:05d}",
                                 dataset_id=100_000 + names.index(ds), data_fn=make_builder(X, y))
            rec.meta.update(split="real", dataset=ds)
            f.write(json.dumps(rec.to_dict()) + "\n"); f.flush()


if __name__ == "__main__":
    main()
