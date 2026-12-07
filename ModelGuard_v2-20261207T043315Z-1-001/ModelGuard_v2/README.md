# ModelGuard_v2

Diagnoses problems in ML training runs (overfitting, underfitting, divergence,
class imbalance, label noise, data leakage, distribution shift) from training
curves and dataset statistics. This is a multi-label classification task.

## Method
- A neural network (PyTorch) takes training curves and 16 tabular features.
- Trained on a mix of synthetic runs and runs from real sklearn datasets
  (breast_cancer, wine, digits) with injected failures.
- Compared against a rule-based baseline.

## Results (macro-F1 on real runs, 5 fresh shards x 200 runs)
| Setup | Macro-F1 |
|---|---|
| Original thresholds | 0.729 +/- 0.022 |
| Final (re-tuned thresholds + rules) | 0.853 +/- 0.025 |

Improvements made after the first evaluation:
1. Re-tuned thresholds. The original ones were too low and caused many false alarms.
2. Leakage rule: max_feature_target_corr >= 0.90 beat the neural net on this label.
3. Overfitting filter: keep the model's prediction only if
   acc gap >= 0.08 OR params/n_train >= 50 OR val-loss rise >= 0.05.

Plots: evaluation/plot_stages.png, plot_shards.png, plot_per_label.png
Final numbers and settings: evaluation/final_results.json

## Limitations
- Thresholds and rules were developed on real_test, then checked on fresh
  shards from the same generator, not on a different data source.
- The model was not retrained after these changes, only thresholds and rules.
- "Real" data means 4 sklearn datasets with injected failures, not logs from
  real-world projects.
- Overfitting is the weakest label (F1 about 0.7).
- The stages plot mixes numbers from real_test (first three bars) with the
  fresh-shard mean (last bar), so compare the bars loosely.

## Reproduce
Generate fresh data:
    python -m modelguard.generate_real --n 200 --seed 8123 --out dataset/raw/real_fresh.jsonl
Then load models/diagnosis_model_mixed with diagnosis.load_model and apply
the thresholds and rules from evaluation/final_results.json.

## Real-run test (14 runs on unseen datasets)
Datasets: iris, moons, circles, blobs (never used in training or tuning).
2 runs per problem type, failures created by the project's generator.
- Found the true problem: 12 of 14
- Exactly right, no extra labels: 10 of 14
- Errors: 1 overfitting read as data_leakage, 1 divergence missed,
  1 extra label_noise on a distribution_shift run,
  1 extra data_leakage on an underfitting run.
This is a small sanity check, not a precise score.

## Demo
A Gradio app (run in Colab) takes a .jsonl file of training records and prints,
for each run, the detected problems, the evidence and ranked fixes.
Note: the confidence shown is not a calibrated probability. For data_leakage
and overfitting the label is decided by rules, so it shows at least the threshold.
