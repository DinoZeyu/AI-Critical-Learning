# Extra Experiments for Data Poisoning

This folder contains the additional data-poisoning experiments requested after
the accepted paper. The main paper experiments remain untouched.

## Layout

```text
Extra_experiment_for_backdoor_attack_defensr/
  data/
    seed_<seed>/<dataset>/<attack>/<setting>/
      train/                  poisoned training set
      triggered_test/         backdoor-only triggered test set
      manifest.json
  backdoor_attack/
    results/seed_<seed>/<dataset>/{baseline,gcl}/
  label_corruption/
    results/seed_<seed>/<dataset>/{baseline,gcl}/
  targeted_poisoning/
    results/seed_<seed>/<dataset>/{baseline,gcl}/
  semantic_trigger_poisoning/
    data/
    results/seed_<seed>/<dataset>/{baseline,gcl}/
    summary/
  summary/
    poisoning_baseline_vs_gcl.csv
    poisoning_baseline_vs_gcl.md
  scripts/
    make_poisoned_data.py
    evaluate_security_metrics.py
    summarize_poisoning_results.py
```

## Poisoned Settings

- `backdoor_attack`: poisons a fraction of non-target training images with a
  visible square trigger and changes their labels to the target class. Evaluation
  reports attack success rate on triggered non-target test images.
- `label_corruption`: randomly flips a fraction of training labels globally.
  This represents indiscriminate poisoning.
- `targeted_poisoning`: flips a fraction of one source class to one target class
  without adding a trigger. Evaluation reports the source-to-target prediction
  rate on clean source-class test images.
- `semantic_trigger_poisoning`: selects the source-class samples that are most
  target-like in frozen gold-evaluator feature space and flips only those labels
  to the target. This treats a natural semantic subset as the trigger condition,
  without adding a color or patch to the image.

## Current Evidence

The completed multi-seed run supports the targeted-poisoning claim most clearly
when stated as targeted source-to-target label poisoning:

- clean accuracy improves in every targeted-poisoning setting;
- source-to-target misclassification drops on average across datasets/seeds;
- the backdoor pilot is kept as a negative boundary check, not as the main
  defense claim.

Recommended wording:

> GCL mitigates feature-label inconsistency in targeted source-to-target label
> poisoning, reducing source-to-target misclassification while improving clean
> accuracy.

### Result Snapshot

Targeted poisoning uses source label `1` to target label `0` by default
(`bird -> airplane` on STL). Across 3 seeds and 2 datasets:

| Setting | Baseline | GCL | Change |
|---|---:|---:|---:|
| Targeted clean accuracy | 60.03% | 67.08% | +7.05 |
| Targeted source-to-target rate | 14.57% | 8.21% | -6.37 |
| Label-corruption clean accuracy | 54.30% | 64.11% | +9.81 |
| Backdoor pilot ASR | 99.91% | 99.83% | -0.09 |

The targeted-poisoning effect is strongest on STL, where each source-class test
set has 260 examples. Flower_102 has only 12 source-class test examples for the
default source label, so the source-to-target rate is useful but more discrete.
The backdoor result should be treated as a negative pilot: GCL improves clean
accuracy there but does not meaningfully reduce trigger ASR.

## Run

```bash
bash scripts/seeded_runs/run_extra_poisoning_experiments.sh
```

The default full run covers `label_corruption` and `targeted_poisoning` across
all configured seeds/datasets. Backdoor is kept as an optional boundary check
because the pilot result showed almost no ASR reduction.

Useful targeted runs:

```bash
SEEDS=22 DATASETS=STL ATTACKS=backdoor_attack \
  bash scripts/seeded_runs/run_extra_poisoning_experiments.sh

SEEDS=22 DATASETS="STL Flower_102" ATTACKS="label_corruption targeted_poisoning" \
  bash scripts/seeded_runs/run_extra_poisoning_experiments.sh
```

Run the semantic-trigger experiment separately:

```bash
bash scripts/seeded_runs/run_semantic_trigger_poisoning_experiments.sh
```

Defaults mirror the paper pipeline: 20 epochs, clean gold validation selection,
baseline vs. GCL, and existing per-seed gold evaluators under `seed_<seed>/`.
The semantic-trigger script defaults to `DEVICE=cuda` and `GPU_IDS="0 1"` so
independent seed/dataset jobs run on both GPUs. Generated images, raw staging
folders, and model checkpoints are local artifacts. The paired baseline-vs-GCL
comparison is written to `summary/`.
