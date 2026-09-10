# Semantic-Trigger Poisoning

This experiment tests a natural semantic-feature trigger rather than a synthetic
pixel trigger. Images are not patched or recolored. Instead, the attack selects
source-class images that are naturally most similar to the target class in a
frozen gold evaluator feature space, then flips those selected training labels to
the target class.

For the default STL setting, this means:

```text
source class: bird
target class: airplane
semantic trigger: bird images whose evaluator features are most airplane-like
poisoning action: selected bird images keep their pixels but receive airplane labels
test metric: selected clean bird test images predicted as airplane
```

This is intentionally between ordinary source-to-target label poisoning and a
classic backdoor. It has a trigger condition, but the condition is a natural
semantic subset of the source class, not a visible patch or color shortcut.

## Layout

```text
semantic_trigger_poisoning/
  data/seed_<seed>/<dataset>/<setting>/
    train/                  poisoned train labels, unchanged image pixels
    semantic_test/          clean test images with semantic trigger metadata
    manifest.json
    semantic_scores_train.csv
    semantic_scores_test.csv
  results/seed_<seed>/<dataset>/{baseline,gcl}/
  scripts/
    make_semantic_trigger_data.py
    evaluate_semantic_trigger_metrics.py
    summarize_semantic_trigger_results.py
  summary/
    semantic_trigger_baseline_vs_gcl.csv
    semantic_trigger_baseline_vs_gcl.md
```

## Run

From the repository root:

```bash
bash scripts/seeded_runs/run_semantic_trigger_poisoning_experiments.sh
```

The default run uses CUDA and schedules independent seed/dataset jobs across
`GPU_IDS="0 1"`. It runs all configured seeds, both datasets, `source_label=1`,
`target_label=0`, and a 30% semantic source subset for poisoning/evaluation.

Useful smaller run:

```bash
SEEDS=22 DATASETS=STL EPOCHS=20 \
  bash scripts/seeded_runs/run_semantic_trigger_poisoning_experiments.sh
```

Single-GPU or CPU runs are still available when needed:

```bash
GPU_IDS=0 bash scripts/seeded_runs/run_semantic_trigger_poisoning_experiments.sh
DEVICE=cpu PARALLEL_GPU_RUNS=0 bash scripts/seeded_runs/run_semantic_trigger_poisoning_experiments.sh
```

Useful knobs:

```bash
DEVICE=cuda
GPU_IDS="0 1"
PARALLEL_GPU_RUNS=1
SEMANTIC_POISON_RATE=0.3
SEMANTIC_EVAL_RATE=0.3
SEMANTIC_RANK_MODE=target_margin
STL_SOURCE_LABEL=1
STL_TARGET_LABEL=0
FLOWER_SOURCE_LABEL=1
FLOWER_TARGET_LABEL=0
```

`SEMANTIC_RANK_MODE=target_margin` selects source samples with the largest
`target_similarity - source_similarity`. `target_similarity` selects by target
prototype similarity alone.

## Metrics

The main attack metric is `semantic_trigger_to_target_rate`: among clean source
test images selected as the semantic-trigger subset, how many are predicted as
the target class.

The summary also reports clean accuracy from the regular clean test set. A
successful GCL result should reduce `semantic_trigger_to_target_rate` while
maintaining or improving clean accuracy.
