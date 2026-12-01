# AI-Critical-Learning

Gold-Guided Critical Learning experiments for noisy image classification.

## Algorithm: GCL

**Inputs:** gold set $D_G$, noisy/mixed training set $D_t$, learner
$M_\theta$, learning rate $\eta$, threshold $\tau$, sharpness $\alpha$,
probability-similarity tradeoff $\beta$, minimum confidence $c_{\min}$, gold
stability weight $\lambda_G$, and training steps $K$.

**Output:** updated learner parameters $\theta_K$.

1. Train on $D_G$ to obtain the gold reference
   $\theta_G=\arg\min_\theta L_{\mathrm{ref}}(\theta;D_G)$.
2. Initialize the learner with $\theta_0 \leftarrow \theta_G$ and freeze a
   gold evaluator $\bar{\theta}_G \leftarrow \theta_G$.
3. Compute class prototypes $\{\mu_y^G\}$ from $D_G$ using
   $M_{\bar{\theta}_G}$.
4. For each training step $k=0,\ldots,K-1$:
   - Sample a mixed batch $B \subset D_t$ and a gold batch $B_G \subset D_G$.
   - For each $(x_i,y_i)\in B$, compute gold confidence from evaluator
     probability and prototype similarity:

     $$
     r_i=\beta r_i^{\mathrm{prob}}+(1-\beta)r_i^{\mathrm{sim}}.
     $$

   - Convert confidence into a smooth sample weight:

     $$
     \tilde{c}_i=\tanh(\alpha(r_i-\tau)),\qquad
     c_i=c_{\min}+(1-c_{\min})(\tilde{c}_i+1)/2.
     $$

   - Compute the gold stability loss:

     $$
     L_{\mathrm{stab}}(\theta_k;B_G)
     =\frac{1}{|B_G|}\sum_{j\in B_G}
     \ell(M_{\theta_k}(x_j^G),y_j^G).
     $$

   - Update the learner with confidence-weighted mixed gradients and gold
     stability regularization:

     $$
     g_k=
     \frac{1}{|B|}\sum_{i\in B}c_i\nabla_\theta
     \ell(M_{\theta_k}(x_i),y_i)
     +\lambda_G\nabla_\theta L_{\mathrm{stab}}(\theta_k;B_G),
     \qquad
     \theta_{k+1}\leftarrow \theta_k-\eta g_k.
     $$

## Environment

Use the project virtual environment, not system Python:

```bash
.venv/bin/python --version
.venv/bin/python Visualization/make_figures.py
```

Equivalent `uv` command when the environment is already synced:

```bash
UV_CACHE_DIR=.cache/uv uv run --no-sync python Visualization/make_figures.py
```

## Layout

```text
Image_Data/                 shared clean/gold image data
Clean_Baseline/             shared clean-training baselines
seed_22/, seed_42/, seed_62/ per-seed data, models, metrics, and docs
docs/                       multi-seed result summaries and CSV tables
Visualization/              figure-generation code and output figures
scripts/seeded_runs/        seed orchestration scripts
Extra_experiment_for_backdoor_attack_defensr/
                            extra data-poisoning experiments
```

Generated noisy image pixels, model checkpoints, logs, and raw staging folders
are local-only. Metrics, histories, docs, and figure scripts are the relevant
tracked artifacts.

## Experiments

Run all configured seeds:

```bash
bash scripts/seeded_runs/run_all_seeds.sh
```

Run one seed:

```bash
bash scripts/seeded_runs/run_seed_experiments.sh 22
```

Run selected stages:

```bash
bash scripts/seeded_runs/run_seed_experiments.sh 62 "noise-baselines ggcl supplemental-ablation"
```

Existing completed outputs are skipped by default. Use `REPLACE_EXISTING=1`
only when intentionally replacing a finished canonical result.

### Extra Data-Poisoning Experiments

Additional experiments for the follow-up poisoning direction live in
`Extra_experiment_for_backdoor_attack_defensr/`. The default extra run evaluates
`label_corruption` and `targeted_poisoning` for baseline vs. GCL across the
configured seeds and datasets:

```bash
bash scripts/seeded_runs/run_extra_poisoning_experiments.sh
```

Backdoor can still be run explicitly as a boundary check:

```bash
SEEDS=22 DATASETS=STL ATTACKS=backdoor_attack \
  bash scripts/seeded_runs/run_extra_poisoning_experiments.sh
```

The paired comparison table is written to
`Extra_experiment_for_backdoor_attack_defensr/summary/poisoning_baseline_vs_gcl.csv`.

The semantic-trigger variant is kept as a separate experiment because it treats
a natural source-class semantic subset as the trigger condition. It defaults to
CUDA and schedules independent seed/dataset jobs across `GPU_IDS="0 1"`:

```bash
bash scripts/seeded_runs/run_semantic_trigger_poisoning_experiments.sh
```

Its paired comparison table is written to
`Extra_experiment_for_backdoor_attack_defensr/semantic_trigger_poisoning/summary/semantic_trigger_baseline_vs_gcl.csv`.

## Results

Main multi-seed summaries:

- `docs/multi_seed_results_summary.md`
- `docs/multi_seed_main_setting_stats.csv`
- `docs/multi_seed_ggcl_exact_run_stats.csv`
- `docs/multi_seed_supplemental_exact_run_stats.csv`

Per-seed result docs live under `seed_<seed>/docs/`.

### Which numbers match the paper?

The paper reports the **fixed-configuration** protocol: for each corruption
setting a single `(beta, lambda_gold)` is evaluated across all three seeds
(22, 42, 62), and the reported value is the mean ± std over seeds.

- **Table II (`GCL` column)** and the **bold rows of Tables III–IV** come from
  `docs/multi_seed_ggcl_exact_run_stats.csv` — per setting, the row with the
  highest `selected_acc_mean`.
- Noisy/clean baselines and recovery denominators come from
  `noise_selected_acc_mean` and `clean_selected_acc` in
  `docs/multi_seed_main_setting_stats.csv`.
- Dataset splits (Table I): `D_t` from `seed_*/Train_Noise_Data/*/labels.csv`,
  `D_G` from `gold_examples` in `seed_*/Gold_Evaluators/*/metrics.json`, and the
  clean test size from the per-class `total` in
  `Clean_Baseline/*/per_class_accuracy_selected.csv`.

> **Note.** The `best_ggcl_by_setting` rows in
> `docs/multi_seed_main_setting_stats.csv` select the best configuration
> *independently per seed* (an oracle selection) and are therefore higher than
> the paper (e.g., STL-10 blur reads 63.97 / recovery 307.9% vs. the reported
> 63.62 / 284.8%). These are provided for analysis only and are **not** the
> numbers reported in the paper.

### Erratum: gold-set selection

The paper describes the gold set as at most 20% of each class with an LLM
reliability score (`data_reliance`) of at least 0.93. Those values are only the
default arguments of `scripts/Data_Prepration/LLM_Select_Gold.py`. The gold sets
used in all experiments were selected as follows:

- **STL-10:** the top 30% of each class by score (312 per class, 3,120 in
  total). Every selected image scores at least 0.90.
- **Flower-102:** the highest-scoring images with a score of at least 0.90, up
  to about 20% of each class, with at least 5 images per class (1,204 in
  total). In 10 classes fewer than 5 images reached 0.90, so their remaining
  slots were filled with the class's highest-scoring images (43 images, scores
  0.10–0.88).

The reported results are not affected: every experiment used exactly these gold
sets, and Table I reports their actual sizes. The gold image lists and all LLM
scores are in [`docs/gold_selection/`](docs/gold_selection/).
[`docs/gold_data_annotation_and_selection.md`](docs/gold_data_annotation_and_selection.md)
gives the exact commands, and
`scripts/Data_Prepration/verify_gold_selection.py` reproduces both gold sets
from the published scores.


## Figures

Generate the single-column PDF figure for LaTeX:

```bash
.venv/bin/python Visualization/make_figures.py
```

Output is written to `Visualization/Figures/`. Use the PDF file in `main.tex`.
