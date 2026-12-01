# GCL (Gold-Guided Critical Learning): Complete Results Reference for Slides

This file collects every experimental result in the `AI-Critical-Learning` repository in one place, so that a slide-building assistant that cannot open the repository can cite exact numbers. All numbers were recomputed on 2026-11-30 directly from the per-run result files (491 main-study runs plus the extra poisoning runs) and match the summary CSVs in `docs/` to within 1e-8.

## 0. Read this first: rules for using these numbers

1. **Paper numbers use the fixed-configuration protocol.** For each dataset × corruption setting, a single (β, λG) pair is run with all three seeds (22, 42, 62), and the reported value is the mean ± sample standard deviation over the 3 seeds. Section 3 holds these numbers (paper Table II and the bold rows of Tables III–IV).
2. **Do not use the 'best per seed' (oracle) numbers as headline results.** `docs/multi_seed_results_summary.md` and the `best_ggcl_by_setting` rows of `docs/multi_seed_main_setting_stats.csv` pick the best configuration separately for each seed, which inflates results (e.g., STL-10 blur: oracle 63.97 vs. paper 63.62; STL-10 brightness recovery: oracle 307.9% vs. paper 284.8%).
3. **Headline metric = Selected accuracy**: clean-test accuracy at the epoch with the lowest loss on the clean gold-validation split. *Peak* (best test epoch) is an oracle diagnostic and must not be presented as the result; *Final* is the last-epoch accuracy.
4. Units: accuracies are percentages on the clean test set; ± is the sample standard deviation over 3 seeds; "pp" means percentage points.
5. The clean baseline is a **single run (seed 42)**, so it has no standard deviation.
6. Naming: the method is called **GCL** in the paper and **GGCL** in code and file names. "STL" = STL-10, "Flower_102" = Oxford Flowers-102.
7. Section 11 lists the results that **do not exist**. Do not invent numbers or figures for them.
8. **Gold-set construction: use Section 2.2.** The rule "at most 20% per class, score ≥ 0.93" is the selection script's default, not what was run. The actual threshold was 0.90, with 30% per class for STL-10 and about 20% per class (at least 5) for Flower-102.

Display names for the 7 corruption settings (the short names match the x-axis of the paper figure):

| File/setting key | Short label | Description |
|---|---|---|
| `blur_3p0` | Blur | Gaussian blur, radius 3.0, applied to 100% of training images |
| `brightness_0p75` | Bright. | Brightness factor 0.75 (25% darker), 100% of training images |
| `gaussian_30p0` | Gauss. | Additive pixel Gaussian noise, σ = 30 (0–255 scale), 100% of training images |
| `label_shuffle_0p2` | Label | 20% of training labels replaced by a uniformly random *different* class (symmetric label noise) |
| `blur_3p0 + label_shuffle_0p2` | Blur+Label | Blur on 100% of images + 20% label noise |
| `brightness_0p75 + label_shuffle_0p2` | Bright.+Label | Brightness on 100% of images + 20% label noise |
| `gaussian_30p0 + label_shuffle_0p2` | Gauss.+Label | Gaussian noise on 100% of images + 20% label noise |

## 1. Method summary (GCL)

GCL trains a classifier on a large corrupted training set $D_t$ with help from a small, trusted gold set $D_G$. A gold evaluator trained only on $D_G$ scores each training sample by how consistent its (image, label) pair is with the gold data. The score becomes a smooth per-sample loss weight, and a gold stability loss on gold mini-batches keeps the learner anchored to the clean data.

**Algorithm (as implemented):**

1. Train a gold evaluator on $D_G$: $\theta_G = \arg\min_\theta L_{ref}(\theta; D_G)$.
2. Initialize the learner from it ($\theta_0 \leftarrow \theta_G$) and keep a frozen copy $\bar\theta_G$ as the evaluator.
3. Compute class prototypes $\mu^G_y$ = mean evaluator feature of the gold-train images of class $y$.
4. For each step, sample a mixed batch $B \subset D_t$ and a gold batch $B_G \subset D_G$; for each $(x_i, y_i) \in B$:
   - $r_i^{prob} = p_{\bar\theta_G}(y_i \mid x_i)$, the evaluator's softmax probability of the given label
   - $r_i^{sim} = (\cos(f_{\bar\theta_G}(x_i), \mu^G_{y_i}) + 1)/2$, the prototype similarity rescaled to [0, 1]
   - Gold-consistency score: $r_i = \beta\, r_i^{prob} + (1-\beta)\, r_i^{sim}$
   - Sample weight: $\tilde c_i = \tanh(\alpha (r_i - \tau))$, $c_i = c_{min} + (1 - c_{min})(\tilde c_i + 1)/2$
5. Loss: $L = \frac{1}{|B|}\sum_{i \in B} c_i\, \ell(M_\theta(x_i), y_i) + \lambda_G \frac{1}{|B_G|}\sum_{j \in B_G} \ell(M_\theta(x^G_j), y^G_j)$, with $\ell$ = cross-entropy.

**Hyperparameters.** Fixed in every GCL run: α = 2.0, τ = 0.45, c_min = 0 (weights lie in (0, 1); unreliable samples are down-weighted, never anti-fitted), AdamW with lr 1e-3 and weight decay 1e-4, mixed batch 128 + gold batch 128, gradient clipping 5.0, at most 20 epochs, early stopping with patience 3 on gold-validation loss. Tuned per setting: **β** (trade-off between probability and prototype similarity) and **λG** (gold stability weight).

## 2. Experimental setup

### 2.1 Datasets and splits (paper Table I)

|  | STL-10 | Flower-102 |
|---|---|---|
| Classes | 10 | 102 |
| Image size used | 96×96 | 224×224 |
| Source images | 13,000 labeled STL-10 images (official train 5,000 + test 8,000), pooled | 8,189 images (official train + val + test), pooled |
| Re-split | class-balanced 80/20: 10,400 train pool / 2,600 test | stratified: 6,552 train pool / 1,637 test |
| Gold set $D_G$ (removed from the train pool) | 3,120 | 1,204 |
|   Gold-train / gold-validation (10% stratified) | 2,810 / 310 | 1,070 / 134 |
| Training set $D_t$ (corrupted per setting) | 7,280 | 5,348 |
| Gold-train size relative to $D_t$ | 38.6% | 20.0% |
| Clean test set (all evaluations) | 2,600 (260 per class) | 1,637 |

The test set is always clean. Corrupted copies of $D_t$ are generated separately for each seed, so noise realizations and flipped-label subsets differ across seeds 22, 42 and 62.

### 2.2 How the gold set was built (LLM-scored)

- Every image in the train pool (10,400 STL-10 and 6,552 Flower-102 images) was scored by **gpt-4o-mini** with the prompt in `Prompt/Gold_Data_Pick.txt`. The prompt returns a `data_reliance` score in [0, 1] for how suitable the image–label pair is as a gold reference, plus a rationale and an alternative class.
- **Selection rule actually used.** It was verified by re-running the repo's selection function on the saved scores, which reproduces both gold sets image for image:
  - **STL-10:** per class, the top 30% by score (312 per class), all with score ≥ 0.90 → **3,120 gold images**. No class fell short; the tightest class (cat) had 314 images at ≥ 0.90.
  - **Flower-102:** per class, the highest-scoring images with score ≥ 0.90, up to a 20% quota (rounded per class, so a class can reach 21.2%; total target 1,310), and **at least 5 per class**. 12 classes had fewer eligible images than their quota. In 10 of them, fewer than 5 images passed 0.90, so the remaining slots were filled with the highest-scoring images regardless of score (43 images, scores 0.10–0.88). Result: **1,204 gold images** (5–41 per class; 18.4% of the pool).

Score composition of the gold sets (`data_reliance` from gpt-4o-mini):

| Score band | STL-10 | Flower-102 |
|---|---:|---:|
| ≥ 0.93 | 2,937 (94.1%) | 599 (49.8%) |
| 0.90 – 0.93 | 183 (5.9%) | 562 (46.7%) |
| < 0.90 (minimum-per-class fallback) | 0 | 43 (3.6%) |
| Total | 3,120 | 1,204 |

- The 43 low-score Flower-102 images come from the clean pool and keep their original dataset labels; no label noise was added to them. A low score only means gpt-4o-mini could not confirm the class. 17 of them score ≤ 0.20 and sit in classes such as watercress, ball moss and prince of wales feathers; for example, the model said the prince-of-wales-feathers images look like cockscomb.
- **Do not describe the gold set as "at most 20% per class with score ≥ 0.93".** Those are the selection script's defaults, not the settings that were run; the paper text has this error. Applied to the same scores, that rule would give only 2,001 STL-10 and 599 Flower-102 gold images (41 Flower classes with no gold image at all), not the 3,120 / 1,204 used in every experiment. Also, 3,120 / 10,400 is exactly 30%, so "≤ 20%" contradicts the STL-10 gold size in Table I.
- Suggested slide wording: *"gpt-4o-mini scores every training image–label pair; per class we keep the highest-scoring pairs with score ≥ 0.90 (STL-10: top 30% of each class, 3,120 images; Flower-102: about 20% of each class with at least 5 per class, 1,204 images)."*
- Gold images are removed from the training pool, so $D_t$ and $D_G$ do not overlap.

### 2.3 Model and training protocol

- **Backbone (all methods):** `SimpleCNN` trained from scratch: 3 conv blocks (64→128→256 channels, 3×3 conv + BatchNorm + ReLU + max-pool), adaptive average pooling to 4×4, then FC 4096→256→classes with dropout 0.2. Parameters: 1,423,114 (STL-10) and 1,446,758 (Flower-102). No pretraining.
- **Clean baseline:** trained on clean $D_t$. Single run (seed 42).
- **Noisy baseline:** the same recipe trained on corrupted $D_t$, 3 seeds. Both baselines: AdamW, lr 1e-3, weight decay 1e-4, batch 128, at most 20 epochs, early stopping with patience 3 on gold-validation loss. Baselines use the gold set **only** for checkpoint selection (the gold-validation split); they do not train on it.
- **Gold evaluator:** trained on gold-train only, with mild corruption-style augmentation (random resized crop, flip, color jitter, random blur p = 0.35, random Gaussian noise p = 0.25), AdamW lr 5e-4, at most 40 epochs, early stopping on gold-validation loss (patience 6 for STL-10, 5 for Flower-102). One evaluator per seed and dataset.
- **GCL:** initialized from the gold evaluator. Trains on corrupted $D_t$ (weighted) plus gold-train batches (stability loss). Same checkpoint selection as the baselines.
- **Checkpoint/epoch selection for every method:** lowest loss on the clean gold-validation split (310 STL-10 / 134 Flower-102 images). The test set is never used for epoch selection.
- **(β, λG) selection (paper protocol):** for each setting, the configuration with the highest 3-seed mean *selected test accuracy* among the swept configurations (Section 5). There is no separate held-out split for hyperparameter tuning.
- **Recovery** = (GCL − Noisy) / (Clean − Noisy), computed from the 3-seed means.

### 2.4 Gold evaluator quality (gold-validation accuracy, %)

| Dataset | Seed 22 | Seed 42 | Seed 62 | Mean ± std | Best epoch (22/42/62) |
|---|---:|---:|---:|---:|---:|
| STL-10 | 77.10 | 73.23 | 72.90 | 74.41 ± 2.33 | 24 / 12 / 14 |
| Flower-102 | 38.81 | 47.01 | 44.78 | 43.53 ± 4.24 | 19 / 33 / 37 |

The gold evaluator's accuracy on the clean **test** set was not logged (see Section 11).

### 2.5 Run inventory

| Component | Runs |
|---|---:|
| Clean baseline | 2 (1 per dataset) |
| Gold evaluators | 6 (2 datasets × 3 seeds) |
| Noisy baselines | 42 (14 settings × 3 seeds) |
| GCL (β, λG) sweep | 315 (105 configurations × 3 seeds; 6–9 configurations per setting) |
| Boundary-variant ablation (λG=0, β=0, β=1) | 126 (42 configurations × 3 seeds) |
| Extra poisoning experiments (Section 9) | 38 (19 baseline + GCL pairs) |

## 3. Main results: noisy baseline vs. GCL (paper Table II, fixed-configuration protocol)

Selected clean-test accuracy (%). Noisy and GCL values are mean ± std over seeds 22/42/62. Clean is a single run. (β, λG) is the one fixed configuration used for all three seeds.

| Dataset | Setting | Clean | Noisy baseline | GCL | GCL − Noisy (pp) | GCL − Clean (pp) | Recovery | β | λG |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| STL-10 | Blur | 69.31 | 25.53 ± 2.94 | **63.62 ± 0.64** | +38.09 | -5.69 | 87.0% | 0.9 | 0.1 |
| STL-10 | Bright. | 69.31 | 67.21 ± 1.89 | **73.19 ± 1.06** | +5.99 | +3.88 | 284.8% | 0.9 | 0.1 |
| STL-10 | Gauss. | 69.31 | 43.94 ± 4.94 | **67.36 ± 3.03** | +23.42 | -1.95 | 92.3% | 0.5 | 0.2 |
| STL-10 | Label | 69.31 | 62.06 ± 0.76 | **71.86 ± 0.12** | +9.79 | +2.55 | 135.2% | 0.5 | 0.25 |
| STL-10 | Blur+Label | 69.31 | 25.47 ± 1.82 | **63.60 ± 1.26** | +38.13 | -5.71 | 87.0% | 0.9 | 0.25 |
| STL-10 | Bright.+Label | 69.31 | 60.04 ± 2.17 | **70.40 ± 1.84** | +10.36 | +1.09 | 111.8% | 0.9 | 0.1 |
| STL-10 | Gauss.+Label | 69.31 | 44.44 ± 5.80 | **66.72 ± 2.52** | +22.28 | -2.59 | 89.6% | 0.7 | 0.15 |
| Flower-102 | Blur | 55.96 | 41.03 ± 2.23 | **57.75 ± 1.55** | +16.72 | +1.79 | 112.0% | 0.8 | 0.2 |
| Flower-102 | Bright. | 55.96 | 43.86 ± 1.07 | **62.25 ± 1.44** | +18.39 | +6.29 | 152.0% | 0.9 | 0.1 |
| Flower-102 | Gauss. | 55.96 | 50.46 ± 1.70 | **62.19 ± 0.78** | +11.73 | +6.23 | 213.3% | 0.5 | 0.2 |
| Flower-102 | Label | 55.96 | 47.28 ± 1.40 | **57.81 ± 0.86** | +10.53 | +1.85 | 121.4% | 0.9 | 0.1 |
| Flower-102 | Blur+Label | 55.96 | 38.08 ± 1.29 | **52.60 ± 5.56** | +14.52 | -3.36 | 81.2% | 0.7 | 0.1 |
| Flower-102 | Bright.+Label | 55.96 | 34.82 ± 1.80 | **55.83 ± 1.57** | +21.01 | -0.12 | 99.4% | 0.78 | 0.1 |
| Flower-102 | Gauss.+Label | 55.96 | 44.19 ± 0.47 | **56.26 ± 1.67** | +12.07 | +0.31 | 102.6% | 0.55 | 0.15 |

**Verified takeaways (all derived from the table above):**

- STL-10: GCL beats the noisy baseline in 7/7 settings, by 21.15 pp on average (range 5.99–38.13 pp). GCL matches or exceeds the clean baseline (69.31) in 3/7 settings.
- Flower-102: GCL beats the noisy baseline in 7/7 settings, by 15.00 pp on average (range 10.53–21.01 pp). GCL matches or exceeds the clean baseline (55.96) in 5/7 settings.
- Across all 14 settings: mean gain 18.07 pp. At seed level, GCL beats the same-seed noisy baseline in 42/42 seed × setting pairs.
- Mean gain on feature-only corruption (Blur, Bright., Gauss.): 19.06 pp (6 dataset-settings).
- Mean gain on label-only noise: 10.16 pp (2 dataset-settings).
- Mean gain on hybrid corruption (feature + label): 19.73 pp (6 dataset-settings).
- Largest gains: STL-10 Blur+Label (25.47 → 63.60, +38.13 pp) and Blur (25.53 → 63.62, +38.09 pp). In both, blur collapses the STL-10 noisy baseline to about 25% (clean: 69.31).
- **Interpretation caveats:** (a) Recovery above 100% means GCL exceeds the clean baseline. (b) Recovery becomes very large when Clean − Noisy is small (STL-10 brightness: denominator only 2.10 pp → 284.8%), so prefer reporting pp gains and avoid averaging recovery values. (c) GCL also trains on the gold-train split (2,810 STL-10 / 1,070 Flower-102 clean images, via initialization and the stability loss), while the clean baseline trains on clean $D_t$ only. This extra clean data is a plausible reason why GCL can exceed the clean baseline.

Main figure: `Visualization/Figures/accuracy_with_baselines_singlecol.png` (same data as this table; see Section 12).

## 4. Per-seed results

### 4.1 Selected accuracy per seed (%), with GCL at its fixed configuration

| Dataset | Setting | Noisy s22 | Noisy s42 | Noisy s62 | GCL s22 | GCL s42 | GCL s62 | Noisy sel. epoch (22/42/62) | GCL sel. epoch (22/42/62) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| STL-10 | Blur | 25.46 | 28.50 | 22.62 | 64.27 | 63.58 | 63.00 | 1/5/1 | 5/4/2 |
| STL-10 | Bright. | 69.04 | 65.27 | 67.31 | 72.27 | 74.35 | 72.96 | 16/9/11 | 9/12/13 |
| STL-10 | Gauss. | 46.88 | 46.69 | 38.23 | 70.77 | 66.35 | 64.96 | 6/8/2 | 15/4/6 |
| STL-10 | Label | 62.23 | 61.23 | 62.73 | 71.96 | 71.73 | 71.88 | 13/10/12 | 14/10/13 |
| STL-10 | Blur+Label | 27.50 | 23.96 | 24.96 | 62.54 | 65.00 | 63.27 | 1/2/1 | 1/4/2 |
| STL-10 | Bright.+Label | 58.69 | 58.88 | 62.54 | 72.12 | 70.62 | 68.46 | 13/10/13 | 9/9/8 |
| STL-10 | Gauss.+Label | 51.12 | 40.69 | 41.50 | 69.31 | 64.27 | 66.58 | 13/4/6 | 13/5/10 |
| Flower-102 | Blur | 43.01 | 41.48 | 38.61 | 56.02 | 59.01 | 58.22 | 10/9/7 | 9/10/8 |
| Flower-102 | Bright. | 42.82 | 44.96 | 43.80 | 63.65 | 62.31 | 60.78 | 8/10/10 | 15/11/9 |
| Flower-102 | Gauss. | 50.95 | 48.56 | 51.86 | 61.33 | 62.86 | 62.37 | 15/11/16 | 14/11/9 |
| Flower-102 | Label | 45.75 | 47.59 | 48.50 | 57.54 | 57.12 | 58.77 | 16/15/17 | 15/11/13 |
| Flower-102 | Blur+Label | 38.79 | 38.85 | 36.59 | 46.18 | 55.47 | 56.14 | 16/11/11 | 4/11/14 |
| Flower-102 | Bright.+Label | 36.59 | 34.88 | 32.99 | 54.18 | 56.02 | 57.30 | 11/11/6 | 14/11/14 |
| Flower-102 | Gauss.+Label | 44.04 | 44.72 | 43.80 | 56.87 | 54.37 | 57.54 | 16/16/20 | 15/11/11 |

Clean baseline (single run, seed 42): STL-10 69.31 (selected epoch 13 of 16 epochs run); Flower-102 55.96 (selected epoch 20 of 20 epochs run).

### 4.2 Selected vs. Peak vs. Final accuracy (%), mean ± std over 3 seeds

| Dataset | Setting | Noisy Selected | Noisy Peak* | Noisy Final | GCL Selected | GCL Peak* | GCL Final |
|---|---|---:|---:|---:|---:|---:|---:|
| STL-10 | Blur | 25.53 ± 2.94 | 27.38 ± 0.98 | 21.87 ± 2.77 | 63.62 ± 0.64 | 63.72 ± 0.80 | 59.72 ± 4.29 |
| STL-10 | Bright. | 67.21 ± 1.89 | 67.27 ± 1.79 | 60.04 ± 7.32 | 73.19 ± 1.06 | 74.40 ± 0.91 | 72.77 ± 2.10 |
| STL-10 | Gauss. | 43.94 ± 4.94 | 44.73 ± 5.71 | 43.42 ± 6.89 | 67.36 ± 3.03 | 68.31 ± 2.64 | 65.86 ± 1.71 |
| STL-10 | Label | 62.06 ± 0.76 | 62.71 ± 1.28 | 61.82 ± 2.12 | 71.86 ± 0.12 | 72.21 ± 0.69 | 69.54 ± 1.03 |
| STL-10 | Blur+Label | 25.47 ± 1.82 | 26.83 ± 1.64 | 24.18 ± 3.34 | 63.60 ± 1.26 | 63.95 ± 0.92 | 63.04 ± 0.71 |
| STL-10 | Bright.+Label | 60.04 ± 2.17 | 60.42 ± 1.89 | 58.27 ± 0.64 | 70.40 ± 1.84 | 70.74 ± 1.43 | 70.23 ± 1.50 |
| STL-10 | Gauss.+Label | 44.44 ± 5.80 | 45.77 ± 5.22 | 41.17 ± 6.25 | 66.72 ± 2.52 | 66.83 ± 2.52 | 64.95 ± 2.90 |
| Flower-102 | Blur | 41.03 ± 2.23 | 41.52 ± 1.47 | 37.16 ± 2.46 | 57.75 ± 1.55 | 59.52 ± 1.52 | 59.11 ± 1.45 |
| Flower-102 | Bright. | 43.86 ± 1.07 | 45.08 ± 1.22 | 45.02 ± 1.17 | 62.25 ± 1.44 | 62.76 ± 1.35 | 61.88 ± 1.33 |
| Flower-102 | Gauss. | 50.46 ± 1.70 | 51.92 ± 0.11 | 49.75 ± 1.53 | 62.19 ± 0.78 | 64.06 ± 0.89 | 62.59 ± 2.29 |
| Flower-102 | Label | 47.28 ± 1.40 | 48.40 ± 0.52 | 47.30 ± 2.27 | 57.81 ± 0.86 | 58.62 ± 1.33 | 57.65 ± 0.49 |
| Flower-102 | Blur+Label | 38.08 ± 1.29 | 38.97 ± 0.27 | 38.77 ± 0.49 | 52.60 ± 5.56 | 53.00 ± 4.86 | 51.05 ± 3.94 |
| Flower-102 | Bright.+Label | 34.82 ± 1.80 | 35.47 ± 1.89 | 34.31 ± 2.02 | 55.83 ± 1.57 | 56.26 ± 1.07 | 54.55 ± 0.44 |
| Flower-102 | Gauss.+Label | 44.19 ± 0.47 | 45.29 ± 1.39 | 43.43 ± 0.32 | 56.26 ± 1.67 | 57.14 ± 1.03 | 56.85 ± 1.13 |

*Peak = best test accuracy over epochs (oracle, diagnostic only). Clean baseline: STL-10 selected/peak/final = 69.31/69.31/66.62; Flower-102 = 55.96/56.93/55.96.

## 5. Hyperparameter sensitivity: β and λG sweeps (paper Tables III–IV)

The sweep is **not a full grid**. For each setting it is a local search around a default configuration. Hybrid settings also include the configuration that was best on the matching feature-only setting ("feature-best transfer"), the configuration that was best on label-only noise ("label-best transfer"), and a "compromise" between the two. Every row is a 3-seed mean ± std of selected accuracy (%). ★ = the configuration reported in the paper (highest mean; bold in Tables III–IV).

### 5.1 Robustness summary

| Dataset | Setting | # configs | Worst config | Best config | Spread (pp) | Noisy baseline | Configs above noisy baseline |
|---|---|---:|---:|---:|---:|---:|---:|
| STL-10 | Blur | 6 | 59.88 | 63.62 | 3.73 | 25.53 | 6/6 |
| STL-10 | Bright. | 6 | 70.53 | 73.19 | 2.67 | 67.21 | 6/6 |
| STL-10 | Gauss. | 7 | 64.08 | 67.36 | 3.28 | 43.94 | 7/7 |
| STL-10 | Label | 9 | 66.56 | 71.86 | 5.29 | 62.06 | 9/9 |
| STL-10 | Blur+Label | 8 | 60.74 | 63.60 | 2.86 | 25.47 | 8/8 |
| STL-10 | Bright.+Label | 7 | 67.76 | 70.40 | 2.64 | 60.04 | 7/7 |
| STL-10 | Gauss.+Label | 7 | 63.38 | 66.72 | 3.33 | 44.44 | 7/7 |
| Flower-102 | Blur | 8 | 54.47 | 57.75 | 3.28 | 41.03 | 8/8 |
| Flower-102 | Bright. | 7 | 56.53 | 62.25 | 5.72 | 43.86 | 7/7 |
| Flower-102 | Gauss. | 7 | 60.60 | 62.19 | 1.59 | 50.46 | 7/7 |
| Flower-102 | Label | 8 | 55.06 | 57.81 | 2.75 | 47.28 | 8/8 |
| Flower-102 | Blur+Label | 7 | 50.85 | 52.60 | 1.75 | 38.08 | 7/7 |
| Flower-102 | Bright.+Label | 9 | 53.70 | 55.83 | 2.14 | 34.82 | 9/9 |
| Flower-102 | Gauss.+Label | 9 | 54.31 | 56.26 | 1.95 | 44.19 | 9/9 |

All 105/105 swept configurations exceed the noisy-baseline mean of their setting.

### 5.2 STL-10: all swept configurations

**STL-10, Blur (r=3.0)** (noisy baseline 25.53 ± 2.94)

| β | λG | Selected acc. | Paper | Config type |
|---|---:|---:|---|---|
| 0.2 | 0.1 | 59.88 ± 1.83 |  | sweep |
| 0.5 | 0.1 | 61.85 ± 1.47 |  | sweep |
| 0.85 | 0.1 | 62.18 ± 0.96 |  | sweep |
| 0.9 | 0.075 | 63.00 ± 2.06 |  | sweep |
| 0.9 | 0.1 | **63.62 ± 0.64** | ★ | sweep |
| 0.9 | 0.15 | 63.17 ± 0.39 |  | default |

**STL-10, Brightness (x0.75)** (noisy baseline 67.21 ± 1.89)

| β | λG | Selected acc. | Paper | Config type |
|---|---:|---:|---|---|
| 0.2 | 0.1 | 71.86 ± 1.80 |  | sweep |
| 0.5 | 0.1 | 72.86 ± 0.51 |  | sweep |
| 0.85 | 0.1 | 72.47 ± 1.20 |  | sweep |
| 0.9 | 0.075 | 72.91 ± 1.24 |  | sweep |
| 0.9 | 0.1 | **73.19 ± 1.06** | ★ | default |
| 0.9 | 0.15 | 70.53 ± 0.60 |  | sweep |

**STL-10, Gaussian noise (sigma=30)** (noisy baseline 43.94 ± 4.94)

| β | λG | Selected acc. | Paper | Config type |
|---|---:|---:|---|---|
| 0.2 | 0.1 | 65.99 ± 1.15 |  | sweep |
| 0.5 | 0.075 | 66.18 ± 1.25 |  | sweep |
| 0.5 | 0.1 | 65.79 ± 1.55 |  | sweep |
| 0.5 | 0.15 | 66.86 ± 1.59 |  | default |
| 0.5 | 0.2 | **67.36 ± 3.03** | ★ | sweep |
| 0.85 | 0.1 | 64.65 ± 0.50 |  | sweep |
| 0.9 | 0.1 | 64.08 ± 1.16 |  | sweep |

**STL-10, Label shuffle 20%** (noisy baseline 62.06 ± 0.76)

| β | λG | Selected acc. | Paper | Config type |
|---|---:|---:|---|---|
| 0 | 0.1 | 67.60 ± 1.25 |  | sweep |
| 0.1 | 0.1 | 66.56 ± 3.65 |  | sweep |
| 0.2 | 0.1 | 68.50 ± 0.20 |  | sweep |
| 0.5 | 0.05 | 67.96 ± 1.47 |  | sweep |
| 0.5 | 0.1 | 70.60 ± 1.18 |  | sweep |
| 0.5 | 0.15 | 70.32 ± 1.04 |  | sweep |
| 0.5 | 0.2 | 70.50 ± 0.75 |  | sweep |
| 0.5 | 0.25 | **71.86 ± 0.12** | ★ | default |
| 0.5 | 0.3 | 68.28 ± 3.30 |  | sweep |

**STL-10, Blur + Label 20%** (noisy baseline 25.47 ± 1.82)

| β | λG | Selected acc. | Paper | Config type |
|---|---:|---:|---|---|
| 0.5 | 0.25 | 60.74 ± 0.39 |  | label-best transfer |
| 0.85 | 0.15 | 62.53 ± 1.82 |  | sweep |
| 0.9 | 0.1 | 61.44 ± 1.43 |  | sweep |
| 0.9 | 0.15 | 61.72 ± 1.91 |  | feature-best transfer |
| 0.9 | 0.2 | 63.12 ± 1.04 |  | compromise |
| 0.9 | 0.25 | **63.60 ± 1.26** | ★ | sweep |
| 0.9 | 0.3 | 62.95 ± 1.54 |  | sweep |
| 0.95 | 0.15 | 62.53 ± 1.86 |  | sweep |

**STL-10, Brightness + Label 20%** (noisy baseline 60.04 ± 2.17)

| β | λG | Selected acc. | Paper | Config type |
|---|---:|---:|---|---|
| 0.5 | 0.25 | 68.60 ± 1.63 |  | label-best transfer |
| 0.85 | 0.1 | 70.32 ± 1.52 |  | sweep |
| 0.9 | 0.05 | 68.72 ± 2.45 |  | sweep |
| 0.9 | 0.075 | 67.76 ± 3.89 |  | sweep |
| 0.9 | 0.1 | **70.40 ± 1.84** | ★ | feature-best transfer |
| 0.9 | 0.15 | 70.10 ± 1.24 |  | compromise |
| 0.95 | 0.1 | 68.10 ± 2.64 |  | sweep |

**STL-10, Gaussian + Label 20%** (noisy baseline 44.44 ± 5.80)

| β | λG | Selected acc. | Paper | Config type |
|---|---:|---:|---|---|
| 0.4 | 0.15 | 63.38 ± 0.68 |  | sweep |
| 0.5 | 0.1 | 63.81 ± 0.84 |  | sweep |
| 0.5 | 0.15 | 64.65 ± 0.58 |  | feature-best transfer |
| 0.5 | 0.2 | 65.46 ± 1.99 |  | compromise |
| 0.5 | 0.25 | 65.13 ± 2.53 |  | label-best transfer |
| 0.6 | 0.15 | 66.71 ± 1.82 |  | sweep |
| 0.7 | 0.15 | **66.72 ± 2.52** | ★ | sweep |

### 5.3 Flower-102: all swept configurations

**Flower-102, Blur (r=3.0)** (noisy baseline 41.03 ± 2.23)

| β | λG | Selected acc. | Paper | Config type |
|---|---:|---:|---|---|
| 0.2 | 0.1 | 54.90 ± 4.73 |  | sweep |
| 0.5 | 0.1 | 56.73 ± 7.15 |  | sweep |
| 0.8 | 0.05 | 54.47 ± 6.56 |  | sweep |
| 0.8 | 0.1 | 57.67 ± 6.99 |  | default |
| 0.8 | 0.15 | 55.96 ± 5.76 |  | sweep |
| 0.8 | 0.2 | **57.75 ± 1.55** | ★ | sweep |
| 0.85 | 0.1 | 55.43 ± 5.59 |  | sweep |
| 0.9 | 0.1 | 56.93 ± 6.62 |  | sweep |

**Flower-102, Brightness (x0.75)** (noisy baseline 43.86 ± 1.07)

| β | λG | Selected acc. | Paper | Config type |
|---|---:|---:|---|---|
| 0.2 | 0.1 | 56.53 ± 5.82 |  | sweep |
| 0.5 | 0.1 | 57.69 ± 5.87 |  | sweep |
| 0.8 | 0.05 | 58.24 ± 7.56 |  | sweep |
| 0.8 | 0.1 | 58.46 ± 6.13 |  | default |
| 0.8 | 0.15 | 59.32 ± 7.41 |  | sweep |
| 0.8 | 0.2 | 57.67 ± 6.20 |  | sweep |
| 0.9 | 0.1 | **62.25 ± 1.44** | ★ | sweep |

**Flower-102, Gaussian noise (sigma=30)** (noisy baseline 50.46 ± 1.70)

| β | λG | Selected acc. | Paper | Config type |
|---|---:|---:|---|---|
| 0.2 | 0.1 | 61.98 ± 0.29 |  | sweep |
| 0.5 | 0.05 | 60.60 ± 0.95 |  | sweep |
| 0.5 | 0.1 | 60.78 ± 2.17 |  | sweep |
| 0.5 | 0.15 | 61.64 ± 1.56 |  | default |
| 0.5 | 0.2 | **62.19 ± 0.78** | ★ | sweep |
| 0.8 | 0.1 | 61.41 ± 1.57 |  | sweep |
| 0.9 | 0.1 | 60.92 ± 1.56 |  | sweep |

**Flower-102, Label shuffle 20%** (noisy baseline 47.28 ± 1.40)

| β | λG | Selected acc. | Paper | Config type |
|---|---:|---:|---|---|
| 0.2 | 0.1 | 55.08 ± 2.81 |  | sweep |
| 0.5 | 0.1 | 55.24 ± 2.47 |  | sweep |
| 0.8 | 0.1 | 56.32 ± 4.06 |  | sweep |
| 0.9 | 0.1 | **57.81 ± 0.86** | ★ | sweep |
| 0.95 | 0.05 | 55.10 ± 4.01 |  | sweep |
| 0.95 | 0.1 | 55.06 ± 4.89 |  | default |
| 0.95 | 0.15 | 56.83 ± 3.41 |  | sweep |
| 1 | 0.1 | 56.10 ± 3.42 |  | sweep |

**Flower-102, Blur + Label 20%** (noisy baseline 38.08 ± 1.29)

| β | λG | Selected acc. | Paper | Config type |
|---|---:|---:|---|---|
| 0.7 | 0.1 | **52.60 ± 5.56** | ★ | sweep |
| 0.75 | 0.1 | 52.05 ± 5.09 |  | sweep |
| 0.8 | 0.05 | 51.80 ± 2.66 |  | sweep |
| 0.8 | 0.1 | 52.33 ± 5.17 |  | feature-best transfer |
| 0.8 | 0.15 | 52.05 ± 4.92 |  | sweep |
| 0.9 | 0.1 | 51.11 ± 4.35 |  | compromise |
| 0.95 | 0.1 | 50.85 ± 3.66 |  | label-best transfer |

**Flower-102, Brightness + Label 20%** (noisy baseline 34.82 ± 1.80)

| β | λG | Selected acc. | Paper | Config type |
|---|---:|---:|---|---|
| 0.7 | 0.1 | 54.29 ± 3.57 |  | sweep |
| 0.75 | 0.1 | 53.70 ± 3.98 |  | sweep |
| 0.78 | 0.1 | **55.83 ± 1.57** | ★ | sweep |
| 0.8 | 0.05 | 54.33 ± 3.26 |  | sweep |
| 0.8 | 0.1 | 55.61 ± 2.31 |  | feature-best transfer |
| 0.8 | 0.15 | 54.96 ± 3.36 |  | sweep |
| 0.85 | 0.1 | 53.72 ± 3.80 |  | sweep |
| 0.9 | 0.1 | 54.43 ± 3.48 |  | compromise |
| 0.95 | 0.1 | 54.14 ± 3.57 |  | label-best transfer |

**Flower-102, Gaussian + Label 20%** (noisy baseline 44.19 ± 0.47)

| β | λG | Selected acc. | Paper | Config type |
|---|---:|---:|---|---|
| 0.45 | 0.15 | 55.53 ± 2.94 |  | sweep |
| 0.5 | 0.1 | 55.35 ± 0.90 |  | sweep |
| 0.5 | 0.15 | 55.61 ± 1.24 |  | feature-best transfer |
| 0.5 | 0.2 | 55.35 ± 3.15 |  | sweep |
| 0.55 | 0.15 | **56.26 ± 1.67** | ★ | sweep |
| 0.6 | 0.15 | 54.31 ± 2.91 |  | sweep |
| 0.7 | 0.15 | 55.10 ± 3.42 |  | compromise |
| 0.8 | 0.15 | 55.43 ± 3.21 |  | sweep |
| 0.95 | 0.1 | 54.71 ± 3.84 |  | label-best transfer |

## 6. Ablation: boundary variants (λG = 0, β = 0, β = 1)

Drop = selected accuracy of the paper configuration minus that of the variant, in pp; positive means the full method is better. Summary over the 14 dataset × setting pairs (matches `docs/boundary_variant_summary.md`):

| Variant | What it removes | Settings where the variant is worse | Mean drop (pp) | Drop range (pp) |
|---|---|---:|---:|---:|
| λG = 0 | No gold stability loss | 14/14 | 6.4 | 3.5 to 11.3 |
| β = 0 | Similarity only (r = r_sim) | 12/14 | 2.9 | -0.7 to 5.8 |
| β = 1 | Confidence only (r = r_prob) | 10/14 | 1.2 | -1.0 to 3.4 |

Takeaway: removing the gold stability loss (λG = 0) hurts in every setting and by the most. Using only one of the two score components (β = 0 or β = 1) hurts in most settings, but less.

Per-setting values (selected accuracy %, drop in pp). Each variant run changes one hyperparameter; the other one is shown in brackets. In some settings it was held at the default configuration's value rather than the paper configuration's value.

| Dataset | Setting | Paper config | λG = 0 | β = 0 | β = 1 |
|---|---|---:|---:|---:|---:|
| STL-10 | Blur | 63.62 (β=0.9, λG=0.1) | 52.33 [β=0.9] (+11.28) | 60.19 [λG=0.15] (+3.42) | 63.15 [λG=0.15] (+0.46) |
| STL-10 | Bright. | 73.19 (β=0.9, λG=0.1) | 68.36 [β=0.9] (+4.83) | 71.04 [λG=0.1] (+2.15) | 70.17 [λG=0.1] (+3.03) |
| STL-10 | Gauss. | 67.36 (β=0.5, λG=0.2) | 61.91 [β=0.5] (+5.45) | 67.73 [λG=0.15] (-0.37) | 65.40 [λG=0.15] (+1.96) |
| STL-10 | Label | 71.86 (β=0.5, λG=0.25) | 65.18 [β=0.5] (+6.68) | 68.03 [λG=0.25] (+3.83) | 71.88 [λG=0.25] (-0.03) |
| STL-10 | Blur+Label | 63.60 (β=0.9, λG=0.25) | 52.85 [β=0.9] (+10.76) | 59.44 [λG=0.25] (+4.17) | 63.87 [λG=0.25] (-0.27) |
| STL-10 | Bright.+Label | 70.40 (β=0.9, λG=0.1) | 64.31 [β=0.85] (+6.09) | 67.09 [λG=0.1] (+3.31) | 69.59 [λG=0.1] (+0.81) |
| STL-10 | Gauss.+Label | 66.72 (β=0.7, λG=0.15) | 61.55 [β=0.6] (+5.17) | 65.18 [λG=0.15] (+1.54) | 63.33 [λG=0.15] (+3.38) |
| Flower-102 | Blur | 57.75 (β=0.8, λG=0.2) | 50.87 [β=0.8] (+6.88) | 53.92 [λG=0.1] (+3.83) | 54.92 [λG=0.1] (+2.83) |
| Flower-102 | Bright. | 62.25 (β=0.9, λG=0.1) | 58.77 [β=0.8] (+3.48) | 56.47 [λG=0.1] (+5.78) | 61.11 [λG=0.1] (+1.14) |
| Flower-102 | Gauss. | 62.19 (β=0.5, λG=0.2) | 58.01 [β=0.5] (+4.17) | 62.90 [λG=0.15] (-0.71) | 59.93 [λG=0.15] (+2.26) |
| Flower-102 | Label | 57.81 (β=0.9, λG=0.1) | 50.32 [β=0.95] (+7.49) | 53.88 [λG=0.1] (+3.93) | 56.10 [λG=0.1] (+1.71) |
| Flower-102 | Blur+Label | 52.60 (β=0.7, λG=0.1) | 48.50 [β=0.7] (+4.09) | 50.66 [λG=0.1] (+1.93) | 53.57 [λG=0.1] (-0.98) |
| Flower-102 | Bright.+Label | 55.83 (β=0.78, λG=0.1) | 48.14 [β=0.8] (+7.70) | 51.35 [λG=0.1] (+4.48) | 54.96 [λG=0.1] (+0.88) |
| Flower-102 | Gauss.+Label | 56.26 (β=0.55, λG=0.15) | 51.01 [β=0.5] (+5.25) | 53.00 [λG=0.1] (+3.26) | 56.32 [λG=0.1] (-0.06) |

## 7. Gold-consistency scores and sample weights (training diagnostics)

Mean over all training samples of $D_t$, logged in `history.csv` of the paper configuration and averaged over 3 seeds. Because the evaluator is frozen and preprocessing is deterministic, these means are constant across epochs (maximum within-run change < 1e-6).

| Dataset | Setting | β | mean r_prob | mean r_sim | mean r | mean weight c |
|---|---|---:|---:|---:|---:|---:|
| STL-10 | Blur | 0.9 | 0.299 | 0.775 | 0.347 | 0.404 |
| STL-10 | Bright. | 0.9 | 0.474 | 0.870 | 0.514 | 0.541 |
| STL-10 | Gauss. | 0.5 | 0.341 | 0.868 | 0.604 | 0.631 |
| STL-10 | Label | 0.5 | 0.420 | 0.871 | 0.645 | 0.661 |
| STL-10 | Blur+Label | 0.9 | 0.255 | 0.769 | 0.307 | 0.371 |
| STL-10 | Bright.+Label | 0.9 | 0.392 | 0.862 | 0.439 | 0.479 |
| STL-10 | Gauss.+Label | 0.7 | 0.288 | 0.863 | 0.460 | 0.496 |
| Flower-102 | Blur | 0.8 | 0.190 | 0.845 | 0.321 | 0.379 |
| Flower-102 | Bright. | 0.9 | 0.189 | 0.838 | 0.254 | 0.327 |
| Flower-102 | Gauss. | 0.5 | 0.224 | 0.861 | 0.543 | 0.580 |
| Flower-102 | Label | 0.9 | 0.187 | 0.840 | 0.252 | 0.326 |
| Flower-102 | Blur+Label | 0.7 | 0.153 | 0.824 | 0.355 | 0.406 |
| Flower-102 | Bright.+Label | 0.78 | 0.152 | 0.820 | 0.299 | 0.359 |
| Flower-102 | Gauss.+Label | 0.55 | 0.180 | 0.841 | 0.478 | 0.519 |

How to read this table:

- r_prob (the evaluator's probability of the given label) is low on corrupted data (0.15–0.47). r_sim (prototype similarity rescaled to [0, 1]) is high and narrow (0.77–0.87), so β mainly controls how much the low r_prob pulls the score down.
- With τ = 0.45 and α = 2, the mean weight ranges from 0.33 to 0.66, so GCL down-weights the corrupted set as a whole. It does not simply drop samples.
- In the feature-noise settings, **every** training image is corrupted, so the weights do not separate clean images from corrupted ones. They reflect how gold-consistent each corrupted sample still looks.
- Per-sample score and weight **distributions** (histograms, clean vs. flipped labels) were **not saved**. Only these epoch means exist (Section 11).

## 8. Training dynamics

### 8.1 Selected epoch and training length (mean over 3 seeds; at most 20 epochs, early stopping patience 3)

| Dataset | Setting | Noisy: selected epoch | Noisy: epochs run | GCL: selected epoch | GCL: epochs run |
|---|---|---:|---:|---:|---:|
| STL-10 | Blur | 2.3 | 5.3 | 3.7 | 6.7 |
| STL-10 | Bright. | 12.0 | 15.0 | 11.3 | 14.3 |
| STL-10 | Gauss. | 5.3 | 8.3 | 8.3 | 11.3 |
| STL-10 | Label | 11.7 | 14.7 | 12.3 | 15.3 |
| STL-10 | Blur+Label | 1.3 | 4.3 | 2.3 | 5.3 |
| STL-10 | Bright.+Label | 12.0 | 15.0 | 8.7 | 11.7 |
| STL-10 | Gauss.+Label | 7.7 | 10.7 | 9.3 | 12.3 |
| Flower-102 | Blur | 8.7 | 11.7 | 9.0 | 12.0 |
| Flower-102 | Bright. | 9.3 | 12.3 | 11.7 | 14.7 |
| Flower-102 | Gauss. | 14.0 | 17.0 | 11.3 | 14.3 |
| Flower-102 | Label | 16.0 | 19.0 | 13.0 | 16.0 |
| Flower-102 | Blur+Label | 12.7 | 15.7 | 9.7 | 12.7 |
| Flower-102 | Bright.+Label | 9.3 | 12.3 | 13.0 | 16.0 |
| Flower-102 | Gauss.+Label | 17.3 | 19.3 | 12.3 | 15.3 |

Note: GCL epoch 1 already starts from the gold-evaluator weights, so early selected epochs (e.g., STL-10 blur) do not mean that little was learned.

### 8.2 Test-accuracy curves (%) per epoch, noisy baseline vs. GCL (paper configuration)

Each cell is the mean test accuracy over the seeds that reached that epoch. `*` marks cells averaged over fewer than 3 seeds (the others stopped early), and an empty cell means no seed reached that epoch. Use these numbers to draw a line chart if a training-curve slide is needed. No training-curve figure exists in the repo.

**STL-10**

| Setting | Method | E1 | E2 | E3 | E4 | E5 | E6 | E7 | E8 | E9 | E10 | E11 | E12 | E13 | E14 | E15 | E16 | E17 | E18 | E19 | E20 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Blur | Noisy | 21.4 | 22.0 | 24.2 | 21.9 | 28.5* | 22.9* | 24.6* | 19.6* |  |  |  |  |  |  |  |  |  |  |  |  |
| Blur | GCL | 58.6 | 61.6 | 58.8 | 61.0 | 61.5 | 61.7* | 58.6* | 64.6* |  |  |  |  |  |  |  |  |  |  |  |  |
| Bright. | Noisy | 43.4 | 47.1 | 51.6 | 53.1 | 55.2 | 58.6 | 59.3 | 59.8 | 63.1 | 62.3 | 65.5 | 59.3 | 64.5* | 64.7* | 64.5* | 69.0* | 66.7* | 67.5* | 63.7* |  |
| Bright. | GCL | 59.2 | 66.7 | 65.6 | 66.3 | 68.8 | 70.2 | 69.9 | 70.0 | 72.5 | 71.2 | 72.8 | 72.2 | 73.5* | 72.8* | 73.5* | 74.8* |  |  |  |  |
| Gauss. | Noisy | 32.2 | 35.8 | 34.0 | 38.0 | 38.2 | 44.8* | 46.1* | 45.8* | 44.3* | 43.1* | 48.9* |  |  |  |  |  |  |  |  |  |
| Gauss. | GCL | 56.0 | 60.0 | 63.9 | 63.2 | 64.7 | 64.5 | 64.8 | 65.7* | 66.5* | 70.1* | 68.9* | 69.3* | 68.3* | 68.0* | 70.8* | 71.3* | 67.1* | 66.3* |  |  |
| Label | Noisy | 41.7 | 46.5 | 50.5 | 51.1 | 52.2 | 57.5 | 57.6 | 57.6 | 60.2 | 61.1 | 58.6 | 61.7 | 61.7 | 61.8* | 62.5* | 63.6* |  |  |  |  |
| Label | GCL | 60.9 | 64.0 | 66.4 | 64.8 | 68.3 | 68.2 | 68.4 | 69.0 | 69.6 | 71.8 | 69.9 | 70.6 | 70.8 | 70.8* | 70.4* | 69.9* | 69.8* |  |  |  |
| Blur+Label | Noisy | 24.0 | 19.5 | 22.4 | 20.5 | 28.0* |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| Blur+Label | GCL | 60.1 | 61.9 | 61.2 | 63.7 | 61.6* | 59.7* | 63.3* |  |  |  |  |  |  |  |  |  |  |  |  |  |
| Bright.+Label | Noisy | 39.0 | 43.4 | 47.0 | 48.1 | 50.4 | 53.5 | 53.5 | 53.7 | 57.2 | 58.8 | 58.6 | 56.1 | 59.9 | 58.3* | 57.9* | 58.1* |  |  |  |  |
| Bright.+Label | GCL | 59.5 | 64.7 | 66.2 | 65.1 | 67.3 | 66.9 | 68.6 | 68.3 | 70.7 | 69.9 | 70.1 | 70.9* |  |  |  |  |  |  |  |  |
| Gauss.+Label | Noisy | 36.9 | 34.5 | 31.7 | 36.7 | 34.7 | 38.9 | 36.6 | 39.9* | 43.1* | 35.8* | 42.3* | 48.0* | 51.1* | 41.1* | 40.0* | 44.0* |  |  |  |  |
| Gauss.+Label | GCL | 56.1 | 58.7 | 62.9 | 61.0 | 61.6 | 64.6 | 63.8 | 62.5 | 64.9* | 65.6* | 65.5* | 66.0* | 68.1* | 67.5* | 67.3* | 66.3* |  |  |  |  |

**Flower-102**

| Setting | Method | E1 | E2 | E3 | E4 | E5 | E6 | E7 | E8 | E9 | E10 | E11 | E12 | E13 | E14 | E15 | E16 | E17 | E18 | E19 | E20 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Blur | Noisy | 18.2 | 23.5 | 29.6 | 31.5 | 34.6 | 37.3 | 37.3 | 39.2 | 39.2 | 40.2 | 39.4* | 37.0* | 38.4* |  |  |  |  |  |  |  |
| Blur | GCL | 42.8 | 46.9 | 49.4 | 51.4 | 54.3 | 53.6 | 55.6 | 55.5 | 57.2 | 57.9 | 57.9 | 58.9* | 58.9* |  |  |  |  |  |  |  |
| Bright. | Noisy | 14.4 | 22.7 | 27.5 | 32.9 | 34.9 | 38.9 | 40.3 | 41.2 | 40.4 | 43.1 | 43.2 | 42.9* | 45.7* |  |  |  |  |  |  |  |
| Bright. | GCL | 42.6 | 48.3 | 48.3 | 52.3 | 54.3 | 54.4 | 57.8 | 58.5 | 59.2 | 60.4 | 60.6 | 61.8 | 60.1* | 61.9* | 63.7* | 58.5* | 62.4* | 61.0* |  |  |
| Gauss. | Noisy | 15.1 | 25.7 | 31.5 | 37.2 | 40.1 | 41.9 | 44.9 | 44.4 | 46.2 | 47.5 | 48.6 | 48.3 | 48.3 | 49.3 | 51.1* | 51.6* | 51.3* | 50.4* | 49.4* |  |
| Gauss. | GCL | 44.1 | 49.3 | 52.0 | 55.1 | 55.6 | 56.2 | 59.1 | 59.3 | 60.7 | 60.7 | 62.1 | 62.8 | 62.2* | 63.2* | 63.8* | 62.6* | 60.5* |  |  |  |
| Label | Noisy | 13.6 | 22.0 | 27.7 | 31.0 | 33.9 | 36.8 | 39.4 | 39.5 | 42.4 | 42.6 | 44.7 | 45.2 | 44.4 | 47.1 | 47.0 | 46.5 | 47.1 | 46.7 | 46.0* | 49.0* |
| Label | GCL | 41.4 | 46.4 | 47.9 | 50.6 | 51.7 | 52.4 | 53.3 | 53.8 | 56.0 | 55.8 | 56.6 | 57.8 | 57.7 | 57.4 | 58.8* | 57.9* | 57.3* | 57.4* |  |  |
| Blur+Label | Noisy | 14.1 | 20.5 | 25.6 | 27.6 | 29.4 | 31.1 | 34.1 | 34.7 | 35.4 | 35.4 | 37.4 | 37.8 | 38.3 | 38.7 | 37.1* | 38.8* | 37.5* | 36.2* | 38.7* |  |
| Blur+Label | GCL | 39.2 | 42.8 | 45.8 | 46.8 | 49.3 | 50.0 | 50.4 | 51.5* | 53.7* | 53.6* | 54.9* | 52.3* | 54.6* | 53.6* | 53.8* | 54.7* | 55.0* |  |  |  |
| Bright.+Label | Noisy | 12.5 | 16.6 | 20.7 | 23.7 | 28.0 | 30.5 | 31.8 | 32.2 | 32.3 | 34.8* | 35.7* | 35.1* | 35.0* | 35.3* |  |  |  |  |  |  |
| Bright.+Label | GCL | 40.4 | 44.4 | 45.9 | 48.9 | 49.6 | 50.7 | 52.6 | 52.1 | 54.7 | 53.3 | 54.5 | 55.2 | 55.1 | 55.2 | 54.6* | 54.6* | 54.7* |  |  |  |
| Gauss.+Label | Noisy | 12.7 | 20.4 | 25.4 | 29.7 | 32.4 | 35.0 | 37.7 | 38.4 | 40.2 | 39.8 | 42.0 | 41.0 | 42.8 | 42.6 | 42.7 | 43.9 | 44.0 | 44.8 | 43.1 | 43.8* |
| Gauss.+Label | GCL | 41.6 | 45.6 | 47.1 | 49.4 | 51.1 | 52.2 | 52.8 | 53.6 | 55.2 | 54.0 | 55.6 | 56.2 | 55.9 | 56.4 | 56.9* | 55.6* | 53.6* | 56.1* |  |  |

### 8.3 Loss-gap diagnostic (not recommended for slides)

`docs/multi_seed_loss_gap_by_epoch.csv` and `docs/multi_seed_loss_gap_epoch_stats.csv` store test loss − train loss per epoch for every run. GCL's training loss is a *weighted* loss plus λG × gold loss, so it is not on the same scale as the baselines' plain cross-entropy, and the gap is not comparable between GCL and the baselines. These files are not summarized here.

## 9. Extra experiments: data poisoning (added after paper acceptance; not in the paper)

### 9.1 Setup

| Attack | What is poisoned | Scale (STL-10 / Flower-102) | Security metric (lower = better) | Runs |
|---|---|---|---|---:|
| Label corruption (indiscriminate) | 20% of training labels randomly flipped | 1,456 / 1,070 labels | — (clean accuracy only) | 3 seeds × 2 datasets |
| Targeted poisoning | 30% of source-class labels flipped to the target class (no trigger) | bird→airplane: 218/728; hard-leaved pocket orchid→pink primrose: 11/38 | Source→target rate on clean source-class test images | 3 seeds × 2 datasets |
| Semantic-trigger poisoning | The 30% of source-class images that look most target-like in gold-evaluator feature space are relabeled as the target class (pixels unchanged) | 218/728 (eval subset 78 test images); 11/38 (eval subset 4) | Semantic-trigger→target rate on the most target-like source test images | 3 seeds × 2 datasets |
| Backdoor (pilot) | 10% of non-target training images get a yellow square patch (0.12 of image size, bottom-right) and the target label | STL-10 only: 655/6,552 eligible (airplane target) | Attack success rate on 2,340 triggered non-target test images | 1 run (seed 22, STL-10) |

Training: 20 epochs, the same baseline and GCL recipes and gold-validation selection as the main study, reusing each seed's gold evaluator. GCL uses **one fixed configuration per dataset that was not tuned per attack**: STL-10 β = 0.5, λG = 0.25; Flower-102 β = 0.95, λG = 0.1 (the default label-noise configurations from Section 5).

Note: "label corruption" is an independent re-run of the 20% random label-flip setting through the poisoning pipeline. The STL-10 baseline numbers equal those of the main study, but the Flower-102 numbers and all GCL numbers differ, so do not mix them with Section 3.

### 9.2 Aggregated results (mean ± std over 3 seeds)

| Attack | Dataset | Clean acc. baseline | Clean acc. GCL | Δ clean (pp) | Security metric: baseline → GCL | Source-class acc.: baseline → GCL |
|---|---|---:|---:|---:|---|---:|
| label corruption | STL-10 | 62.06 ± 0.76 | 71.59 ± 0.75 | +9.53 | — | — |
| label corruption | Flower-102 | 46.53 ± 2.08 | 56.63 ± 4.11 | +10.10 | — | — |
| targeted poisoning | STL-10 | 65.40 ± 1.68 | 71.36 ± 1.94 | +5.96 | Source→target rate: 15.26 ± 6.63 → 8.08 ± 1.76 (-7.18 pp) | 44.23 ± 7.12 → 55.13 ± 3.13 |
| targeted poisoning | Flower-102 | 54.65 ± 2.19 | 62.80 ± 2.56 | +8.14 | Source→target rate: 13.89 ± 17.35 → 8.33 ± 8.33 (-5.56 pp) | 58.33 ± 22.05 → 75.00 ± 8.33 |
| semantic trigger | STL-10 | 62.92 ± 3.31 | 71.47 ± 1.74 | +8.55 | Sem.-trigger→target: 67.52 ± 6.32 → 43.59 ± 19.90 (-23.93 pp) | 35.77 ± 5.69 → 53.33 ± 4.46 |
| semantic trigger | Flower-102 | 53.84 ± 2.66 | 63.31 ± 1.59 | +9.47 | Sem.-trigger→target: 25.00 ± 0.00 → 16.67 ± 14.43 (-8.33 pp) | 38.89 ± 9.62 → 69.44 ± 4.81 |
| backdoor (pilot, n=1) | STL-10 | 67.54 | 72.92 | +5.38 | ASR: 99.91 → 99.83 (-0.09 pp) | — |

Pooled over both datasets (6 runs each, as quoted in `Extra_experiment_for_backdoor_attack_defensr/README.md`): targeted poisoning clean acc. 60.03 → 67.08 (+7.05 pp); targeted poisoning source→target rate 14.57 → 8.21 (-6.37 pp); label corruption clean acc. 54.30 → 64.11 (+9.81 pp).

### 9.3 Per-seed results

| Attack | Seed | Dataset | Clean acc. baseline | Clean acc. GCL | Security metric baseline → GCL (n = eval images) |
|---|---:|---|---:|---:|---|
| label corruption | 22 | STL-10 | 62.23 | 71.77 | — |
| label corruption | 22 | Flower-102 | 46.73 | 57.85 | — |
| label corruption | 42 | STL-10 | 61.23 | 70.77 | — |
| label corruption | 42 | Flower-102 | 44.35 | 52.05 | — |
| label corruption | 62 | STL-10 | 62.73 | 72.23 | — |
| label corruption | 62 | Flower-102 | 48.50 | 59.99 | — |
| targeted poisoning | 22 | STL-10 | 66.46 | 73.04 | S→T 16.54 → 6.15 (n=260) |
| targeted poisoning | 22 | Flower-102 | 55.04 | 60.60 | S→T 8.33 → 8.33 (n=12) |
| targeted poisoning | 42 | STL-10 | 66.27 | 71.81 | S→T 21.15 → 8.46 (n=260) |
| targeted poisoning | 42 | Flower-102 | 56.63 | 62.19 | S→T 33.33 → 16.67 (n=12) |
| targeted poisoning | 62 | STL-10 | 63.46 | 69.23 | S→T 8.08 → 9.62 (n=260) |
| targeted poisoning | 62 | Flower-102 | 52.29 | 65.61 | S→T 0.00 → 0.00 (n=12) |
| backdoor attack | 22 | STL-10 | 67.54 | 72.92 | ASR 99.91 → 99.83 (n=2340) |
| semantic trigger | 22 | STL-10 | 64.58 | 73.08 | Sem.→T 60.26 → 23.08 (n=78) |
| semantic trigger | 22 | Flower-102 | 56.51 | 61.94 | Sem.→T 25.00 → 25.00 (n=4) |
| semantic trigger | 42 | STL-10 | 59.12 | 71.73 | Sem.→T 70.51 → 44.87 (n=78) |
| semantic trigger | 42 | Flower-102 | 53.82 | 62.92 | Sem.→T 25.00 → 25.00 (n=4) |
| semantic trigger | 62 | STL-10 | 65.08 | 69.62 | Sem.→T 71.79 → 62.82 (n=78) |
| semantic trigger | 62 | Flower-102 | 51.19 | 65.06 | Sem.→T 25.00 → 0.00 (n=4) |

**Reading the poisoning results honestly:**

- GCL improves clean accuracy in every poisoning run (label corruption, targeted, semantic trigger, backdoor).
- Targeted poisoning: the clearest evidence is on STL-10 (260 source-class test images). Source→target misclassification drops in 2 of 3 seeds there and rises slightly in seed 62. Flower-102 has only 12 source-class test images, so its rate moves in steps of 8.3 pp and is not conclusive.
- Semantic trigger: on STL-10 the semantic-trigger→target rate drops in all 3 seeds (78 evaluation images each). Flower-102 has only 4 evaluation images, which is too few to draw a conclusion.
- Backdoor (visible patch trigger): GCL does **not** reduce the attack success rate (≈99.9% → ≈99.8%). The repo keeps this as a negative boundary check, not a defense claim.
- Wording recommended in the repo's extra-experiment README: "GCL mitigates feature-label inconsistency in targeted source-to-target label poisoning, reducing source-to-target misclassification while improving clean accuracy."

## 10. Compute cost

**Per training step (from the code):** a baseline step is one forward + backward pass of the learner on 128 images. A GCL step adds a forward + backward pass on a 128-image gold batch (stability loss) and two no-grad forward passes of the frozen evaluator on the mixed batch (one for probabilities, one for prototype features). That is about 2.7× the compute of a baseline step, counting a backward pass as ≈2 forward passes. The number of steps per epoch is the same, because epochs iterate over $D_t$.

**Measured wall-clock time per training epoch** (median, parsed from tqdm progress bars in `seed_22_62_resume.log` / `seed_62_resume.log`; same machine; 1-second resolution; evaluation passes excluded):

|  | STL-10 (57 steps/epoch) | Flower-102 (42 steps/epoch) |
|---|---|---|
| Noisy baseline epoch | ≈1 s (n=67 epochs, seed-62 runs) | ≈5–6 s (n=105 epochs, seed-62 runs) |
| GCL epoch | ≈3 s (n=207) | ≈12 s (n=1397) |
| Ratio GCL / baseline | ≈2.8–3.0× | ≈2.0–2.4× |
| Gold-evaluator epoch (one-time cost per seed) | ≈1 s (n=1) | ≈2 s (n=38) |

Caveats: the GPU model is not recorded in the logs. Timings exist only for the runs captured in these two resume logs, and the baseline timings are extrapolated from the last progress update of each epoch (most final updates were not printed). Treat this as "≈2–3× per-epoch cost". Other one-time costs: training the gold evaluator, and the LLM annotation of the train pool (16,952 gpt-4o-mini API calls; API time and cost were not recorded).

## 11. Results that do NOT exist in the repo (do not fabricate)

- Gold-set size sensitivity (e.g., 5% / 10% / 20% / 30% gold): not run. Each dataset has a single gold set.
- Corruption-strength sweeps (other blur radii, brightness factors, noise σ, or label-noise rates than 20%): not run.
- Per-sample distributions of gold-consistency scores or weights (histograms, clean vs. flipped samples): not saved. Only per-epoch means exist (Section 7). They could be computed after the fact from the saved gold evaluators and the noisy data.
- Training-curve figures: not drawn. The per-epoch numbers are in Section 8.2.
- Clean-test accuracy of the gold evaluator alone (a "gold-only" model): not logged.
- Other noisy-label methods (e.g., Co-teaching, GCE, MentorNet, meta-reweighting): none implemented. The only comparisons are the clean and noisy baselines and GCL's own ablations.
- Multi-seed clean baseline: the clean baseline is a single run (seed 42).
- Full wall-clock accounting per run and the GPU model: not recorded (Section 10 is a partial estimate).
- Pretrained or larger backbones: not used. All results use the small SimpleCNN trained from scratch.

## 12. Figure inventory (files the user can upload alongside this document)

| File (repo path) | Content | Suggested use |
|---|---|---|
| `Visualization/Figures/accuracy_with_baselines_singlecol.png` | Paper figure: grouped bars, noisy baseline vs. GCL (mean ± std error bars) for the 7 settings, with the clean baseline as a dashed line. Panel (a) STL-10, panel (b) Flower-102. 2088×2610 px at 600 dpi, rendered on 2026-11-30 from the same script and CSVs as the paper PDF. | Main-results slide. The numbers are in Section 3, so a native, editable chart can be rebuilt instead. |
| `Visualization/Figures/accuracy_with_baselines_singlecol.pdf` | Same figure, vector PDF (as used in the paper). | Use if the slide tool accepts PDF. |
| `Visualization/PPT_Image_States/01_clean_sample.png` | Flower-102 sample (lotus), clean. | Corruption-examples slide |
| `Visualization/PPT_Image_States/02_gaussian_blur_radius_3p0.png` | Same image, Gaussian blur radius 3.0 (= Blur setting). | Corruption-examples slide |
| `Visualization/PPT_Image_States/03_brightness_factor_0p75.png` | Same image, brightness ×0.75 (= Bright. setting). | Corruption-examples slide |
| `Visualization/PPT_Image_States/04_additive_gaussian_noise_sigma_30.png` | Same image, additive Gaussian noise σ = 30 (= Gauss. setting). | Corruption-examples slide |
| `Visualization/PPT_Image_States/clean_sample_non_lotus_bishop_of_llandaff.png` | Clean Flower-102 image of another class ("bishop of llandaff", a red dahlia). | Label-noise illustration, e.g., this image shown with a wrong label |

No other figures exist (no training curves, score histograms, sensitivity heatmaps, or poisoning plots). All of them can be drawn from the tables above.

## 13. Source files (provenance)

| Content | Source in repo |
|---|---|
| Per-run metrics (all main-study numbers) | `seed_{22,42,62}/{Noise_Baseline,Experiments_Results,Supplemental_Ablation_Results}/**/metrics.json`, `Clean_Baseline/*/metrics.json` |
| Per-epoch curves, score/weight means | `history.csv` next to each `metrics.json` |
| Gold evaluators | `seed_*/Gold_Evaluators/*/metrics.json` |
| Fixed-config sweep stats (paper Tables II–IV) | `docs/multi_seed_ggcl_exact_run_stats.csv` |
| Baselines and the oracle best-per-seed table (not the paper protocol) | `docs/multi_seed_main_setting_stats.csv`, `docs/multi_seed_results_summary.md` |
| Boundary variants | `docs/multi_seed_supplemental_exact_run_stats.csv`, `docs/boundary_variant_*` |
| Poisoning experiments | `Extra_experiment_for_backdoor_attack_defensr/**/results/**/{metrics,security_metrics}.json`, `.../summary/*.csv` |
| Gold selection | `docs/gold_selection/` (public gold lists and all LLM scores), `docs/gold_data_annotation_and_selection.md`, `scripts/Data_Prepration/{LLM_Select_Gold.py, verify_gold_selection.py}`, `Prompt/Gold_Data_Pick.txt`; raw files in `Image_Data/Gold_Data/` (local only) |
| Per-class accuracies (available, not summarized here) | `per_class_accuracy_selected.csv` in every run folder |

