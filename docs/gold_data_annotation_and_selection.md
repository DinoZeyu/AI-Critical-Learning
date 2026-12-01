Gold Data Annotation and Selection
==================================

Correction
----------

An earlier version of this document, and the description of the gold set in the
paper, stated that the gold set keeps at most 20% of each class with
data_reliance >= 0.93. Those values are only the default arguments of
LLM_Select_Gold.py. The gold sets used in every experiment were selected with a
0.90 threshold: the top 30% of each class for STL-10, and about 20% of each
class with at least 5 images per class for Flower-102. The exact settings and
outcomes are in "Selection Used in the Paper" below.

The reported results are not affected. Every experiment used exactly these gold
sets, and the paper's Table I reports their actual sizes (3,120 STL-10 and 1,204
Flower-102 images). The gold image lists and all LLM scores are published in
docs/gold_selection/.


Purpose
-------

The goal of this step is to build a high-quality gold set from the existing
train clean data.

To avoid overlap between the training set and the gold set, any image selected
as gold is copied into Image_Data/Gold_Data/<dataset>/ and its row is removed
from Image_Data/Train_Clean_Data/<dataset>/labels.csv.

Each run splits the gold set into a stratified gold-train part and a
gold-validation part (310 STL-10 / 134 Flower-102 validation images):

- Gold-train is used to train the gold evaluator. GCL also trains on it through
  the gold stability loss.
- Gold-validation is used for checkpoint selection by every method. The clean
  and noisy baselines use gold data only for this validation split; they never
  train on it.

The original train clean image files are not deleted. Only the train labels are
rewritten, and the original full labels file is backed up before rewriting.


Input Data
----------

The script reads datasets from:

Image_Data/Train_Clean_Data/<dataset>/

For this project, the two expected datasets are:

Image_Data/Train_Clean_Data/STL/
Image_Data/Train_Clean_Data/Flower_102/

Each dataset folder is expected to contain:

images/
labels.csv

The labels.csv file must include at least these columns:

index
relative_path
label
class_name

The relative_path column points from the dataset root to the image file. For
example:

images/train_00000.png


Prompt
------

The OpenAI prompt is stored at:

Prompt/Gold_Data_Pick.txt

The prompt asks the model to judge whether an image-label pair is suitable for
a high-quality gold reference set. For each image, the model returns a strict
JSON object with:

data_reliance
rationale
alternative_class

data_reliance is a score from 0.00 to 1.00. Higher means the image-label pair
is more reliable as gold data.


Annotation Step
---------------

The script sends each image-label pair to the OpenAI API using:

gpt-4o-mini

For each row in the source labels file, the script:

1. Reads the image from Train_Clean_Data/<dataset>/<relative_path>.
2. Encodes the image as a base64 data URL.
3. Sends the image, target label id, target label name, dataset name, and class
   list to the OpenAI API.
4. Parses the model JSON response.
5. Appends the annotation record to:

Image_Data/Gold_Data/<dataset>/annotations.jsonl

annotations.jsonl contains one JSON record per image. This file stores the
complete LLM scoring result, not only the final gold subset.

The annotation process is resumable. If the script is interrupted, running the
same command again will read the existing annotations.jsonl file, skip images
that already have annotations, and continue with the remaining images.

Do not use --overwrite unless you intentionally want to delete the previous
annotations and start over.


Selection Strategy
------------------

After all rows are annotated, the script selects gold data class by class:

1. Quota:
   Each class gets a quota of --gold-ratio times its size. Quotas are rounded
   per class (largest remainder), so the total equals --gold-ratio times the
   pool size.

2. Quality threshold:
   Only images with data_reliance >= --quality-threshold are eligible.

3. Ranking within each class:
   Eligible images are sorted by data_reliance (ties: images without an
   alternative_class first, then lower index), and the top images up to the
   quota are selected.

4. Optional top-ups:
   - --fill-target-shortfall: if fewer eligible images than the quota exist,
     fill the quota with the class's next highest-scoring images whose score is
     >= --fallback-quality-threshold.
   - --min-gold-per-class N: if a class still has fewer than N gold images,
     fill up to N with its next highest-scoring images whose score is
     >= --fallback-quality-threshold. The default fallback threshold is 0.0, so
     these images can have any score.

If a class still has fewer gold images than its quota, the shortfall is
recorded in the selection summary.

The script defaults are --gold-ratio 0.20 and --quality-threshold 0.93, with no
top-ups. These defaults were not used for the paper.


Selection Used in the Paper
---------------------------

Both gold sets were selected with a 0.90 threshold, with different quotas:

| | STL-10 | Flower-102 |
|---|---|---|
| Training pool | 10,400 images (1,040 per class) | 6,552 images (102 classes) |
| --gold-ratio | 0.30 | 0.20 (default) |
| --quality-threshold | 0.90 | 0.90 |
| Top-ups | --fill-target-shortfall with --fallback-quality-threshold 0.85 (never triggered) | --min-gold-per-class 5 (fallback threshold 0.0) |
| Gold images | 3,120 (312 per class) | 1,204 (5 to 41 per class; 18.4% of the pool) |

STL-10: every class had at least 314 images scoring >= 0.90, so every class got
its full quota of 312 and every gold image scores >= 0.90.

Flower-102: 12 classes had fewer eligible images than their quota. In 10 of
them, fewer than 5 images reached 0.90, so the minimum-per-class top-up added
the class's highest-scoring remaining images regardless of score (43 images,
scores 0.10 to 0.88). These images keep their original dataset labels. Their
low scores mean that gpt-4o-mini could not confirm fine-grained classes such as
watercress, ball moss and prince of wales feathers.

Score composition of the gold sets:

| data_reliance | STL-10 | Flower-102 |
|---|---:|---:|
| >= 0.93 | 2,937 (94.1%) | 599 (49.8%) |
| 0.90 to 0.93 | 183 (5.9%) | 562 (46.7%) |
| < 0.90 (minimum-per-class top-up) | 0 | 43 (3.6%) |
| Total | 3,120 | 1,204 |

For comparison, the script defaults (0.93, 20%, no top-ups) applied to the same
scores would select 2,001 STL-10 and 599 Flower-102 gold images, leaving 41
Flower-102 classes without any gold image.

The original command lines were not logged. The flags below are the values
recorded in each dataset's selection summary, and they reproduce both gold sets
exactly from the saved scores:

    python scripts/Data_Prepration/LLM_Select_Gold.py --dataset STL \
        --gold-ratio 0.30 --quality-threshold 0.90 \
        --fill-target-shortfall --fallback-quality-threshold 0.85

    python scripts/Data_Prepration/LLM_Select_Gold.py --dataset Flower_102 \
        --quality-threshold 0.90 --min-gold-per-class 5


Published Gold Sets and Scores
------------------------------

Image_Data/ is not tracked in git, and the gpt-4o-mini scores cannot be
regenerated exactly, because API outputs vary and model versions change. The
scores and gold sets used for the paper are therefore published in
docs/gold_selection/:

- <dataset>_gold_set.csv: the gold images used in all experiments (3,120
  STL-10, 1,204 Flower-102).
- <dataset>_llm_scores.csv: the gpt-4o-mini score of every image in the
  training pool, with an in_gold_set flag (1 = gold).
- <dataset>_selection_summary.csv: per-class counts from the selection run.

Columns:

- index, image_filename: position and file name of the image in
  Train_Clean_Data/<dataset>/.
- label, class_name: the original dataset label.
- source_split, source_index (and source_filename for Flower-102): where the
  image comes from in the original dataset release.
- data_reliance: the gpt-4o-mini score.
- alternative_class: the class the model suggested instead, if any. Empty or
  "null" means none.
- selected_by (gold-set files only): score_threshold, or min_per_class_fallback
  for the 43 Flower-102 top-up images.

To check that the published scores and settings reproduce the published gold
sets (no API calls and no image files needed):

    python scripts/Data_Prepration/verify_gold_selection.py


Output Files
------------

After running the script for STL, the expected output is:

Image_Data/Gold_Data/STL/
  annotations.jsonl
  labels.csv
  selection_summary.csv
  selection_summary.json
  images/

After running the script for Flower_102, the expected output is:

Image_Data/Gold_Data/Flower_102/
  annotations.jsonl
  labels.csv
  selection_summary.csv
  selection_summary.json
  images/


Gold labels.csv
---------------

Gold_Data/<dataset>/labels.csv is the evaluator label file.

It includes the copied gold image path and the original source path. Important
columns include:

relative_path
  Path to the copied gold image inside Gold_Data/<dataset>/.

original_relative_path
  Original path inside Train_Clean_Data/<dataset>/.

original_image_path
  Full original image path before copying.

label
  Class id.

class_name
  Class name.

data_reliance
  LLM score used for gold selection.

rationale
  Short model explanation for the score.

alternative_class
  The model's suggested alternative class if the original label looked wrong or
  ambiguous. This is null when the original label appears correct.


Train Labels After Split
------------------------

The script rewrites:

Image_Data/Train_Clean_Data/<dataset>/labels.csv

After rewriting, this labels.csv file no longer contains rows selected as gold.
Training code that reads Train_Clean_Data/<dataset>/labels.csv will therefore
not train on gold evaluator images.

The original full train labels file is backed up once at:

Image_Data/Train_Clean_Data/<dataset>/labels_before_gold_split.csv

The original image files under Train_Clean_Data/<dataset>/images/ are not
deleted. They remain available for traceability and recovery, but the selected
gold rows are no longer referenced by the train labels.csv file.


How To Run
----------

Run from the repository root. To reproduce the paper's selection settings, use
the commands in "Selection Used in the Paper". Without those flags, the script
uses its defaults (--gold-ratio 0.20, --quality-threshold 0.93), which were not
used for the paper.

New API calls produce new scores, so annotating from scratch will not give
exactly the same gold sets. Use docs/gold_selection/ for the exact sets.

For a small API smoke test:

    python scripts/Data_Prepration/LLM_Select_Gold.py --dataset STL --limit 20

When using --limit, the script only annotates a small number of images and will
not perform final gold selection unless --select-partial is also passed. This is
intended for debugging only.


API Key Safety
--------------

The OpenAI API key should be stored in:

.env

Example:

OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini

.env is ignored by git and should not be committed. The repository keeps
.env.example as a safe template without any real key.


Important Notes
---------------

This process uses the OpenAI API, so it does not require a Superpod GPU. Runtime
depends mainly on the number of images, network/API latency, and OpenAI rate
limits.

The main cost is API usage. The script may take many hours for a full dataset.

If a run is interrupted, rerun the same command without --overwrite. The script
will continue from the existing annotations.jsonl file.

Once annotations.jsonl is complete, rerunning the script with different
selection flags makes no API calls. It only redoes the selection, which replaces
the gold outputs and rewrites the train labels from the backup file.
