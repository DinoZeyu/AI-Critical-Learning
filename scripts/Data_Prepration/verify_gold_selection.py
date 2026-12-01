"""Check that the published LLM scores reproduce the published gold sets.

docs/gold_selection/<dataset>_llm_scores.csv holds the gpt-4o-mini score of every
image in the training pool; the gold sets used in the paper were selected from
these scores. This script re-runs the selection step of LLM_Select_Gold.py on
them with the settings used for the paper and checks that the result equals
docs/gold_selection/<dataset>_gold_set.csv image for image. It makes no API
calls and needs no image files.

Run from the repository root:

    python scripts/Data_Prepration/verify_gold_selection.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from LLM_Select_Gold import (  # noqa: E402
    DEFAULT_GOLD_RATIO,
    DEFAULT_QUALITY_THRESHOLD,
    REPO_ROOT,
    select_gold_rows,
)

GOLD_SELECTION_DIR = REPO_ROOT / "docs" / "gold_selection"

# Settings used for the paper's gold sets, as recorded in each dataset's
# selection summary. They are NOT the script defaults.
PAPER_SETTINGS = {
    "STL": dict(
        gold_ratio=0.30,
        quality_threshold=0.90,
        min_gold_per_class=0,
        fallback_quality_threshold=0.85,
        fill_target_shortfall=True,
    ),
    "Flower_102": dict(
        gold_ratio=0.20,
        quality_threshold=0.90,
        min_gold_per_class=5,
        fallback_quality_threshold=0.0,
        fill_target_shortfall=False,
    ),
}
DEFAULT_SETTINGS = dict(
    gold_ratio=DEFAULT_GOLD_RATIO,
    quality_threshold=DEFAULT_QUALITY_THRESHOLD,
    min_gold_per_class=0,
    fallback_quality_threshold=0.0,
    fill_target_shortfall=False,
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def image_path(row: dict[str, str]) -> str:
    # LLM_Select_Gold.py identifies rows by their path inside Train_Clean_Data/<dataset>/.
    return f"images/{row['image_filename']}"


def main() -> int:
    all_match = True
    for dataset, settings in PAPER_SETTINGS.items():
        scores = read_csv(GOLD_SELECTION_DIR / f"{dataset}_llm_scores.csv")
        annotations = [{**row, "relative_path": image_path(row)} for row in scores]
        published = {image_path(row) for row in read_csv(GOLD_SELECTION_DIR / f"{dataset}_gold_set.csv")}
        flagged = {image_path(row) for row in scores if row["in_gold_set"] == "1"}

        selected, _ = select_gold_rows(annotations=annotations, original_rows=annotations, **settings)
        reproduced = {row["relative_path"] for row in selected}
        match = reproduced == published == flagged
        all_match &= match

        gold_scores = [float(row["data_reliance"]) for row in annotations if row["relative_path"] in published]
        defaults_selected, _ = select_gold_rows(
            annotations=annotations, original_rows=annotations, **DEFAULT_SETTINGS
        )
        classes = {row["label"] for row in annotations}
        empty = len(classes - {row["label"] for row in defaults_selected})

        print(f"{dataset}")
        print("  settings: " + ", ".join(f"{key}={value}" for key, value in settings.items()))
        print(
            f"  reproduced {len(reproduced)} gold images from {len(annotations)} scores; "
            f"identical to {dataset}_gold_set.csv: {'yes' if match else 'NO'}"
        )
        print(
            "  gold scores: "
            f">= 0.93: {sum(s >= 0.93 for s in gold_scores)}, "
            f"0.90-0.93: {sum(0.90 <= s < 0.93 for s in gold_scores)}, "
            f"< 0.90: {sum(s < 0.90 for s in gold_scores)}"
        )
        print(
            f"  for comparison, the script defaults (gold_ratio={DEFAULT_GOLD_RATIO}, "
            f"quality_threshold={DEFAULT_QUALITY_THRESHOLD}) would select {len(defaults_selected)} "
            f"images ({empty} of {len(classes)} classes empty)"
        )
    return 0 if all_match else 1


if __name__ == "__main__":
    raise SystemExit(main())
