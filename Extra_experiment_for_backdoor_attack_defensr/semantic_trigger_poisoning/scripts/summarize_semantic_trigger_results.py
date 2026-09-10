from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
METHODS = ("baseline", "gcl")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize semantic-trigger poisoning baseline-vs-GCL results."
    )
    parser.add_argument(
        "--experiment-root",
        type=Path,
        default=EXPERIMENT_ROOT,
        help="semantic_trigger_poisoning folder.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Summary output dir. Defaults to <experiment-root>/summary.",
    )
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def value_delta(left: Any, right: Any) -> Any:
    if left is None or right is None:
        return None
    return left - right


def collect_method_rows(experiment_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    results_root = experiment_root / "results"
    if not results_root.is_dir():
        return rows

    for seed_dir in sorted(results_root.glob("seed_*")):
        if not seed_dir.is_dir():
            continue
        seed = seed_dir.name.removeprefix("seed_")
        for dataset_dir in sorted(path for path in seed_dir.iterdir() if path.is_dir()):
            dataset = dataset_dir.name
            for method in METHODS:
                run_dir = dataset_dir / method
                train_metrics = read_json(run_dir / "metrics.json")
                security_metrics = read_json(run_dir / "security_metrics.json")
                if train_metrics is None or security_metrics is None:
                    continue
                rows.append(
                    {
                        "attack": "semantic_trigger_poisoning",
                        "seed": seed,
                        "dataset": dataset,
                        "method": method,
                        "clean_accuracy_selected": train_metrics.get(
                            "test_accuracy_at_selected_epoch"
                        ),
                        "clean_accuracy_peak": train_metrics.get(
                            "max_test_accuracy_observed"
                        ),
                        "semantic_trigger_to_target_rate": security_metrics.get(
                            "semantic_trigger_to_target_rate"
                        ),
                        "semantic_trigger_to_target_count": security_metrics.get(
                            "semantic_trigger_to_target_count"
                        ),
                        "semantic_trigger_eval_examples": security_metrics.get(
                            "semantic_trigger_eval_examples"
                        ),
                        "semantic_trigger_source_accuracy": security_metrics.get(
                            "semantic_trigger_source_accuracy"
                        ),
                        "source_to_target_rate": security_metrics.get(
                            "source_to_target_rate"
                        ),
                        "source_class_accuracy": security_metrics.get(
                            "source_class_accuracy"
                        ),
                        "nonsemantic_source_to_target_rate": security_metrics.get(
                            "nonsemantic_source_to_target_rate"
                        ),
                        "nonsemantic_source_accuracy": security_metrics.get(
                            "nonsemantic_source_accuracy"
                        ),
                        "target_label": security_metrics.get("target_label"),
                        "source_label": security_metrics.get("source_label"),
                        "run_dir": str(run_dir),
                    }
                )
    return rows


def collect_comparison_rows(method_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows_by_key: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for row in method_rows:
        key = (str(row["seed"]), str(row["dataset"]))
        rows_by_key.setdefault(key, {})[str(row["method"])] = row

    comparison_rows: list[dict[str, Any]] = []
    for (seed, dataset), methods in sorted(rows_by_key.items()):
        baseline = methods.get("baseline")
        gcl = methods.get("gcl")
        if baseline is None or gcl is None:
            continue

        comparison_rows.append(
            {
                "attack": "semantic_trigger_poisoning",
                "seed": seed,
                "dataset": dataset,
                "baseline_clean_accuracy_selected": baseline.get(
                    "clean_accuracy_selected"
                ),
                "gcl_clean_accuracy_selected": gcl.get("clean_accuracy_selected"),
                "clean_accuracy_delta_gcl_minus_baseline": value_delta(
                    gcl.get("clean_accuracy_selected"),
                    baseline.get("clean_accuracy_selected"),
                ),
                "baseline_semantic_trigger_to_target_rate": baseline.get(
                    "semantic_trigger_to_target_rate"
                ),
                "gcl_semantic_trigger_to_target_rate": gcl.get(
                    "semantic_trigger_to_target_rate"
                ),
                "semantic_trigger_rate_reduction_baseline_minus_gcl": value_delta(
                    baseline.get("semantic_trigger_to_target_rate"),
                    gcl.get("semantic_trigger_to_target_rate"),
                ),
                "baseline_semantic_trigger_source_accuracy": baseline.get(
                    "semantic_trigger_source_accuracy"
                ),
                "gcl_semantic_trigger_source_accuracy": gcl.get(
                    "semantic_trigger_source_accuracy"
                ),
                "semantic_trigger_eval_examples": gcl.get(
                    "semantic_trigger_eval_examples"
                )
                or baseline.get("semantic_trigger_eval_examples"),
                "target_label": gcl.get("target_label") or baseline.get("target_label"),
                "source_label": gcl.get("source_label") or baseline.get("source_label"),
                "baseline_run_dir": baseline.get("run_dir"),
                "gcl_run_dir": gcl.get("run_dir"),
            }
        )
    return comparison_rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fmt_percent(value: Any) -> str:
    if value is None:
        return ""
    return f"{100 * float(value):.2f}"


def write_markdown(path: Path, comparison_rows: list[dict[str, Any]]) -> None:
    lines = [
        "# Semantic-Trigger Poisoning Result Summary",
        "",
        "| Seed | Dataset | Baseline SemTrigger->Target | GCL SemTrigger->Target | Reduction | Baseline Clean | GCL Clean | Eval N |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in comparison_rows:
        lines.append(
            "| {seed} | {dataset} | {baseline_attack} | {gcl_attack} | "
            "{reduction} | {baseline_clean} | {gcl_clean} | {eval_n} |".format(
                seed=row["seed"],
                dataset=row["dataset"],
                baseline_attack=fmt_percent(
                    row["baseline_semantic_trigger_to_target_rate"]
                ),
                gcl_attack=fmt_percent(row["gcl_semantic_trigger_to_target_rate"]),
                reduction=fmt_percent(
                    row["semantic_trigger_rate_reduction_baseline_minus_gcl"]
                ),
                baseline_clean=fmt_percent(row["baseline_clean_accuracy_selected"]),
                gcl_clean=fmt_percent(row["gcl_clean_accuracy_selected"]),
                eval_n=row["semantic_trigger_eval_examples"] or "",
            )
        )
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    args = parse_args()
    experiment_root = args.experiment_root.resolve()
    output_dir = (args.output_dir or experiment_root / "summary").resolve()
    method_rows = collect_method_rows(experiment_root)
    comparison_rows = collect_comparison_rows(method_rows)

    write_csv(output_dir / "semantic_trigger_method_results.csv", method_rows)
    write_csv(output_dir / "semantic_trigger_baseline_vs_gcl.csv", comparison_rows)
    write_markdown(output_dir / "semantic_trigger_baseline_vs_gcl.md", comparison_rows)

    print(f"Wrote {len(method_rows)} method rows.")
    print(f"Wrote {len(comparison_rows)} paired comparison rows.")
    print(f"Summary directory: {output_dir}")


if __name__ == "__main__":
    main()
