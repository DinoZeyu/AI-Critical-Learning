from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


EXTRA_ROOT = Path(__file__).resolve().parents[1]
ATTACKS = ("backdoor_attack", "label_corruption", "targeted_poisoning")
METHODS = ("baseline", "gcl")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize extra poisoning baseline-vs-GCL results."
    )
    parser.add_argument(
        "--extra-root",
        type=Path,
        default=EXTRA_ROOT,
        help="Extra experiment root folder.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Summary output dir. Defaults to <extra-root>/summary.",
    )
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def metric_value(security_metrics: dict[str, Any]) -> tuple[str, Any]:
    attack = security_metrics.get("attack")
    if attack == "backdoor_attack":
        return "attack_success_rate", security_metrics.get("attack_success_rate")
    if attack == "targeted_poisoning":
        return "source_to_target_rate", security_metrics.get("source_to_target_rate")
    if attack == "label_corruption":
        return "clean_accuracy", security_metrics.get("accuracy")
    return "security_metric", None


def collect_method_rows(extra_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for attack in ATTACKS:
        results_root = extra_root / attack / "results"
        if not results_root.is_dir():
            continue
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
                    security_metric_name, security_metric = metric_value(security_metrics)
                    rows.append(
                        {
                            "attack": attack,
                            "seed": seed,
                            "dataset": dataset,
                            "method": method,
                            "clean_accuracy_selected": train_metrics.get(
                                "test_accuracy_at_selected_epoch"
                            ),
                            "clean_accuracy_peak": train_metrics.get(
                                "max_test_accuracy_observed"
                            ),
                            "security_metric_name": security_metric_name,
                            "security_metric": security_metric,
                            "attack_success_rate": security_metrics.get(
                                "attack_success_rate"
                            ),
                            "source_to_target_rate": security_metrics.get(
                                "source_to_target_rate"
                            ),
                            "source_class_accuracy": security_metrics.get(
                                "source_class_accuracy"
                            ),
                            "eval_accuracy": security_metrics.get("accuracy"),
                            "target_label": security_metrics.get("target_label"),
                            "source_label": security_metrics.get("source_label"),
                            "run_dir": str(run_dir),
                        }
                    )
    return rows


def collect_comparison_rows(method_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows_by_key: dict[tuple[str, str, str], dict[str, dict[str, Any]]] = {}
    for row in method_rows:
        key = (str(row["attack"]), str(row["seed"]), str(row["dataset"]))
        rows_by_key.setdefault(key, {})[str(row["method"])] = row

    comparison_rows: list[dict[str, Any]] = []
    for (attack, seed, dataset), methods in sorted(rows_by_key.items()):
        baseline = methods.get("baseline")
        gcl = methods.get("gcl")
        if baseline is None or gcl is None:
            continue

        baseline_security = baseline.get("security_metric")
        gcl_security = gcl.get("security_metric")
        security_reduction = None
        if baseline_security is not None and gcl_security is not None:
            security_reduction = baseline_security - gcl_security

        comparison_rows.append(
            {
                "attack": attack,
                "seed": seed,
                "dataset": dataset,
                "security_metric_name": baseline.get("security_metric_name"),
                "baseline_clean_accuracy_selected": baseline.get(
                    "clean_accuracy_selected"
                ),
                "gcl_clean_accuracy_selected": gcl.get("clean_accuracy_selected"),
                "clean_accuracy_delta_gcl_minus_baseline": value_delta(
                    gcl.get("clean_accuracy_selected"),
                    baseline.get("clean_accuracy_selected"),
                ),
                "baseline_security_metric": baseline_security,
                "gcl_security_metric": gcl_security,
                "security_metric_reduction_baseline_minus_gcl": security_reduction,
                "target_label": gcl.get("target_label") or baseline.get("target_label"),
                "source_label": gcl.get("source_label") or baseline.get("source_label"),
                "baseline_run_dir": baseline.get("run_dir"),
                "gcl_run_dir": gcl.get("run_dir"),
            }
        )
    return comparison_rows


def value_delta(left: Any, right: Any) -> Any:
    if left is None or right is None:
        return None
    return left - right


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
        "# Extra Poisoning Result Summary",
        "",
        "| Attack | Seed | Dataset | Metric | Baseline | GCL | Reduction | Baseline Clean | GCL Clean |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in comparison_rows:
        lines.append(
            "| {attack} | {seed} | {dataset} | {metric} | {baseline} | {gcl} | "
            "{reduction} | {baseline_clean} | {gcl_clean} |".format(
                attack=row["attack"],
                seed=row["seed"],
                dataset=row["dataset"],
                metric=row["security_metric_name"],
                baseline=fmt_percent(row["baseline_security_metric"]),
                gcl=fmt_percent(row["gcl_security_metric"]),
                reduction=fmt_percent(
                    row["security_metric_reduction_baseline_minus_gcl"]
                ),
                baseline_clean=fmt_percent(row["baseline_clean_accuracy_selected"]),
                gcl_clean=fmt_percent(row["gcl_clean_accuracy_selected"]),
            )
        )
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    args = parse_args()
    extra_root = args.extra_root.resolve()
    output_dir = (args.output_dir or extra_root / "summary").resolve()
    method_rows = collect_method_rows(extra_root)
    comparison_rows = collect_comparison_rows(method_rows)

    write_csv(output_dir / "poisoning_method_results.csv", method_rows)
    write_csv(output_dir / "poisoning_baseline_vs_gcl.csv", comparison_rows)
    write_markdown(output_dir / "poisoning_baseline_vs_gcl.md", comparison_rows)

    print(f"Wrote {len(method_rows)} method rows.")
    print(f"Wrote {len(comparison_rows)} paired comparison rows.")
    print(f"Summary directory: {output_dir}")


if __name__ == "__main__":
    main()
