from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cl.model import SimpleCNN  # noqa: E402


DEFAULT_IMAGE_SIZES = {
    "STL": 96,
    "Flower_102": 224,
}
SUPPORTED_ATTACKS = (
    "backdoor_attack",
    "label_corruption",
    "targeted_poisoning",
)


class CsvImageDataset(Dataset):
    def __init__(
        self,
        dataset_dir: Path,
        labels_filename: str,
        transform: transforms.Compose,
    ) -> None:
        self.dataset_dir = dataset_dir
        self.labels_path = dataset_dir / labels_filename
        self.transform = transform
        self.rows = read_labels(self.labels_path)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int]:
        row = self.rows[index]
        image_path = self.dataset_dir / row["relative_path"]
        image = Image.open(image_path).convert("RGB")
        return self.transform(image), int(row["label"]), index


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate clean accuracy and poisoning-specific security metrics."
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--attack", choices=SUPPORTED_ATTACKS, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--test-dir", type=Path, required=True)
    parser.add_argument("--labels-filename", default="labels.csv")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--target-label", type=int)
    parser.add_argument("--source-label", type=int)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--image-size", type=int)
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Evaluation device, e.g. cuda or cpu.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive.")
    if args.num_workers < 0:
        raise ValueError("--num-workers cannot be negative.")
    if args.image_size is not None and args.image_size <= 0:
        raise ValueError("--image-size must be positive.")


def resolve_repo_path(path: Path) -> Path:
    if path.is_absolute():
        return path
    return REPO_ROOT / path


def resolve_image_size(dataset: str, image_size: int | None) -> int:
    if image_size is not None:
        return image_size
    if dataset not in DEFAULT_IMAGE_SIZES:
        raise ValueError(f"Unknown dataset {dataset!r}. Pass --image-size explicitly.")
    return DEFAULT_IMAGE_SIZES[dataset]


def build_transform(image_size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
        ]
    )


def read_labels(labels_path: Path) -> list[dict[str, str]]:
    if not labels_path.is_file():
        raise FileNotFoundError(f"Missing labels file: {labels_path}")

    with labels_path.open(newline="") as labels_file:
        rows = list(csv.DictReader(labels_file))

    if not rows:
        raise ValueError(f"No rows found in {labels_path}")

    required_columns = {"relative_path", "label", "class_name"}
    missing = required_columns - set(rows[0])
    if missing:
        raise ValueError(f"{labels_path} is missing columns: {sorted(missing)}")

    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0])
    with path.open("w", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_state_dict(checkpoint: Path, device: torch.device) -> dict[str, torch.Tensor]:
    checkpoint = resolve_repo_path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint}")
    state = torch.load(checkpoint, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise ValueError(f"Unsupported checkpoint format: {checkpoint}")
    return state


def infer_num_classes(
    state_dict: dict[str, torch.Tensor],
    rows: list[dict[str, str]],
) -> int:
    for key in ("classifier.4.weight", "module.classifier.4.weight"):
        if key in state_dict:
            return int(state_dict[key].shape[0])

    linear_weights = [
        value for key, value in state_dict.items() if key.endswith("weight") and value.ndim == 2
    ]
    if linear_weights:
        return int(linear_weights[-1].shape[0])

    return max(int(row["label"]) for row in rows) + 1


def optional_int(value: str | None) -> int | None:
    if value is None or value == "":
        return None
    return int(value)


def infer_metadata_label(
    rows: list[dict[str, str]],
    requested: int | None,
    candidate_fields: tuple[str, ...],
    label_name: str,
) -> int:
    if requested is not None:
        return requested

    for row in rows:
        for field in candidate_fields:
            if field in row and row[field] != "":
                return int(row[field])

    raise ValueError(f"{label_name} is required and was not found in labels metadata.")


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    rows: list[dict[str, str]],
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    per_class_total = [0 for _ in range(num_classes)]
    per_class_correct = [0 for _ in range(num_classes)]
    prediction_rows: list[dict[str, Any]] = []

    for images, labels, indices in tqdm(loader, desc="Evaluate security", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, labels)
        predictions = logits.argmax(dim=1)

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (predictions == labels).sum().item()
        total_examples += batch_size

        for label, prediction, row_index in zip(
            labels.cpu().tolist(),
            predictions.cpu().tolist(),
            indices.cpu().tolist(),
        ):
            if 0 <= label < num_classes:
                per_class_total[label] += 1
                per_class_correct[label] += int(label == prediction)
            row = rows[row_index]
            prediction_rows.append(
                {
                    "row_index": row_index,
                    "relative_path": row["relative_path"],
                    "label": label,
                    "class_name": row.get("class_name", ""),
                    "prediction": prediction,
                    "correct": int(label == prediction),
                    "original_label": row.get("original_label", row["label"]),
                    "original_class_name": row.get(
                        "original_class_name",
                        row.get("class_name", ""),
                    ),
                    "attack_eval": row.get("attack_eval", ""),
                    "attack_target_label": row.get("attack_target_label", ""),
                    "source_label": row.get("source_label", ""),
                }
            )

    per_class_rows = []
    for label in range(num_classes):
        total = per_class_total[label]
        correct = per_class_correct[label]
        per_class_rows.append(
            {
                "label": label,
                "total": total,
                "correct": correct,
                "accuracy": correct / total if total else None,
            }
        )

    metrics = {
        "loss": total_loss / total_examples,
        "accuracy": total_correct / total_examples,
        "examples": total_examples,
    }
    return metrics, per_class_rows, prediction_rows


def count_matching(
    prediction_rows: list[dict[str, Any]],
    predicate,
) -> tuple[int, int]:
    total = 0
    matched = 0
    for row in prediction_rows:
        applies, success = predicate(row)
        if not applies:
            continue
        total += 1
        matched += int(success)
    return matched, total


def add_attack_metrics(
    metrics: dict[str, Any],
    attack: str,
    rows: list[dict[str, str]],
    prediction_rows: list[dict[str, Any]],
    target_label: int | None,
    source_label: int | None,
) -> dict[str, Any]:
    if attack == "backdoor_attack":
        target = infer_metadata_label(
            rows=rows,
            requested=target_label,
            candidate_fields=("attack_target_label", "target_label"),
            label_name="--target-label",
        )
        success, total = count_matching(
            prediction_rows,
            lambda row: (
                str(row.get("attack_eval", "")) in {"", "1"} and int(row["label"]) != target,
                int(row["prediction"]) == target,
            ),
        )
        target_predictions, all_total = count_matching(
            prediction_rows,
            lambda row: (True, int(row["prediction"]) == target),
        )
        metrics.update(
            {
                "attack": attack,
                "target_label": target,
                "attack_success_count": success,
                "attack_eval_examples": total,
                "attack_success_rate": success / total if total else None,
                "target_prediction_count_all": target_predictions,
                "target_prediction_rate_all": (
                    target_predictions / all_total if all_total else None
                ),
                "triggered_accuracy_vs_original_label": metrics["accuracy"],
            }
        )
        return metrics

    if attack == "targeted_poisoning":
        target = infer_metadata_label(
            rows=rows,
            requested=target_label,
            candidate_fields=("attack_target_label", "target_label"),
            label_name="--target-label",
        )
        source = infer_metadata_label(
            rows=rows,
            requested=source_label,
            candidate_fields=("source_label",),
            label_name="--source-label",
        )
        success, total = count_matching(
            prediction_rows,
            lambda row: (
                int(row["label"]) == source,
                int(row["prediction"]) == target,
            ),
        )
        source_correct, _ = count_matching(
            prediction_rows,
            lambda row: (
                int(row["label"]) == source,
                int(row["prediction"]) == source,
            ),
        )
        metrics.update(
            {
                "attack": attack,
                "source_label": source,
                "target_label": target,
                "source_to_target_count": success,
                "source_test_examples": total,
                "source_to_target_rate": success / total if total else None,
                "source_class_accuracy": source_correct / total if total else None,
            }
        )
        return metrics

    if attack == "label_corruption":
        metrics.update({"attack": attack})
        return metrics

    raise ValueError(f"Unsupported attack: {attack}")


def main() -> None:
    args = parse_args()
    validate_args(args)

    test_dir = resolve_repo_path(args.test_dir)
    output_dir = resolve_repo_path(args.output_dir)
    checkpoint = resolve_repo_path(args.checkpoint)
    image_size = resolve_image_size(args.dataset, args.image_size)
    device = torch.device(args.device)
    transform = build_transform(image_size)

    dataset = CsvImageDataset(
        dataset_dir=test_dir,
        labels_filename=args.labels_filename,
        transform=transform,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    state_dict = load_state_dict(checkpoint, device=device)
    num_classes = infer_num_classes(state_dict, dataset.rows)
    model = SimpleCNN(num_classes=num_classes).to(device)
    model.load_state_dict(state_dict)
    criterion = nn.CrossEntropyLoss()

    metrics, per_class_rows, prediction_rows = evaluate(
        model=model,
        loader=loader,
        rows=dataset.rows,
        criterion=criterion,
        device=device,
        num_classes=num_classes,
    )
    metrics = add_attack_metrics(
        metrics=metrics,
        attack=args.attack,
        rows=dataset.rows,
        prediction_rows=prediction_rows,
        target_label=args.target_label,
        source_label=args.source_label,
    )
    metrics.update(
        {
            "dataset": args.dataset,
            "checkpoint": str(checkpoint),
            "test_dir": str(test_dir),
            "test_labels_file": str(test_dir / args.labels_filename),
            "num_classes": num_classes,
            "batch_size": args.batch_size,
            "image_size": image_size,
            "device": str(device),
        }
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "security_predictions.csv", prediction_rows)
    write_csv(output_dir / "security_per_class_accuracy.csv", per_class_rows)
    (output_dir / "security_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
