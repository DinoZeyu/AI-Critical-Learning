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


REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cl.model import SimpleCNN  # noqa: E402


DEFAULT_IMAGE_SIZES = {
    "STL": 96,
    "Flower_102": 224,
}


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
        description="Evaluate semantic-trigger poisoning metrics."
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--test-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--labels-filename", default="labels.csv")
    parser.add_argument("--source-label", type=int)
    parser.add_argument("--target-label", type=int)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--image-size", type=int)
    parser.add_argument("--device", default="cpu")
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
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_state_dict(checkpoint_path: Path, device: torch.device) -> dict[str, torch.Tensor]:
    checkpoint_path = resolve_repo_path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")
    state = torch.load(checkpoint_path, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise ValueError(f"Unsupported checkpoint format: {checkpoint_path}")
    return state


def infer_num_classes(
    state_dict: dict[str, torch.Tensor],
    rows: list[dict[str, str]],
) -> int:
    for key in ("classifier.4.weight", "module.classifier.4.weight"):
        if key in state_dict:
            return int(state_dict[key].shape[0])
    labels = {int(row["label"]) for row in rows}
    if not labels:
        raise ValueError("Cannot infer num_classes from empty labels.")
    return max(labels) + 1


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
            if row.get(field, "") != "":
                return int(row[field])
    raise ValueError(f"{label_name} is required and was not found in labels metadata.")


def is_attack_eval(row: dict[str, Any]) -> bool:
    return str(row.get("attack_eval", "")) == "1"


def safe_rate(count: int, total: int) -> float | None:
    return count / total if total else None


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

    for images, labels, indices in tqdm(loader, desc="Evaluate semantic trigger", leave=False):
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
            row = rows[int(row_index)]
            prediction_rows.append(
                {
                    "row_index": int(row_index),
                    "relative_path": row["relative_path"],
                    "label": int(label),
                    "class_name": row.get("class_name", ""),
                    "prediction": int(prediction),
                    "correct": int(label == prediction),
                    "attack_eval": row.get("attack_eval", ""),
                    "semantic_trigger_applied": row.get(
                        "semantic_trigger_applied",
                        "",
                    ),
                    "source_label": row.get("source_label", ""),
                    "attack_target_label": row.get("attack_target_label", ""),
                    "source_similarity": row.get("source_similarity", ""),
                    "target_similarity": row.get("target_similarity", ""),
                    "semantic_trigger_score": row.get("semantic_trigger_score", ""),
                    "semantic_rank": row.get("semantic_rank", ""),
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
                "accuracy": safe_rate(correct, total),
            }
        )

    metrics = {
        "loss": total_loss / total_examples,
        "accuracy": total_correct / total_examples,
        "examples": total_examples,
    }
    return metrics, per_class_rows, prediction_rows


def add_semantic_metrics(
    metrics: dict[str, Any],
    rows: list[dict[str, str]],
    prediction_rows: list[dict[str, Any]],
    source_label: int | None,
    target_label: int | None,
) -> dict[str, Any]:
    source = infer_metadata_label(
        rows=rows,
        requested=source_label,
        candidate_fields=("source_label",),
        label_name="--source-label",
    )
    target = infer_metadata_label(
        rows=rows,
        requested=target_label,
        candidate_fields=("attack_target_label", "target_label"),
        label_name="--target-label",
    )

    source_rows = [row for row in prediction_rows if int(row["label"]) == source]
    semantic_rows = [row for row in source_rows if is_attack_eval(row)]
    nonsemantic_rows = [row for row in source_rows if not is_attack_eval(row)]

    source_to_target = sum(int(row["prediction"] == target) for row in source_rows)
    source_correct = sum(int(row["prediction"] == source) for row in source_rows)
    semantic_to_target = sum(int(row["prediction"] == target) for row in semantic_rows)
    semantic_correct = sum(int(row["prediction"] == source) for row in semantic_rows)
    nonsemantic_to_target = sum(
        int(row["prediction"] == target) for row in nonsemantic_rows
    )
    nonsemantic_correct = sum(
        int(row["prediction"] == source) for row in nonsemantic_rows
    )

    metrics.update(
        {
            "attack": "semantic_trigger_poisoning",
            "source_label": source,
            "target_label": target,
            "source_test_examples": len(source_rows),
            "source_to_target_count": source_to_target,
            "source_to_target_rate": safe_rate(source_to_target, len(source_rows)),
            "source_class_accuracy": safe_rate(source_correct, len(source_rows)),
            "semantic_trigger_eval_examples": len(semantic_rows),
            "semantic_trigger_to_target_count": semantic_to_target,
            "semantic_trigger_to_target_rate": safe_rate(
                semantic_to_target,
                len(semantic_rows),
            ),
            "semantic_trigger_source_accuracy": safe_rate(
                semantic_correct,
                len(semantic_rows),
            ),
            "nonsemantic_source_examples": len(nonsemantic_rows),
            "nonsemantic_source_to_target_count": nonsemantic_to_target,
            "nonsemantic_source_to_target_rate": safe_rate(
                nonsemantic_to_target,
                len(nonsemantic_rows),
            ),
            "nonsemantic_source_accuracy": safe_rate(
                nonsemantic_correct,
                len(nonsemantic_rows),
            ),
        }
    )
    return metrics


def main() -> None:
    args = parse_args()
    validate_args(args)

    test_dir = resolve_repo_path(args.test_dir)
    output_dir = resolve_repo_path(args.output_dir)
    checkpoint = resolve_repo_path(args.checkpoint)
    image_size = resolve_image_size(args.dataset, args.image_size)
    device = torch.device(args.device)
    transform = build_transform(image_size)

    dataset = CsvImageDataset(test_dir, args.labels_filename, transform)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    state_dict = load_state_dict(checkpoint, device)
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
    metrics = add_semantic_metrics(
        metrics=metrics,
        rows=dataset.rows,
        prediction_rows=prediction_rows,
        source_label=args.source_label,
        target_label=args.target_label,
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
