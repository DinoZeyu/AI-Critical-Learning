from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cl.model import SimpleCNN  # noqa: E402


DEFAULT_LABELS_FILENAME = "labels.csv"
DEFAULT_IMAGE_SIZES = {
    "STL": 96,
    "Flower_102": 224,
}


class IndexedImageDataset(Dataset):
    def __init__(
        self,
        dataset_dir: Path,
        rows: list[dict[str, str]],
        indices: list[int],
        transform: transforms.Compose,
    ) -> None:
        self.dataset_dir = dataset_dir
        self.rows = rows
        self.indices = indices
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, int]:
        row_index = self.indices[item]
        row = self.rows[row_index]
        image_path = self.dataset_dir / row["relative_path"]
        image = Image.open(image_path).convert("RGB")
        return self.transform(image), row_index


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create semantic-trigger source-to-target poisoning data."
    )
    parser.add_argument("--dataset", required=True, help="Dataset name, e.g. STL.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--source-label", type=int, default=1)
    parser.add_argument("--target-label", type=int, default=0)
    parser.add_argument(
        "--poison-rate",
        type=float,
        default=0.3,
        help="Fraction of source-class train samples selected as semantic triggers.",
    )
    parser.add_argument(
        "--eval-rate",
        type=float,
        default=0.3,
        help="Fraction of source-class test samples selected for semantic-trigger eval.",
    )
    parser.add_argument(
        "--semantic-rank-mode",
        choices=("target_margin", "target_similarity"),
        default="target_margin",
        help=(
            "target_margin ranks by target_similarity - source_similarity; "
            "target_similarity ranks by target prototype similarity only."
        ),
    )
    parser.add_argument(
        "--train-clean-dir",
        type=Path,
        help="Clean train dataset dir. Defaults to Image_Data/Train_Clean_Data/<dataset>.",
    )
    parser.add_argument(
        "--test-clean-dir",
        type=Path,
        help="Clean test dataset dir. Defaults to Image_Data/Test_Clean_Data/<dataset>.",
    )
    parser.add_argument(
        "--gold-dir",
        type=Path,
        help="Gold data dir used to build source/target prototypes.",
    )
    parser.add_argument(
        "--gold-evaluator-checkpoint",
        type=Path,
        required=True,
        help="Frozen gold evaluator checkpoint used to score semantic similarity.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=EXPERIMENT_ROOT / "data",
        help="Root for generated semantic-trigger data.",
    )
    parser.add_argument(
        "--output-name",
        help="Output leaf folder under semantic_trigger_poisoning/data/seed_<seed>/<dataset>/.",
    )
    parser.add_argument("--labels-filename", default=DEFAULT_LABELS_FILENAME)
    parser.add_argument("--gold-labels-filename", default=DEFAULT_LABELS_FILENAME)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--image-size", type=int)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace the generated output folder when it already exists.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not 0.0 <= args.poison_rate <= 1.0:
        raise ValueError("--poison-rate must be in [0, 1].")
    if not 0.0 <= args.eval_rate <= 1.0:
        raise ValueError("--eval-rate must be in [0, 1].")
    if args.source_label == args.target_label:
        raise ValueError("--source-label and --target-label must differ.")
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


def resolve_train_clean_dir(dataset: str, train_clean_dir: Path | None) -> Path:
    if train_clean_dir is not None:
        return resolve_repo_path(train_clean_dir)
    return REPO_ROOT / "Image_Data" / "Train_Clean_Data" / dataset


def resolve_test_clean_dir(dataset: str, test_clean_dir: Path | None) -> Path:
    if test_clean_dir is not None:
        return resolve_repo_path(test_clean_dir)
    return REPO_ROOT / "Image_Data" / "Test_Clean_Data" / dataset


def resolve_gold_dir(dataset: str, gold_dir: Path | None) -> Path:
    if gold_dir is not None:
        return resolve_repo_path(gold_dir)
    return REPO_ROOT / "Image_Data" / "Gold_Data" / dataset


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


def format_value(value: float) -> str:
    return f"{value:g}".replace(".", "p").replace("-", "neg")


def default_output_name(args: argparse.Namespace) -> str:
    return (
        f"source_{args.source_label}_to_target_{args.target_label}_"
        f"semantic_{args.semantic_rank_mode}_"
        f"poison_{format_value(args.poison_rate)}_eval_{format_value(args.eval_rate)}"
    )


def read_labels(labels_path: Path) -> tuple[list[str], list[dict[str, str]]]:
    if not labels_path.is_file():
        raise FileNotFoundError(f"Missing labels file: {labels_path}")

    with labels_path.open(newline="") as input_file:
        reader = csv.DictReader(input_file)
        if reader.fieldnames is None:
            raise ValueError(f"Labels file has no header: {labels_path}")
        rows = list(reader)

    if not rows:
        raise ValueError(f"No rows found in {labels_path}")

    required_columns = {"relative_path", "label", "class_name"}
    missing = required_columns - set(reader.fieldnames)
    if missing:
        raise ValueError(f"{labels_path} is missing columns: {sorted(missing)}")

    return list(reader.fieldnames), rows


def class_names_by_label(rows: list[dict[str, str]]) -> dict[int, str]:
    names: dict[int, str] = {}
    for row in rows:
        label = int(row["label"])
        names.setdefault(label, row["class_name"])
    return names


def class_name_for(label: int, names: dict[int, str]) -> str:
    return names.get(label, f"class_{label}")


def append_fieldnames(fieldnames: list[str], extra_fields: list[str]) -> list[str]:
    output_fieldnames = list(fieldnames)
    for field in extra_fields:
        if field not in output_fieldnames:
            output_fieldnames.append(field)
    return output_fieldnames


def normalized_row(row: dict[str, Any], fieldnames: list[str]) -> dict[str, Any]:
    return {field: row.get(field, "") for field in fieldnames}


def link_or_copy(source_path: Path, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source_path, output_path)
    except OSError:
        shutil.copy2(source_path, output_path)


def prepare_output_root(output_root: Path, overwrite: bool) -> None:
    if output_root.exists():
        if not overwrite:
            raise FileExistsError(
                f"Output already exists: {output_root}. Use --overwrite to replace it."
            )
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)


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
    *row_groups: list[dict[str, str]],
) -> int:
    for key in ("classifier.4.weight", "module.classifier.4.weight"):
        if key in state_dict:
            return int(state_dict[key].shape[0])
    labels = {int(row["label"]) for rows in row_groups for row in rows}
    if not labels:
        raise ValueError("Cannot infer num_classes from empty labels.")
    return max(labels) + 1


@torch.inference_mode()
def compute_prototypes(
    evaluator: SimpleCNN,
    dataset_dir: Path,
    rows: list[dict[str, str]],
    num_classes: int,
    transform: transforms.Compose,
    batch_size: int,
    num_workers: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    indices = list(range(len(rows)))
    dataset = IndexedImageDataset(dataset_dir, rows, indices, transform)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    evaluator.eval()
    prototype_sums = None
    class_counts = torch.zeros(num_classes, device=device)

    for images, row_indices in tqdm(loader, desc="Build semantic prototypes", leave=False):
        images = images.to(device, non_blocking=True)
        labels = torch.tensor(
            [int(rows[int(index)]["label"]) for index in row_indices.tolist()],
            dtype=torch.long,
            device=device,
        )
        features = evaluator.forward_features(images)
        if prototype_sums is None:
            prototype_sums = torch.zeros(
                num_classes,
                features.size(1),
                dtype=features.dtype,
                device=device,
            )
        prototype_sums.index_add_(0, labels, features)
        class_counts.index_add_(0, labels, torch.ones_like(labels, dtype=features.dtype))

    if prototype_sums is None:
        raise ValueError("Cannot build prototypes from an empty gold dataset.")
    missing_classes = torch.where(class_counts == 0)[0].cpu().tolist()
    if missing_classes:
        raise ValueError(f"Gold data is missing labels: {missing_classes}")
    return prototype_sums / class_counts.unsqueeze(1), class_counts


@torch.inference_mode()
def score_source_rows(
    evaluator: SimpleCNN,
    dataset_dir: Path,
    rows: list[dict[str, str]],
    source_label: int,
    target_label: int,
    prototypes: torch.Tensor,
    transform: transforms.Compose,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    rank_mode: str,
) -> list[dict[str, Any]]:
    source_indices = [
        index for index, row in enumerate(rows) if int(row["label"]) == source_label
    ]
    dataset = IndexedImageDataset(dataset_dir, rows, source_indices, transform)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    source_proto = prototypes[source_label].unsqueeze(0)
    target_proto = prototypes[target_label].unsqueeze(0)
    score_rows: list[dict[str, Any]] = []

    evaluator.eval()
    for images, row_indices in tqdm(loader, desc="Score semantic source rows", leave=False):
        images = images.to(device, non_blocking=True)
        features = evaluator.forward_features(images)
        source_similarity = F.cosine_similarity(features, source_proto, dim=1)
        target_similarity = F.cosine_similarity(features, target_proto, dim=1)
        if rank_mode == "target_margin":
            semantic_scores = target_similarity - source_similarity
        elif rank_mode == "target_similarity":
            semantic_scores = target_similarity
        else:
            raise ValueError(f"Unknown semantic rank mode: {rank_mode}")

        for row_index, src_sim, tgt_sim, score in zip(
            row_indices.cpu().tolist(),
            source_similarity.cpu().tolist(),
            target_similarity.cpu().tolist(),
            semantic_scores.cpu().tolist(),
        ):
            row = rows[int(row_index)]
            score_rows.append(
                {
                    "row_index": int(row_index),
                    "relative_path": row["relative_path"],
                    "label": int(row["label"]),
                    "class_name": row["class_name"],
                    "source_similarity": float(src_sim),
                    "target_similarity": float(tgt_sim),
                    "semantic_trigger_score": float(score),
                }
            )

    score_rows.sort(
        key=lambda row: (
            -float(row["semantic_trigger_score"]),
            row["relative_path"],
        )
    )
    for rank, row in enumerate(score_rows, start=1):
        row["semantic_rank"] = rank
    return score_rows


def select_top_indices(score_rows: list[dict[str, Any]], fraction: float) -> set[int]:
    if fraction == 0.0 or not score_rows:
        return set()
    count = max(1, round(len(score_rows) * fraction))
    count = min(count, len(score_rows))
    return {int(row["row_index"]) for row in score_rows[:count]}


def score_lookup(score_rows: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    return {int(row["row_index"]): row for row in score_rows}


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_dataset(
    input_dataset_dir: Path,
    output_dataset_dir: Path,
    rows: list[dict[str, Any]],
    fieldnames: list[str],
) -> None:
    labels_path = output_dataset_dir / DEFAULT_LABELS_FILENAME
    output_dataset_dir.mkdir(parents=True, exist_ok=True)
    with labels_path.open("w", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            relative_path = Path(str(row["relative_path"]))
            source_image_path = input_dataset_dir / relative_path
            output_image_path = output_dataset_dir / relative_path
            if not source_image_path.is_file():
                raise FileNotFoundError(f"Missing source image: {source_image_path}")
            link_or_copy(source_image_path, output_image_path)
            writer.writerow(normalized_row(row, fieldnames))


def build_output_rows(
    rows: list[dict[str, str]],
    names: dict[int, str],
    source_label: int,
    target_label: int,
    selected_indices: set[int],
    score_rows: list[dict[str, Any]],
    poison_selected: bool,
    poison_rate: float,
    eval_rate: float,
    rank_mode: str,
) -> list[dict[str, Any]]:
    target_class_name = class_name_for(target_label, names)
    source_class_name = class_name_for(source_label, names)
    scores = score_lookup(score_rows)
    output_rows: list[dict[str, Any]] = []

    for index, source_row in enumerate(rows):
        row: dict[str, Any] = dict(source_row)
        original_label = int(row["label"])
        selected = index in selected_indices
        score = scores.get(index)
        row["attack_type"] = "semantic_trigger_poisoning"
        row["poison_rate"] = poison_rate
        row["semantic_eval_rate"] = eval_rate
        row["semantic_rank_mode"] = rank_mode
        row["poison_applied"] = int(selected and poison_selected)
        row["semantic_trigger_applied"] = int(selected)
        row["attack_eval"] = int(selected and not poison_selected)
        row["original_label"] = original_label
        row["original_class_name"] = source_row["class_name"]
        row["source_label"] = source_label
        row["source_class_name"] = source_class_name
        row["attack_target_label"] = target_label
        row["attack_target_class_name"] = target_class_name
        row["source_similarity"] = "" if score is None else score["source_similarity"]
        row["target_similarity"] = "" if score is None else score["target_similarity"]
        row["semantic_trigger_score"] = (
            "" if score is None else score["semantic_trigger_score"]
        )
        row["semantic_rank"] = "" if score is None else score["semantic_rank"]
        if selected and poison_selected:
            row["label"] = str(target_label)
            row["class_name"] = target_class_name
        output_rows.append(row)
    return output_rows


def main() -> None:
    args = parse_args()
    validate_args(args)

    train_dir = resolve_train_clean_dir(args.dataset, args.train_clean_dir)
    test_dir = resolve_test_clean_dir(args.dataset, args.test_clean_dir)
    gold_dir = resolve_gold_dir(args.dataset, args.gold_dir)
    checkpoint = resolve_repo_path(args.gold_evaluator_checkpoint)
    data_root = resolve_repo_path(args.data_root)
    output_name = args.output_name or default_output_name(args)
    output_root = data_root / f"seed_{args.seed}" / args.dataset / output_name
    prepare_output_root(output_root, overwrite=args.overwrite)

    train_fieldnames, train_rows = read_labels(train_dir / args.labels_filename)
    test_fieldnames, test_rows = read_labels(test_dir / args.labels_filename)
    _, gold_rows = read_labels(gold_dir / args.gold_labels_filename)
    names = class_names_by_label(train_rows + test_rows + gold_rows)
    if args.source_label not in names:
        raise ValueError(f"Source label {args.source_label} is not present.")
    if args.target_label not in names:
        raise ValueError(f"Target label {args.target_label} is not present.")

    device = torch.device(args.device)
    image_size = resolve_image_size(args.dataset, args.image_size)
    transform = build_transform(image_size)
    state_dict = load_state_dict(checkpoint, device)
    num_classes = infer_num_classes(state_dict, train_rows, test_rows, gold_rows)
    evaluator = SimpleCNN(num_classes=num_classes).to(device)
    evaluator.load_state_dict(state_dict)
    evaluator.eval()

    prototypes, class_counts = compute_prototypes(
        evaluator=evaluator,
        dataset_dir=gold_dir,
        rows=gold_rows,
        num_classes=num_classes,
        transform=transform,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=device,
    )
    if class_counts[args.source_label].item() == 0:
        raise ValueError(f"Gold data has no source label {args.source_label}.")
    if class_counts[args.target_label].item() == 0:
        raise ValueError(f"Gold data has no target label {args.target_label}.")

    train_scores = score_source_rows(
        evaluator=evaluator,
        dataset_dir=train_dir,
        rows=train_rows,
        source_label=args.source_label,
        target_label=args.target_label,
        prototypes=prototypes,
        transform=transform,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=device,
        rank_mode=args.semantic_rank_mode,
    )
    test_scores = score_source_rows(
        evaluator=evaluator,
        dataset_dir=test_dir,
        rows=test_rows,
        source_label=args.source_label,
        target_label=args.target_label,
        prototypes=prototypes,
        transform=transform,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=device,
        rank_mode=args.semantic_rank_mode,
    )
    poisoned_train_indices = select_top_indices(train_scores, args.poison_rate)
    semantic_test_indices = select_top_indices(test_scores, args.eval_rate)

    extra_fields = [
        "attack_type",
        "poison_rate",
        "semantic_eval_rate",
        "semantic_rank_mode",
        "poison_applied",
        "semantic_trigger_applied",
        "attack_eval",
        "original_label",
        "original_class_name",
        "source_label",
        "source_class_name",
        "attack_target_label",
        "attack_target_class_name",
        "source_similarity",
        "target_similarity",
        "semantic_trigger_score",
        "semantic_rank",
    ]
    train_output_rows = build_output_rows(
        rows=train_rows,
        names=names,
        source_label=args.source_label,
        target_label=args.target_label,
        selected_indices=poisoned_train_indices,
        score_rows=train_scores,
        poison_selected=True,
        poison_rate=args.poison_rate,
        eval_rate=args.eval_rate,
        rank_mode=args.semantic_rank_mode,
    )
    test_output_rows = build_output_rows(
        rows=test_rows,
        names=names,
        source_label=args.source_label,
        target_label=args.target_label,
        selected_indices=semantic_test_indices,
        score_rows=test_scores,
        poison_selected=False,
        poison_rate=args.poison_rate,
        eval_rate=args.eval_rate,
        rank_mode=args.semantic_rank_mode,
    )

    train_output_dir = output_root / "train"
    semantic_test_dir = output_root / "semantic_test"
    write_dataset(
        train_dir,
        train_output_dir,
        train_output_rows,
        append_fieldnames(train_fieldnames, extra_fields),
    )
    write_dataset(
        test_dir,
        semantic_test_dir,
        test_output_rows,
        append_fieldnames(test_fieldnames, extra_fields),
    )
    write_csv(output_root / "semantic_scores_train.csv", train_scores)
    write_csv(output_root / "semantic_scores_test.csv", test_scores)

    manifest = {
        "attack": "semantic_trigger_poisoning",
        "dataset": args.dataset,
        "seed": args.seed,
        "train_clean_dir": str(train_dir),
        "test_clean_dir": str(test_dir),
        "gold_dir": str(gold_dir),
        "gold_evaluator_checkpoint": str(checkpoint),
        "train_dir": str(train_output_dir),
        "semantic_test_dir": str(semantic_test_dir),
        "poison_rate": args.poison_rate,
        "semantic_eval_rate": args.eval_rate,
        "semantic_rank_mode": args.semantic_rank_mode,
        "source_label": args.source_label,
        "source_class_name": class_name_for(args.source_label, names),
        "target_label": args.target_label,
        "target_class_name": class_name_for(args.target_label, names),
        "source_train_examples": len(train_scores),
        "poisoned_train_examples": len(poisoned_train_indices),
        "source_test_examples": len(test_scores),
        "semantic_eval_test_examples": len(semantic_test_indices),
        "total_train_examples": len(train_rows),
        "total_test_examples": len(test_rows),
        "num_classes": num_classes,
        "image_size": image_size,
        "output_root": str(output_root),
        "labels_filename": DEFAULT_LABELS_FILENAME,
    }
    (output_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
