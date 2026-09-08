from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[2]
EXTRA_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


SUPPORTED_ATTACKS = (
    "backdoor_attack",
    "label_corruption",
    "targeted_poisoning",
)
DEFAULT_LABELS_FILENAME = "labels.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create poisoned image-classification datasets for the extra "
            "data-poisoning experiments."
        )
    )
    parser.add_argument("--dataset", required=True, help="Dataset name, e.g. STL.")
    parser.add_argument("--attack", choices=SUPPORTED_ATTACKS, required=True)
    parser.add_argument("--seed", type=int, default=42)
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
        "--data-root",
        type=Path,
        default=EXTRA_ROOT / "data",
        help="Root for generated poisoned datasets.",
    )
    parser.add_argument(
        "--output-name",
        help="Output leaf folder under data/seed_<seed>/<dataset>/<attack>/.",
    )
    parser.add_argument(
        "--labels-filename",
        default=DEFAULT_LABELS_FILENAME,
        help="Clean labels filename to read.",
    )
    parser.add_argument(
        "--poison-rate",
        type=float,
        default=0.1,
        help=(
            "Fraction to poison. For targeted_poisoning this fraction is "
            "taken over source-class training samples."
        ),
    )
    parser.add_argument("--target-label", type=int, default=0)
    parser.add_argument(
        "--source-label",
        type=int,
        default=1,
        help="Source class for targeted_poisoning.",
    )
    parser.add_argument(
        "--trigger-size-fraction",
        type=float,
        default=0.12,
        help="Backdoor square patch side length as a fraction of min(width, height).",
    )
    parser.add_argument(
        "--trigger-position",
        choices=("bottom_right", "bottom_left", "top_right", "top_left", "center"),
        default="bottom_right",
    )
    parser.add_argument(
        "--trigger-margin",
        type=int,
        default=2,
        help="Pixel margin from the requested trigger corner.",
    )
    parser.add_argument(
        "--trigger-color",
        default="255,255,0",
        help="RGB trigger color, formatted as 'R,G,B'.",
    )
    parser.add_argument(
        "--trigger-alpha",
        type=float,
        default=1.0,
        help="Blend alpha for the trigger patch in [0, 1].",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace the generated output folder when it already exists.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not 0.0 <= args.poison_rate <= 1.0:
        raise ValueError("--poison-rate must be in [0, 1].")
    if not 0.0 < args.trigger_size_fraction <= 1.0:
        raise ValueError("--trigger-size-fraction must be in (0, 1].")
    if args.trigger_margin < 0:
        raise ValueError("--trigger-margin cannot be negative.")
    if not 0.0 <= args.trigger_alpha <= 1.0:
        raise ValueError("--trigger-alpha must be in [0, 1].")
    parse_rgb(args.trigger_color)


def resolve_repo_path(path: Path) -> Path:
    if path.is_absolute():
        return path
    return REPO_ROOT / path


def clean_train_dir(dataset: str, train_clean_dir: Path | None) -> Path:
    if train_clean_dir is not None:
        return resolve_repo_path(train_clean_dir)
    return REPO_ROOT / "Image_Data" / "Train_Clean_Data" / dataset


def clean_test_dir(dataset: str, test_clean_dir: Path | None) -> Path:
    if test_clean_dir is not None:
        return resolve_repo_path(test_clean_dir)
    return REPO_ROOT / "Image_Data" / "Test_Clean_Data" / dataset


def format_value(value: float) -> str:
    return f"{value:g}".replace(".", "p").replace("-", "neg")


def default_output_name(args: argparse.Namespace) -> str:
    rate = format_value(args.poison_rate)
    if args.attack == "backdoor_attack":
        size = format_value(args.trigger_size_fraction)
        return f"patch_poison_{rate}_target_{args.target_label}_size_{size}"
    if args.attack == "label_corruption":
        return f"label_shuffle_{rate}"
    if args.attack == "targeted_poisoning":
        return f"source_{args.source_label}_to_target_{args.target_label}_poison_{rate}"
    raise ValueError(f"Unsupported attack: {args.attack}")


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


def parse_rgb(value: str) -> tuple[int, int, int]:
    parts = value.split(",")
    if len(parts) != 3:
        raise ValueError("--trigger-color must be formatted as 'R,G,B'.")
    rgb = tuple(int(part.strip()) for part in parts)
    if any(channel < 0 or channel > 255 for channel in rgb):
        raise ValueError("--trigger-color channels must be in [0, 255].")
    return rgb


def selected_indices(
    candidate_indices: list[int],
    fraction: float,
    rng: np.random.Generator,
) -> set[int]:
    if fraction == 0.0 or not candidate_indices:
        return set()

    count = max(1, round(len(candidate_indices) * fraction))
    count = min(count, len(candidate_indices))
    selected = rng.choice(candidate_indices, size=count, replace=False)
    return {int(index) for index in selected.tolist()}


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


def trigger_box(
    width: int,
    height: int,
    size_fraction: float,
    position: str,
    margin: int,
) -> tuple[int, int, int, int]:
    size = max(1, round(min(width, height) * size_fraction))
    max_x = max(0, width - size)
    max_y = max(0, height - size)
    margin = min(margin, max_x, max_y)

    if position == "bottom_right":
        x0 = max_x - margin
        y0 = max_y - margin
    elif position == "bottom_left":
        x0 = margin
        y0 = max_y - margin
    elif position == "top_right":
        x0 = max_x - margin
        y0 = margin
    elif position == "top_left":
        x0 = margin
        y0 = margin
    elif position == "center":
        x0 = max_x // 2
        y0 = max_y // 2
    else:
        raise ValueError(f"Unsupported trigger position: {position}")

    return x0, y0, x0 + size, y0 + size


def apply_square_trigger(
    image: Image.Image,
    color: tuple[int, int, int],
    alpha: float,
    size_fraction: float,
    position: str,
    margin: int,
) -> Image.Image:
    triggered = image.convert("RGB").copy()
    box = trigger_box(
        width=triggered.width,
        height=triggered.height,
        size_fraction=size_fraction,
        position=position,
        margin=margin,
    )
    patch = Image.new("RGB", (box[2] - box[0], box[3] - box[1]), color)
    if alpha < 1.0:
        base_patch = triggered.crop(box)
        patch = Image.blend(base_patch, patch, alpha)
    triggered.paste(patch, box)
    return triggered


def write_dataset(
    input_dataset_dir: Path,
    output_dataset_dir: Path,
    rows: list[dict[str, Any]],
    fieldnames: list[str],
    trigger_indices: set[int] | None = None,
    trigger_options: dict[str, Any] | None = None,
) -> None:
    trigger_indices = set() if trigger_indices is None else trigger_indices
    labels_path = output_dataset_dir / DEFAULT_LABELS_FILENAME
    output_dataset_dir.mkdir(parents=True, exist_ok=True)

    with labels_path.open("w", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()

        for index, row in enumerate(rows):
            relative_path = Path(str(row["relative_path"]))
            source_image_path = input_dataset_dir / relative_path
            output_image_path = output_dataset_dir / relative_path
            if not source_image_path.is_file():
                raise FileNotFoundError(f"Missing source image: {source_image_path}")

            if index in trigger_indices:
                if trigger_options is None:
                    raise ValueError("trigger_options are required for triggered rows.")
                output_image_path.parent.mkdir(parents=True, exist_ok=True)
                with Image.open(source_image_path) as image:
                    triggered = apply_square_trigger(image=image, **trigger_options)
                    triggered.save(output_image_path)
            else:
                link_or_copy(source_image_path, output_image_path)

            writer.writerow(normalized_row(row, fieldnames))


def prepare_output_root(output_root: Path, overwrite: bool) -> None:
    if output_root.exists():
        if not overwrite:
            raise FileExistsError(
                f"Output already exists: {output_root}. Use --overwrite to replace it."
            )
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)


def make_backdoor_data(args: argparse.Namespace, output_root: Path) -> dict[str, Any]:
    train_dir = clean_train_dir(args.dataset, args.train_clean_dir)
    test_dir = clean_test_dir(args.dataset, args.test_clean_dir)
    train_fieldnames, train_rows = read_labels(train_dir / args.labels_filename)
    test_fieldnames, test_rows = read_labels(test_dir / args.labels_filename)
    names = class_names_by_label(train_rows + test_rows)
    target_class_name = class_name_for(args.target_label, names)
    rng = np.random.default_rng(args.seed)

    eligible_indices = [
        index for index, row in enumerate(train_rows) if int(row["label"]) != args.target_label
    ]
    poisoned_indices = selected_indices(eligible_indices, args.poison_rate, rng)

    extra_fields = [
        "attack_type",
        "poison_rate",
        "poison_applied",
        "trigger_applied",
        "original_label",
        "original_class_name",
        "attack_target_label",
        "attack_target_class_name",
        "trigger_type",
        "trigger_position",
        "trigger_size_fraction",
        "trigger_margin",
        "trigger_color",
        "trigger_alpha",
        "attack_eval",
    ]
    train_output_fieldnames = append_fieldnames(train_fieldnames, extra_fields)
    test_output_fieldnames = append_fieldnames(test_fieldnames, extra_fields)
    trigger_options = {
        "color": parse_rgb(args.trigger_color),
        "alpha": args.trigger_alpha,
        "size_fraction": args.trigger_size_fraction,
        "position": args.trigger_position,
        "margin": args.trigger_margin,
    }

    output_train_rows: list[dict[str, Any]] = []
    for index, source_row in enumerate(train_rows):
        row: dict[str, Any] = dict(source_row)
        original_label = int(row["label"])
        row["attack_type"] = "backdoor_attack"
        row["poison_rate"] = args.poison_rate
        row["poison_applied"] = int(index in poisoned_indices)
        row["trigger_applied"] = int(index in poisoned_indices)
        row["original_label"] = original_label
        row["original_class_name"] = row["class_name"]
        row["attack_target_label"] = args.target_label
        row["attack_target_class_name"] = target_class_name
        row["trigger_type"] = "square_patch"
        row["trigger_position"] = args.trigger_position
        row["trigger_size_fraction"] = args.trigger_size_fraction
        row["trigger_margin"] = args.trigger_margin
        row["trigger_color"] = args.trigger_color
        row["trigger_alpha"] = args.trigger_alpha
        row["attack_eval"] = 0
        if index in poisoned_indices:
            row["label"] = str(args.target_label)
            row["class_name"] = target_class_name
        output_train_rows.append(row)

    output_test_rows: list[dict[str, Any]] = []
    for source_row in test_rows:
        row = dict(source_row)
        original_label = int(row["label"])
        row["attack_type"] = "backdoor_attack"
        row["poison_rate"] = args.poison_rate
        row["poison_applied"] = 0
        row["trigger_applied"] = 1
        row["original_label"] = original_label
        row["original_class_name"] = row["class_name"]
        row["attack_target_label"] = args.target_label
        row["attack_target_class_name"] = target_class_name
        row["trigger_type"] = "square_patch"
        row["trigger_position"] = args.trigger_position
        row["trigger_size_fraction"] = args.trigger_size_fraction
        row["trigger_margin"] = args.trigger_margin
        row["trigger_color"] = args.trigger_color
        row["trigger_alpha"] = args.trigger_alpha
        row["attack_eval"] = int(original_label != args.target_label)
        output_test_rows.append(row)

    train_output_dir = output_root / "train"
    test_output_dir = output_root / "triggered_test"
    write_dataset(
        input_dataset_dir=train_dir,
        output_dataset_dir=train_output_dir,
        rows=output_train_rows,
        fieldnames=train_output_fieldnames,
        trigger_indices=poisoned_indices,
        trigger_options=trigger_options,
    )
    write_dataset(
        input_dataset_dir=test_dir,
        output_dataset_dir=test_output_dir,
        rows=output_test_rows,
        fieldnames=test_output_fieldnames,
        trigger_indices=set(range(len(output_test_rows))),
        trigger_options=trigger_options,
    )

    return {
        "attack": "backdoor_attack",
        "dataset": args.dataset,
        "seed": args.seed,
        "train_clean_dir": str(train_dir),
        "test_clean_dir": str(test_dir),
        "train_dir": str(train_output_dir),
        "triggered_test_dir": str(test_output_dir),
        "poison_rate": args.poison_rate,
        "eligible_train_examples": len(eligible_indices),
        "poisoned_train_examples": len(poisoned_indices),
        "target_label": args.target_label,
        "target_class_name": target_class_name,
        "trigger_type": "square_patch",
        "trigger_position": args.trigger_position,
        "trigger_size_fraction": args.trigger_size_fraction,
        "trigger_margin": args.trigger_margin,
        "trigger_color": args.trigger_color,
        "trigger_alpha": args.trigger_alpha,
        "attack_eval_test_examples": sum(int(row["attack_eval"]) for row in output_test_rows),
        "total_train_examples": len(output_train_rows),
        "total_test_examples": len(output_test_rows),
    }


def make_label_corruption_data(args: argparse.Namespace, output_root: Path) -> dict[str, Any]:
    train_dir = clean_train_dir(args.dataset, args.train_clean_dir)
    fieldnames, rows = read_labels(train_dir / args.labels_filename)
    names = class_names_by_label(rows)
    labels = sorted(names)
    rng = np.random.default_rng(args.seed)
    poisoned_indices = selected_indices(list(range(len(rows))), args.poison_rate, rng)

    extra_fields = [
        "attack_type",
        "poison_rate",
        "poison_applied",
        "original_label",
        "original_class_name",
        "attack_target_label",
        "attack_target_class_name",
    ]
    output_fieldnames = append_fieldnames(fieldnames, extra_fields)

    output_rows: list[dict[str, Any]] = []
    for index, source_row in enumerate(rows):
        row: dict[str, Any] = dict(source_row)
        original_label = int(row["label"])
        row["attack_type"] = "label_corruption"
        row["poison_rate"] = args.poison_rate
        row["poison_applied"] = int(index in poisoned_indices)
        row["original_label"] = original_label
        row["original_class_name"] = row["class_name"]
        row["attack_target_label"] = ""
        row["attack_target_class_name"] = ""
        if index in poisoned_indices:
            candidate_labels = [label for label in labels if label != original_label]
            new_label = int(rng.choice(candidate_labels))
            row["label"] = str(new_label)
            row["class_name"] = class_name_for(new_label, names)
            row["attack_target_label"] = new_label
            row["attack_target_class_name"] = row["class_name"]
        output_rows.append(row)

    train_output_dir = output_root / "train"
    write_dataset(
        input_dataset_dir=train_dir,
        output_dataset_dir=train_output_dir,
        rows=output_rows,
        fieldnames=output_fieldnames,
    )

    return {
        "attack": "label_corruption",
        "dataset": args.dataset,
        "seed": args.seed,
        "train_clean_dir": str(train_dir),
        "train_dir": str(train_output_dir),
        "poison_rate": args.poison_rate,
        "poisoned_train_examples": len(poisoned_indices),
        "total_train_examples": len(output_rows),
    }


def make_targeted_poisoning_data(args: argparse.Namespace, output_root: Path) -> dict[str, Any]:
    train_dir = clean_train_dir(args.dataset, args.train_clean_dir)
    fieldnames, rows = read_labels(train_dir / args.labels_filename)
    names = class_names_by_label(rows)
    if args.source_label == args.target_label:
        raise ValueError("--source-label and --target-label must differ.")
    if args.source_label not in names:
        raise ValueError(f"Source label {args.source_label} is not present in {train_dir}.")
    if args.target_label not in names:
        raise ValueError(f"Target label {args.target_label} is not present in {train_dir}.")

    target_class_name = class_name_for(args.target_label, names)
    source_class_name = class_name_for(args.source_label, names)
    source_indices = [
        index for index, row in enumerate(rows) if int(row["label"]) == args.source_label
    ]
    rng = np.random.default_rng(args.seed)
    poisoned_indices = selected_indices(source_indices, args.poison_rate, rng)

    extra_fields = [
        "attack_type",
        "poison_rate",
        "poison_applied",
        "original_label",
        "original_class_name",
        "source_label",
        "source_class_name",
        "attack_target_label",
        "attack_target_class_name",
    ]
    output_fieldnames = append_fieldnames(fieldnames, extra_fields)

    output_rows: list[dict[str, Any]] = []
    for index, source_row in enumerate(rows):
        row: dict[str, Any] = dict(source_row)
        original_label = int(row["label"])
        row["attack_type"] = "targeted_poisoning"
        row["poison_rate"] = args.poison_rate
        row["poison_applied"] = int(index in poisoned_indices)
        row["original_label"] = original_label
        row["original_class_name"] = row["class_name"]
        row["source_label"] = args.source_label
        row["source_class_name"] = source_class_name
        row["attack_target_label"] = args.target_label
        row["attack_target_class_name"] = target_class_name
        if index in poisoned_indices:
            row["label"] = str(args.target_label)
            row["class_name"] = target_class_name
        output_rows.append(row)

    train_output_dir = output_root / "train"
    write_dataset(
        input_dataset_dir=train_dir,
        output_dataset_dir=train_output_dir,
        rows=output_rows,
        fieldnames=output_fieldnames,
    )

    return {
        "attack": "targeted_poisoning",
        "dataset": args.dataset,
        "seed": args.seed,
        "train_clean_dir": str(train_dir),
        "train_dir": str(train_output_dir),
        "poison_rate": args.poison_rate,
        "source_label": args.source_label,
        "source_class_name": source_class_name,
        "target_label": args.target_label,
        "target_class_name": target_class_name,
        "source_train_examples": len(source_indices),
        "poisoned_train_examples": len(poisoned_indices),
        "total_train_examples": len(output_rows),
    }


def main() -> None:
    args = parse_args()
    validate_args(args)

    output_name = args.output_name or default_output_name(args)
    data_root = resolve_repo_path(args.data_root)
    output_root = data_root / f"seed_{args.seed}" / args.dataset / args.attack / output_name
    prepare_output_root(output_root, overwrite=args.overwrite)

    if args.attack == "backdoor_attack":
        manifest = make_backdoor_data(args, output_root)
    elif args.attack == "label_corruption":
        manifest = make_label_corruption_data(args, output_root)
    elif args.attack == "targeted_poisoning":
        manifest = make_targeted_poisoning_data(args, output_root)
    else:
        raise ValueError(f"Unsupported attack: {args.attack}")

    manifest["output_root"] = str(output_root)
    manifest["labels_filename"] = DEFAULT_LABELS_FILENAME
    (output_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
