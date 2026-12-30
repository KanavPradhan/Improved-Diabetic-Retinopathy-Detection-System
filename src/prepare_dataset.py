
from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_DIR = PROJECT_ROOT / "ImageDirectories"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "aptos_binary"

CLASS_NAMES = ("No_DR", "DR")
VALID_EXTENSIONS = {".png", ".jpg", ".jpeg"}
MANIFEST_FIELDS = [
    "ImageID",
    "File",
    "RelativePath",
    "OriginalSplit",
    "OriginalFolder",
    "Diagnosis",
    "BinaryLabel",
    "SHA256",
    "DuplicateGroupSize",
    "BinaryLabelConflict",
    "SelectedRepresentative",
    "EligibleForBinaryDataset",
    "Decision",
    "NewSplit",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit and prepare the binary APTOS retinal image dataset."
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=DEFAULT_SOURCE_DIR,
        help="Original ImageDirectories folder.",
    )
    parser.add_argument(
        "--metadata-csv",
        type=Path,
        required=True,
        help="APTOS metadata CSV containing id_code and diagnosis.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Destination for the prepared dataset.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for the stratified split.",
    )
    parser.add_argument(
        "--materialize",
        action="store_true",
        help="Copy selected images and write the manifest. Default is dry-run.",
    )
    return parser.parse_args()


def load_metadata(metadata_path: Path) -> dict[str, int]:
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Metadata CSV not found: {metadata_path}")

    metadata: dict[str, int] = {}

    with metadata_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        required_columns = {"id_code", "diagnosis"}
        if not reader.fieldnames or not required_columns.issubset(reader.fieldnames):
            raise ValueError(
                "Metadata CSV must contain columns: id_code, diagnosis"
            )

        for row in reader:
            image_id = row["id_code"].strip()
            diagnosis_text = row["diagnosis"].strip()

            if not image_id:
                raise ValueError("Metadata contains an empty id_code.")

            try:
                diagnosis = int(diagnosis_text)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid diagnosis for {image_id}: {diagnosis_text!r}"
                ) from exc

            if diagnosis not in range(5):
                raise ValueError(
                    f"Unexpected diagnosis grade for {image_id}: {diagnosis}"
                )

            if image_id in metadata:
                raise ValueError(f"Duplicate metadata ID: {image_id}")

            metadata[image_id] = diagnosis

    return metadata


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest().upper()




def discover_images(source_dir: Path) -> list[dict[str, Any]]:
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Source directory not found: {source_dir}")

    required_splits = {"train", "val", "test"}
    present_splits = {
        path.name for path in source_dir.iterdir() if path.is_dir()
    }

    missing_splits = required_splits - present_splits

    if missing_splits:
        raise ValueError(
            f"Missing required split directories: {sorted(missing_splits)}"
        )

    for split_name in sorted(required_splits):
        split_dir = source_dir / split_name

        present_classes = {
            path.name for path in split_dir.iterdir() if path.is_dir()
        }

        missing_classes = set(CLASS_NAMES) - present_classes

        if missing_classes:
            raise ValueError(
                f"Missing class directories in {split_dir}: "
                f"{sorted(missing_classes)}"
            )

    records: list[dict[str, Any]] = []

    for split_dir in sorted(source_dir.iterdir()):
        if not split_dir.is_dir():
            continue

        if split_dir.name not in required_splits:
            continue

        for class_dir in sorted(split_dir.iterdir()):
            if not class_dir.is_dir():
                continue

            if class_dir.name not in CLASS_NAMES:
                raise ValueError(
                    f"Unexpected class directory: {class_dir}"
                )

            class_image_count = 0

            for image_path in sorted(class_dir.iterdir()):
                if not image_path.is_file():
                    continue

                if image_path.suffix.lower() not in VALID_EXTENSIONS:
                    raise ValueError(
                        f"Unsupported file in source dataset: {image_path}"
                    )

                records.append(
                    {
                        "path": image_path,
                        "ImageID": image_path.stem,
                        "File": image_path.name,
                        "RelativePath": image_path.relative_to(
                            source_dir.parent
                        ).as_posix(),
                        "OriginalSplit": split_dir.name,
                        "OriginalFolder": class_dir.name,
                    }
                )

                class_image_count += 1

            if class_image_count == 0:
                raise ValueError(
                    f"No supported images found in class directory: "
                    f"{class_dir}"
                )

    if not records:
        raise ValueError(f"No supported images found in {source_dir}")

    return records


def audit_images(
    records: list[dict[str, Any]],
    metadata: dict[str, int],
) -> list[dict[str, Any]]:
    source_ids = {record["ImageID"] for record in records}
    metadata_ids = set(metadata)

    missing_metadata = source_ids - metadata_ids
    missing_images = metadata_ids - source_ids

    if missing_metadata or missing_images:
        raise ValueError(
            "Source/metadata mismatch. "
            f"Images without metadata: {len(missing_metadata)}; "
            f"metadata IDs without images: {len(missing_images)}. "
            f"Examples: {sorted(missing_metadata)[:5]}"
        )

    seen_ids: set[str] = set()

    for record in records:
        image_id = record["ImageID"]

        if image_id in seen_ids:
            raise ValueError(f"Duplicate image ID across source folders: {image_id}")

        seen_ids.add(image_id)

        diagnosis = metadata[image_id]
        binary_label = "No_DR" if diagnosis == 0 else "DR"

        if record["OriginalFolder"] != binary_label:
            raise ValueError(
                f"Folder/metadata label mismatch for {image_id}: "
                f"folder={record['OriginalFolder']}, metadata={binary_label}"
            )

        record["Diagnosis"] = diagnosis
        record["BinaryLabel"] = binary_label
        record["SHA256"] = sha256_file(record["path"])

    return records


def select_representatives(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for record in records:
        groups[record["SHA256"]].append(record)

    for group in groups.values():
        labels = {record["BinaryLabel"] for record in group}
        conflict = len(labels) > 1

        # Stable representative selection, independent of filesystem order.
        representative = min(group, key=lambda item: item["RelativePath"])

        for record in group:
            record["DuplicateGroupSize"] = len(group)
            record["BinaryLabelConflict"] = conflict
            record["SelectedRepresentative"] = (
                record is representative and not conflict
            )
            record["EligibleForBinaryDataset"] = not conflict

            if conflict:
                record["Decision"] = "Excluded: conflicting binary labels"
            elif record is representative:
                record["Decision"] = "Selected representative"
            else:
                record["Decision"] = "Excluded: duplicate image content"

            record["NewSplit"] = ""

    return [
        record
        for record in records
        if record["SelectedRepresentative"]
    ]


def assign_splits(
    selected: list[dict[str, Any]],
    seed: int,
) -> None:
    # Sort first so the same input always produces the same split.
    selected.sort(key=lambda item: item["RelativePath"])

    train_records, temporary_records = train_test_split(
        selected,
        test_size=0.30,
        random_state=seed,
        stratify=[record["BinaryLabel"] for record in selected],
    )

    validation_records, test_records = train_test_split(
        temporary_records,
        test_size=0.50,
        random_state=seed,
        stratify=[record["BinaryLabel"] for record in temporary_records],
    )

    for split_name, split_records in (
        ("train", train_records),
        ("val", validation_records),
        ("test", test_records),
    ):
        for record in split_records:
            record["NewSplit"] = split_name


def print_summary(
    records: list[dict[str, Any]],
    selected: list[dict[str, Any]],
) -> None:
    print("\nSOURCE AUDIT")
    print(f"Source images:                 {len(records)}")
    print(f"Unique image contents:         {len({r['SHA256'] for r in records})}")

    conflicts = {
        record["SHA256"]
        for record in records
        if record["BinaryLabelConflict"]
    }
    print(f"Conflicting duplicate groups:  {len(conflicts)}")
    print(f"Selected representatives:      {len(selected)}")

    print("\nPROPOSED DATASET SPLIT")
    for split_name in ("train", "val", "test"):
        split_records = [
            record for record in selected if record["NewSplit"] == split_name
        ]
        no_dr = sum(record["BinaryLabel"] == "No_DR" for record in split_records)
        dr = sum(record["BinaryLabel"] == "DR" for record in split_records)

        print(
            f"{split_name:5} | Total: {len(split_records):4} "
            f"| No_DR: {no_dr:4} | DR: {dr:4}"
        )


def write_manifest(
    records: list[dict[str, Any]],
    output_path: Path,
) -> None:
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()

        for record in sorted(records, key=lambda item: item["RelativePath"]):
            writer.writerow(
                {field: record.get(field, "") for field in MANIFEST_FIELDS}
            )


def materialize_dataset(
    records: list[dict[str, Any]],
    selected: list[dict[str, Any]],
    output_dir: Path,
) -> None:
    if output_dir.exists():
        raise FileExistsError(
            f"Output directory already exists: {output_dir}\n"
            "Choose a new output directory. Existing data will not be overwritten."
        )

    # Validate destination paths before copying any files.
    destination_paths: set[str] = set()

    for record in selected:
        split_name = record["NewSplit"]
        class_name = record["BinaryLabel"]
        filename = record["File"]

        if split_name not in {"train", "val", "test"}:
            raise ValueError(f"Invalid dataset split: {split_name}")

        if class_name not in CLASS_NAMES:
            raise ValueError(f"Invalid class label: {class_name}")

        if not filename or Path(filename).name != filename:
            raise ValueError(f"Invalid image filename: {filename!r}")

        relative_destination = (
            Path(split_name) / class_name / filename
        ).as_posix()

        normalized_destination = relative_destination.casefold()

        if normalized_destination in destination_paths:
            raise ValueError(
                f"Duplicate destination path detected: "
                f"{relative_destination}"
            )

        destination_paths.add(normalized_destination)

    output_dir.parent.mkdir(parents=True, exist_ok=True)

    # Build the complete dataset in a temporary directory first.
    with tempfile.TemporaryDirectory(
        prefix=f".{output_dir.name}.tmp-",
        dir=output_dir.parent,
    ) as temp_dir:
        staging_dir = Path(temp_dir)

        for record in selected:
            destination = (
                staging_dir
                / record["NewSplit"]
                / record["BinaryLabel"]
                / record["File"]
            )
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(record["path"], destination)

        # Save every source image, including excluded duplicates and conflicts.
        write_manifest(records, staging_dir / "split_manifest.csv")

        # Do not proceed if the destination appeared during preparation.
        if output_dir.exists():
            raise FileExistsError(
                f"Output directory appeared during preparation: {output_dir}\n"
                "Existing data will not be overwritten."
            )

        # Publish only after all copies and the manifest succeed.
        staging_dir.rename(output_dir)


def main() -> int:
    args = parse_args()

    try:
        source_dir = args.source_dir.resolve()
        metadata_path = args.metadata_csv.resolve()
        output_dir = args.output_dir.resolve()

        if output_dir == source_dir or source_dir in output_dir.parents:
            raise ValueError(
                "Output directory must not be inside the source directory. "
                "Choose a separate destination to avoid contaminating "
                "future source audits."
            )

        print(f"Source directory: {source_dir}")
        print(f"Metadata CSV:     {metadata_path}")
        print(f"Output directory: {output_dir}")
        print(f"Seed:             {args.seed}")
        print(f"Mode:             {'MATERIALIZE' if args.materialize else 'DRY RUN'}")

        metadata = load_metadata(metadata_path)
        records = discover_images(source_dir)
        records = audit_images(records, metadata)

        selected = select_representatives(records)
        assign_splits(selected, args.seed)

        print_summary(records, selected)

        if args.materialize:
            materialize_dataset(records, selected, output_dir)
            print(f"\nDataset and manifest written to: {output_dir}")
        else:
            print("\nDry-run only. No files were created or modified.")
            print("Review the audit and split counts before materializing.")

        return 0

    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
