
import argparse
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.prepare_dataset import (
    assign_splits,
    audit_images,
    discover_images,
    load_metadata,
    main,
    materialize_dataset,
    select_representatives,
)

class TestMetadataLoading(unittest.TestCase):

    def test_load_valid_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "metadata.csv"
            path.write_text(
                "id_code,diagnosis\nimage_a,0\nimage_b,3\n",
                encoding="utf-8",
            )
            self.assertEqual(
                load_metadata(path),
                {"image_a": 0, "image_b": 3},
            )

    def test_duplicate_metadata_ids_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "metadata.csv"
            path.write_text(
                "id_code,diagnosis\nimage_a,0\nimage_a,1\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Duplicate metadata ID"):
                load_metadata(path)

    def test_invalid_diagnosis_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "metadata.csv"
            path.write_text(
                "id_code,diagnosis\nimage_a,5\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Unexpected diagnosis"):
                load_metadata(path)


class TestImageAudit(unittest.TestCase):

    def test_folder_label_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            image_path = Path(temp) / "image_a.png"
            image_path.write_bytes(b"test image content")

            records = [{
                "path": image_path,
                "ImageID": "image_a",
                "File": "image_a.png",
                "RelativePath": "ImageDirectories/train/DR/image_a.png",
                "OriginalSplit": "train",
                "OriginalFolder": "DR",
            }]

            with self.assertRaisesRegex(
                ValueError, "Folder/metadata label mismatch"
            ):
                audit_images(records, {"image_a": 0})

    def test_missing_metadata_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            image_path = Path(temp) / "image_a.png"
            image_path.write_bytes(b"test image content")

            records = [{
                "path": image_path,
                "ImageID": "image_a",
                "File": "image_a.png",
                "RelativePath": "ImageDirectories/train/DR/image_a.png",
                "OriginalSplit": "train",
                "OriginalFolder": "DR",
            }]

            with self.assertRaisesRegex(
                ValueError, "Source/metadata mismatch"
            ):
                audit_images(records, {})

    def test_duplicate_image_ids_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            first = Path(temp) / "first.png"
            second = Path(temp) / "second.png"
            first.write_bytes(b"first content")
            second.write_bytes(b"second content")

            records = [
                {
                    "path": first,
                    "ImageID": "image_a",
                    "File": "first.png",
                    "RelativePath": "ImageDirectories/train/DR/image_a.png",
                    "OriginalSplit": "train",
                    "OriginalFolder": "DR",
                },
                {
                    "path": second,
                    "ImageID": "image_a",
                    "File": "second.png",
                    "RelativePath": "ImageDirectories/test/DR/image_a.png",
                    "OriginalSplit": "test",
                    "OriginalFolder": "DR",
                },
            ]

            with self.assertRaisesRegex(ValueError, "Duplicate image ID"):
                audit_images(records, {"image_a": 2})

    def test_missing_split_directory_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)

            for split in ("train", "val"):
                for class_name in ("DR", "No_DR"):
                    (root / split / class_name).mkdir(parents=True)

            with self.assertRaisesRegex(
                ValueError, "Missing required split directories"
            ):
                discover_images(root)

    def test_missing_class_directory_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)

            for split in ("train", "val", "test"):
                for class_name in ("DR", "No_DR"):
                    if split == "test" and class_name == "No_DR":
                        continue

                    (root / split / class_name).mkdir(parents=True)

            with self.assertRaisesRegex(
                ValueError, "Missing class directories"
            ):
                discover_images(root)

    def test_empty_class_directory_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)

            for split in ("train", "val", "test"):
                for class_name in ("DR", "No_DR"):
                    (root / split / class_name).mkdir(parents=True)

            with self.assertRaisesRegex(
                ValueError, "No supported images found in class directory"
            ):
                discover_images(root)


class TestDuplicateSelection(unittest.TestCase):

    def test_single_representative_is_selected(self):
        records = [
            {
                "SHA256": "HASH_A",
                "BinaryLabel": "DR",
                "RelativePath": "ImageDirectories/train/DR/b.png",
            },
            {
                "SHA256": "HASH_A",
                "BinaryLabel": "DR",
                "RelativePath": "ImageDirectories/train/DR/a.png",
            },
        ]

        selected = select_representatives(records)

        self.assertEqual(len(selected), 1)
        self.assertEqual(
            selected[0]["RelativePath"],
            "ImageDirectories/train/DR/a.png",
        )

    def test_conflicting_duplicate_group_is_excluded(self):
        records = [
            {
                "SHA256": "HASH_B",
                "BinaryLabel": "DR",
                "RelativePath": "ImageDirectories/train/DR/a.png",
            },
            {
                "SHA256": "HASH_B",
                "BinaryLabel": "No_DR",
                "RelativePath": "ImageDirectories/test/No_DR/b.png",
            },
        ]

        selected = select_representatives(records)

        self.assertEqual(len(selected), 0)
        self.assertTrue(all(r["BinaryLabelConflict"] for r in records))
        self.assertTrue(all(not r["SelectedRepresentative"] for r in records))


class TestSplitAssignment(unittest.TestCase):

    def make_records(self):
        return [
            {
                "RelativePath": f"image_{i:03}.png",
                "BinaryLabel": "DR" if i % 2 else "No_DR",
            }
            for i in range(100)
        ]

    def test_split_is_deterministic(self):
        first = self.make_records()
        second = self.make_records()

        assign_splits(first, seed=42)
        assign_splits(second, seed=42)

        self.assertEqual(
            {r["RelativePath"]: r["NewSplit"] for r in first},
            {r["RelativePath"]: r["NewSplit"] for r in second},
        )

    def test_split_has_expected_proportions(self):
        records = self.make_records()
        assign_splits(records, seed=42)

        counts = {
            split: sum(r["NewSplit"] == split for r in records)
            for split in ("train", "val", "test")
        }

        self.assertEqual(counts, {
            "train": 70,
            "val": 15,
            "test": 15,
        })


class TestMaterializationSafety(unittest.TestCase):

    def test_existing_output_directory_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as temp:
            output_dir = Path(temp) / "existing"
            output_dir.mkdir()

            marker = output_dir / "keep.txt"
            marker.write_text("preserve this file", encoding="utf-8")

            with self.assertRaises(FileExistsError):
                materialize_dataset([], [], output_dir)

            self.assertTrue(marker.exists())
            self.assertEqual(
                marker.read_text(encoding="utf-8"),
                "preserve this file",
            )

    def test_manifest_includes_excluded_duplicate_records(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "image_a.png"
            source.write_bytes(b"test image content")

            selected_record = {
                "path": source,
                "ImageID": "image_a",
                "File": "image_a.png",
                "RelativePath": "ImageDirectories/train/DR/image_a.png",
                "OriginalSplit": "train",
                "OriginalFolder": "DR",
                "Diagnosis": 2,
                "BinaryLabel": "DR",
                "SHA256": "HASH_A",
                "DuplicateGroupSize": 2,
                "BinaryLabelConflict": False,
                "SelectedRepresentative": True,
                "EligibleForBinaryDataset": True,
                "Decision": "Selected representative",
                "NewSplit": "train",
            }

            excluded_record = {
                **selected_record,
                "ImageID": "image_b",
                "File": "image_b.png",
                "RelativePath": "ImageDirectories/test/DR/image_b.png",
                "SelectedRepresentative": False,
                "Decision": "Excluded: duplicate image content",
                "NewSplit": "",
            }

            output_dir = root / "output"

            materialize_dataset(
                [selected_record, excluded_record],
                [selected_record],
                output_dir,
            )

            with (output_dir / "split_manifest.csv").open(
                encoding="utf-8",
                newline="",
            ) as file:
                rows = list(csv.DictReader(file))

            self.assertEqual(len(rows), 2)
            self.assertEqual(
                sum(r["SelectedRepresentative"] == "True" for r in rows),
                1,
            )
            self.assertTrue(
                any(
                    r["Decision"] == "Excluded: duplicate image content"
                    for r in rows
                )
            )
            self.assertTrue(
                (output_dir / "train" / "DR" / "image_a.png").is_file()
            )

    def test_failed_copy_does_not_leave_output_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)

            source = root / "source.png"
            source.write_bytes(b"test image content")

            record = {
                "path": source,
                "NewSplit": "train",
                "BinaryLabel": "DR",
                "File": "source.png",
                "RelativePath": "source.png",
            }

            output_dir = root / "prepared"

            with patch(
                "src.prepare_dataset.shutil.copy2",
                side_effect=OSError("simulated copy failure"),
            ):
                with self.assertRaisesRegex(
                    OSError, "simulated copy failure"
                ):
                    materialize_dataset(
                        [record],
                        [record],
                        output_dir,
                    )

            self.assertFalse(output_dir.exists())
            self.assertEqual(
                list(root.glob(".prepared.tmp-*")),
                [],
            )

    def test_invalid_filename_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            output_dir = Path(temp) / "output"

            records = [
                {
                    "NewSplit": "train",
                    "BinaryLabel": "DR",
                    "File": "../escape.png",
                }
            ]

            with self.assertRaises(ValueError):
                materialize_dataset(records, records, output_dir)

            self.assertFalse(output_dir.exists())

    def test_case_insensitive_filename_collision_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            output_dir = Path(temp) / "output"

            records = [
                {
                    "NewSplit": "train",
                    "BinaryLabel": "DR",
                    "File": "image.png",
                },
                {
                    "NewSplit": "train",
                    "BinaryLabel": "DR",
                    "File": "IMAGE.PNG",
                },
            ]

            with self.assertRaises(ValueError):
                materialize_dataset(records, records, output_dir)

            self.assertFalse(output_dir.exists())

    def test_output_inside_source_directory_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source_dir = root / "ImageDirectories"
            source_dir.mkdir()

            args = argparse.Namespace(
                source_dir=source_dir,
                metadata_csv=root / "train.csv",
                output_dir=source_dir / "generated",
                seed=42,
                materialize=True,
            )

            with patch(
                "src.prepare_dataset.parse_args",
                return_value=args,
            ):
                result = main()

            self.assertEqual(result, 1)
            self.assertFalse((source_dir / "generated").exists())


if __name__ == "__main__":
    unittest.main()
