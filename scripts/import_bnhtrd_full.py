"""Index a local BN-HTRd release without copying or modifying the source dataset."""
from __future__ import annotations

import argparse
import hashlib
import json
import posixpath
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET
from zipfile import ZipFile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.database import AppDatabase
from verification.bengali_text import detect_script, normalize_bengali_text

DEFAULT_SOURCE = Path(r"C:\Users\HP\Downloads\BN-HTR_Dataset")
LINK_PATH = PROJECT_ROOT / "datasets" / "raw" / "bnhtrd_full_source"
OUTPUT_DIR = PROJECT_ROOT / "datasets" / "processed" / "bnhtrd_full"

SHEET_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


def resolve_dataset_root(source: Path) -> Path:
    source = source.resolve(strict=True)
    direct = source / "Recognition_Ground_Truth_Texts"
    if direct.is_dir() and (source / "Segmentation_Images" / "Lines").is_dir():
        return source
    nested = source / "BN-HTR_Dataset"
    if (nested / "Recognition_Ground_Truth_Texts").is_dir() and (
        nested / "Segmentation_Images" / "Lines"
    ).is_dir():
        return nested.resolve()
    raise ValueError(f"Not a BN-HTRd dataset root: {source}")


def ensure_junction(source: Path, link: Path = LINK_PATH) -> Path:
    source = source.resolve(strict=True)
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.exists():
        if link.resolve() != source:
            raise RuntimeError(f"Existing dataset link points elsewhere: {link} -> {link.resolve()}")
        return link
    completed = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(link), str(source)],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    if completed.returncode != 0 or not link.exists():
        raise RuntimeError(f"Could not create dataset junction: {completed.stdout.strip()}")
    return link


def read_xlsx_words(path: Path) -> list[tuple[str, str]]:
    """Read the Id/Word rows from the first worksheet using only the standard library."""
    ns = {"m": SHEET_NS, "r": REL_NS}
    with ZipFile(path) as archive:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in archive.namelist():
            root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            for item in root.findall("m:si", ns):
                shared.append("".join(node.text or "" for node in item.iter(f"{{{SHEET_NS}}}t")))

        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        relationships = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        targets = {node.attrib["Id"]: node.attrib["Target"] for node in relationships}
        sheet = workbook.find("m:sheets/m:sheet", ns)
        if sheet is None:
            return []
        target = targets[sheet.attrib[f"{{{REL_NS}}}id"]]
        sheet_path = (
            target.lstrip("/")
            if target.startswith("/")
            else posixpath.normpath(posixpath.join("xl", target))
        )
        sheet_root = ET.fromstring(archive.read(sheet_path))

        rows: list[tuple[str, str]] = []
        for row in sheet_root.findall(".//m:sheetData/m:row", ns):
            values: dict[str, str] = {}
            for cell in row.findall("m:c", ns):
                reference = cell.attrib.get("r", "")
                column_match = re.match(r"[A-Za-z]+", reference)
                if column_match is None:
                    continue
                cell_type = cell.attrib.get("t")
                value_node = cell.find("m:v", ns)
                value = "" if value_node is None else value_node.text or ""
                if cell_type == "s" and value:
                    value = shared[int(value)]
                elif cell_type == "inlineStr":
                    value = "".join(
                        node.text or "" for node in cell.iter(f"{{{SHEET_NS}}}t")
                    )
                values[column_match.group(0).upper()] = value
            word_id = values.get("A", "").strip()
            word = values.get("B", "")
            if not word_id and not word:
                continue
            if word_id.lower() != "id":
                rows.append((word_id, word))
        return rows


def writer_split(writer_id: str) -> str:
    bucket = int(hashlib.sha256(writer_id.encode("utf-8")).hexdigest(), 16) % 100
    return "test" if bucket < 15 else "validation" if bucket < 25 else "train"


def project_relative_or_absolute(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path.resolve())


def build_manifest(
    dataset_link: Path = LINK_PATH,
    output_dir: Path = OUTPUT_DIR,
    *,
    register_dataset: bool = True,
) -> dict[str, Any]:
    gt_dir = dataset_link / "Recognition_Ground_Truth_Texts"
    lines_dir = dataset_link / "Segmentation_Images" / "Lines"
    if not gt_dir.is_dir() or not lines_dir.is_dir():
        raise ValueError("BN-HTRd ground-truth or line-image directory is missing")

    records: list[dict[str, Any]] = []
    missing_images: list[str] = []
    source_anomalies: list[dict[str, str]] = []
    quarantined_workbooks: list[str] = []
    empty_labels = 0
    writers_by_split: dict[str, set[str]] = defaultdict(set)

    for workbook in sorted(gt_dir.glob("*/*.xlsx"), key=lambda p: p.as_posix()):
        writer_id = workbook.parent.name
        raw_rows = read_xlsx_words(workbook)
        leading_ids = [
            match.group(0)
            for word_id, _word in raw_rows
            if (match := re.search(r"\d+", word_id.replace("!", "1")))
        ]
        if leading_ids:
            dominant_id, dominant_count = Counter(leading_ids).most_common(1)[0]
            if dominant_id != writer_id and dominant_count / len(leading_ids) > 0.5:
                quarantined_workbooks.append(str(workbook))
                continue

        words_by_line: dict[str, list[str]] = defaultdict(list)
        for word_id, word in raw_rows:
            if not word_id.strip():
                source_anomalies.append(
                    {"type": "missing_word_id", "workbook": str(workbook), "value": word}
                )
                continue
            if not word.strip():
                source_anomalies.append(
                    {"type": "empty_label", "workbook": str(workbook), "value": word_id}
                )
                continue
            repaired_id = word_id.strip().replace("`", "").replace("!", "1")
            repaired_id = re.sub(r"\s+", "", repaired_id).rstrip("_")
            match = re.fullmatch(r"(\d+)_(\d+)_(\d+)_(\d+)", repaired_id)
            if match is None:
                source_anomalies.append(
                    {"type": "malformed_word_id", "workbook": str(workbook), "value": word_id}
                )
                continue
            numeric_parts = match.groups()
            if numeric_parts[0] != writer_id:
                source_anomalies.append(
                    {"type": "writer_id_mismatch", "workbook": str(workbook), "value": word_id}
                )
                continue
            if repaired_id != word_id.strip():
                source_anomalies.append(
                    {
                        "type": "repaired_word_id",
                        "workbook": str(workbook),
                        "value": f"{word_id} -> {repaired_id}",
                    }
                )
            line_id = "_".join((writer_id, numeric_parts[1], numeric_parts[2]))
            words_by_line[line_id].append(word.strip())

        split = writer_split(writer_id)
        for line_id, words in sorted(words_by_line.items()):
            parts = line_id.split("_")
            page_id = "_".join(parts[:2])
            image_path = lines_dir / writer_id / page_id / f"{line_id}.jpg"
            text = normalize_bengali_text(" ".join(word for word in words if word), mode="verbatim")
            if not text:
                empty_labels += 1
                continue
            if not image_path.is_file():
                missing_images.append(str(image_path))
                continue
            writers_by_split[split].add(writer_id)
            records.append(
                {
                    "image_path": project_relative_or_absolute(image_path),
                    "original_text": " ".join(word for word in words if word),
                    "text_nfc": text,
                    "split": split,
                    "script": detect_script(text),
                    "writer_key": f"bnhtrd_{writer_id}",
                    "page_key": f"bnhtrd_{page_id}",
                    "source_id": line_id,
                    "license": "CC BY 4.0",
                }
            )

    paths = [record["image_path"] for record in records]
    duplicate_paths = len(paths) - len(set(paths))
    overlap = {
        "train_validation": sorted(writers_by_split["train"] & writers_by_split["validation"]),
        "train_test": sorted(writers_by_split["train"] & writers_by_split["test"]),
        "validation_test": sorted(writers_by_split["validation"] & writers_by_split["test"]),
    }
    if empty_labels or duplicate_paths or any(overlap.values()):
        raise RuntimeError(
            "BN-HTRd validation failed: "
            f"empty_labels={empty_labels}, "
            f"duplicate_paths={duplicate_paths}, writer_overlap={overlap}"
        )
    if not records:
        raise RuntimeError("BN-HTRd import produced no labeled line records")

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "samples.jsonl"
    manifest_tmp = manifest_path.with_suffix(".jsonl.tmp")
    with manifest_tmp.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    manifest_tmp.replace(manifest_path)

    anomaly_path = output_dir / "source_anomalies.jsonl"
    anomaly_tmp = anomaly_path.with_suffix(".jsonl.tmp")
    all_anomalies = [
        *source_anomalies,
        *({"type": "missing_image", "value": path} for path in missing_images),
        *(
            {"type": "quarantined_workbook", "value": workbook}
            for workbook in quarantined_workbooks
        ),
    ]
    with anomaly_tmp.open("w", encoding="utf-8") as handle:
        for anomaly in all_anomalies:
            handle.write(json.dumps(anomaly, ensure_ascii=False) + "\n")
    anomaly_tmp.replace(anomaly_path)
    anomaly_categories = Counter(anomaly["type"] for anomaly in all_anomalies)

    split_counts = {
        split: sum(record["split"] == split for record in records)
        for split in ("train", "validation", "test")
    }
    summary = {
        "source_root": str(dataset_link.resolve()),
        "junction": project_relative_or_absolute(dataset_link),
        "manifest": project_relative_or_absolute(manifest_path),
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "source_identity": str(dataset_link.resolve()),
        "source_anomalies": project_relative_or_absolute(anomaly_path),
        "source_anomalies_sha256": hashlib.sha256(anomaly_path.read_bytes()).hexdigest(),
        "samples": len(records),
        "writers": sum(len(value) for value in writers_by_split.values()),
        "split_counts": split_counts,
        "writer_counts": {key: len(value) for key, value in writers_by_split.items()},
        "missing_images": 0,
        "excluded_missing_images": len(missing_images),
        "excluded_missing_image_paths": missing_images,
        "source_anomaly_count": len(all_anomalies),
        "source_anomaly_categories": dict(sorted(anomaly_categories.items())),
        "malformed_word_ids": sum(
            anomaly["type"] == "malformed_word_id" for anomaly in source_anomalies
        ),
        "repaired_word_ids": sum(
            anomaly["type"] == "repaired_word_id" for anomaly in source_anomalies
        ),
        "quarantined_workbooks": quarantined_workbooks,
        "empty_labels": 0,
        "duplicate_paths": 0,
        "writer_overlap": overlap,
    }
    validation_path = output_dir / "validation.json"
    validation_tmp = validation_path.with_suffix(".json.tmp")
    validation_tmp.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    validation_tmp.replace(validation_path)

    if register_dataset:
        AppDatabase().upsert_dataset(
            name="BN-HTRd (Mendeley 743k6dm543/4)",
            source_url="https://data.mendeley.com/datasets/743k6dm543/4",
            license="CC BY 4.0",
            commercial_allowed=True,
            training_eligible=True,
            benchmark_only=False,
            sample_count=len(records),
            status="full_local_imported",
            local_path=project_relative_or_absolute(manifest_path),
            notes=(
                f"Full local release indexed without copying: {len(records)} labeled lines, "
                f"{summary['writers']} writer-disjoint writers, validation passed; "
                f"{len(quarantined_workbooks)} mislabeled workbook quarantined and "
                f"{len(missing_images)} annotations without source images excluded."
            ),
        )
    return summary


def import_bnhtrd(source: Path = DEFAULT_SOURCE) -> dict[str, Any]:
    dataset_root = resolve_dataset_root(source)
    link = ensure_junction(dataset_root)
    return build_manifest(link)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    args = parser.parse_args()
    print(json.dumps(import_bnhtrd(args.source), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
