"""Tests for the local full BN-HTRd manifest importer."""
from __future__ import annotations

import json
import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

import scripts.acquire_datasets as acquisition
from scripts.import_bnhtrd_full import build_manifest, read_xlsx_words, writer_split


def _write_minimal_xlsx(
    path: Path, rows: list[tuple[str, str]], worksheet_xml: str | None = None
) -> None:
    strings = ["Id", "Word"] + [value for row in rows for value in row]
    shared = "".join(f"<si><t>{value}</t></si>" for value in strings)
    sheet_rows = [
        '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c></row>'
    ]
    offset = 2
    for index, _row in enumerate(rows, start=2):
        sheet_rows.append(
            f'<row r="{index}"><c r="A{index}" t="s"><v>{offset}</v></c>'
            f'<c r="B{index}" t="s"><v>{offset + 1}</v></c></row>'
        )
        offset += 2
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, "w", ZIP_DEFLATED) as archive:
        archive.writestr(
            "xl/sharedStrings.xml",
            f'<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">{shared}</sst>',
        )
        archive.writestr(
            "xl/workbook.xml",
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            '<sheets><sheet name="Sheet1" sheetId="1" r:id="rId1"/></sheets></workbook>',
        )
        archive.writestr(
            "xl/_rels/workbook.xml.rels",
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>',
        )
        archive.writestr(
            "xl/worksheets/sheet1.xml",
            worksheet_xml
            or '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            f'<sheetData>{"".join(sheet_rows)}</sheetData></worksheet>',
        )


def _fixture_dataset(tmp_path: Path, include_image: bool = True) -> Path:
    source = tmp_path / "BN-HTR_Dataset"
    workbook = source / "Recognition_Ground_Truth_Texts" / "1" / "1.xlsx"
    _write_minimal_xlsx(workbook, [("1_1_1_1", "বাংলা"), ("1_1_1_2", "লেখা")])
    image = source / "Segmentation_Images" / "Lines" / "1" / "1_1" / "1_1_1.jpg"
    image.parent.mkdir(parents=True, exist_ok=True)
    if include_image:
        image.write_bytes(b"test-image")
    return source


def test_xlsx_mapping_and_validated_writer_disjoint_manifest(tmp_path: Path):
    source = _fixture_dataset(tmp_path)
    rows = read_xlsx_words(source / "Recognition_Ground_Truth_Texts" / "1" / "1.xlsx")
    assert rows == [("1_1_1_1", "বাংলা"), ("1_1_1_2", "লেখা")]

    summary = build_manifest(source, tmp_path / "processed", register_dataset=False)
    records = [
        json.loads(line)
        for line in (tmp_path / "processed" / "samples.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert summary["samples"] == 1
    assert summary["missing_images"] == 0
    assert not any(summary["writer_overlap"].values())
    assert records[0]["text_nfc"] == "বাংলা লেখা"
    assert records[0]["split"] == writer_split("1")


def test_import_rejects_missing_line_images(tmp_path: Path):
    source = _fixture_dataset(tmp_path, include_image=False)
    with pytest.raises(RuntimeError, match="produced no labeled line records"):
        build_manifest(source, tmp_path / "processed", register_dataset=False)


def test_sparse_xlsx_cells_preserve_columns_for_audit(tmp_path: Path):
    workbook = tmp_path / "sparse.xlsx"
    _write_minimal_xlsx(
        workbook,
        [("1_1_1_1", "valid")],
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<sheetData><row r="1"><c r="B1" t="inlineStr"><is><t>orphan</t></is></c></row>'
        '<row r="2"><c r="A2" t="inlineStr"><is><t>1_1_1_1</t></is></c>'
        '<c r="B2" t="inlineStr"><is><t>valid</t></is></c></row></sheetData></worksheet>',
    )
    assert read_xlsx_words(workbook) == [("", "orphan"), ("1_1_1_1", "valid")]


def test_import_audits_missing_images_and_quarantines_wrong_writer(tmp_path: Path):
    source = _fixture_dataset(tmp_path)
    workbook = source / "Recognition_Ground_Truth_Texts" / "1" / "1.xlsx"
    _write_minimal_xlsx(
        workbook,
        [("1_1_1_1", "valid"), ("1_1_2_1", "missing")],
    )
    wrong = source / "Recognition_Ground_Truth_Texts" / "84" / "84.xlsx"
    _write_minimal_xlsx(wrong, [("8_1_1_1", "wrong writer")])

    output = tmp_path / "processed"
    summary = build_manifest(source, output, register_dataset=False)
    assert summary["samples"] == 1
    assert summary["excluded_missing_images"] == 1
    assert summary["quarantined_workbooks"] == [str(wrong)]
    anomaly_types = {
        json.loads(line)["type"]
        for line in (output / "source_anomalies.jsonl").read_text(encoding="utf-8").splitlines()
    }
    assert {"missing_image", "quarantined_workbook"} <= anomaly_types


def test_registry_rejects_stale_or_modified_full_manifest(tmp_path: Path, monkeypatch):
    processed = tmp_path / "processed"
    raw = tmp_path / "raw"
    output = processed / "bnhtrd_full"
    junction = raw / "bnhtrd_full_source"
    output.mkdir(parents=True)
    junction.mkdir(parents=True)
    image = junction / "line.jpg"
    image.write_bytes(b"image")
    manifest = output / "samples.jsonl"
    record = {
        "image_path": str(image),
        "split": "train",
        "writer_key": "bnhtrd_1",
    }
    manifest.write_text(json.dumps(record) + "\n", encoding="utf-8")
    anomaly_file = output / "source_anomalies.jsonl"
    anomaly_file.write_text("", encoding="utf-8")
    validation = {
        "samples": 1,
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "source_anomalies_sha256": hashlib.sha256(anomaly_file.read_bytes()).hexdigest(),
        "source_anomaly_count": 0,
        "source_anomaly_categories": {},
        "source_identity": str(junction.resolve()),
    }
    (output / "validation.json").write_text(json.dumps(validation), encoding="utf-8")
    monkeypatch.setattr(acquisition, "PROCESSED_DIR", processed)
    monkeypatch.setattr(acquisition, "RAW_DIR", raw)

    assert acquisition.load_validated_full_bnhtrd() == validation
    manifest.write_text("{}\n", encoding="utf-8")
    assert acquisition.load_validated_full_bnhtrd() is None
