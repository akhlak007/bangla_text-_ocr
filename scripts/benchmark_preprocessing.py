"""Benchmark preprocessing presets against the raw original image on real Bengali handwriting."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engines.orus_engine import OrusOCREngine
from preprocessing.pipeline import PreprocessConfig, Preprocessor
from verification.bengali_text import (
    compute_cer,
    compute_conjunct_metrics,
    compute_grapheme_error_rate,
    compute_wer,
)

PRESETS = ["raw", "safe_hybrid", "scan_enhance", "photo_cleanup", "aggressive_binary"]


def load_eval_lines(max_samples: int = 40) -> list[tuple[Path, str, str]]:
    """Load real Bengali handwritten lines from acquired datasets (prefer rupom held-out)."""
    items: list[tuple[Path, str, str]] = []
    rupom_manifest = PROJECT_ROOT / "datasets" / "raw" / "rupomkhondaker__Bangla_OCR_Hand_writing" / "samples.jsonl"
    if rupom_manifest.exists():
        for line in rupom_manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            p = PROJECT_ROOT / row["image_path"]
            if p.exists():
                items.append((p, row["text_nfc"], "rupom_line"))
            if len(items) >= max_samples:
                break

    if not items:
        gradet_csv = PROJECT_ROOT / "third_party" / "GraDeT-HTR" / "sample_train" / "labels" / "label.csv"
        gradet_imgs = PROJECT_ROOT / "third_party" / "GraDeT-HTR" / "sample_train" / "images"
        if gradet_csv.exists():
            for row in csv.DictReader(open(gradet_csv, "r", encoding="utf-8")):
                p = gradet_imgs / row["image_id"].strip()
                if p.exists():
                    items.append((p, row["text"].strip(), "gradet_sample"))
    return items


def run_preprocessing_benchmark(max_samples: int = 40) -> list[dict[str, Any]]:
    samples = load_eval_lines(max_samples=max_samples)
    if not samples:
        raise RuntimeError("No real Bengali handwriting samples available. Run scripts/acquire_datasets.py first.")

    engine = OrusOCREngine()
    engine.load()
    rows: list[dict[str, Any]] = []

    for preset in PRESETS:
        preproc = Preprocessor(PreprocessConfig.from_preset(preset))
        cers, wers, gers, confs, latencies = [], [], [], [], []
        conj_errs, conj_refs = 0, 0
        for img_path, ref_text, _ in samples:
            prep = preproc.process(img_path)
            res = engine.recognize(prep.processed_bgr, mode="line", fast=False)
            hyp = res.text_normalized
            cers.append(compute_cer(ref_text, hyp))
            wers.append(compute_wer(ref_text, hyp))
            gers.append(compute_grapheme_error_rate(ref_text, hyp))
            cm = compute_conjunct_metrics(ref_text, hyp)
            conj_errs += int(cm["conjunct_errors"])
            conj_refs += int(cm["ref_conjuncts"])
            if res.mean_confidence is not None:
                confs.append(res.mean_confidence)
            latencies.append(res.latency_ms.get("total", 0.0))

        row = {
            "preset": preset,
            "samples": len(samples),
            "mean_cer": round(float(np.mean(cers)), 4),
            "mean_wer": round(float(np.mean(wers)), 4),
            "mean_grapheme_er": round(float(np.mean(gers)), 4),
            "conjunct_er": round(conj_errs / max(1, conj_refs), 4) if conj_refs else 0.0,
            "mean_conf": round(float(np.mean(confs)), 4) if confs else 0.0,
            "mean_latency_ms": round(float(np.mean(latencies)), 2),
        }
        rows.append(row)

    out_dir = PROJECT_ROOT / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "preprocessing_benchmark.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    raw_cer = next(r["mean_cer"] for r in rows if r["preset"] == "raw")
    best = min(rows, key=lambda row: row["mean_cer"])
    md_lines = [
        "# Preprocessing Benchmark Report",
        "",
        f"Evaluated on {len(samples)} real Bengali handwritten line images using `{engine.model_version}` (`mode='line'`).",
        "",
        "| Preset | CER | WER | Grapheme ER | Conjunct ER | Mean Conf | Latency (ms) | Delta CER vs Raw |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        delta = round(r["mean_cer"] - raw_cer, 4)
        sign = "+" if delta > 0 else ""
        md_lines.append(
            f"| `{r['preset']}` | {r['mean_cer']:.4f} | {r['mean_wer']:.4f} | "
            f"{r['mean_grapheme_er']:.4f} | {r['conjunct_er']:.4f} | {r['mean_conf']:.4f} | "
            f"{r['mean_latency_ms']:.2f} | {sign}{delta:.4f} |"
        )
    md_lines.extend(
        [
            "",
            "## Recommendation",
            "",
            f"- **Best measured cropped-line preset:** `{best['preset']}` with CER `{best['mean_cer']:.4f}` on this validation sample.",
            "- Presets that increase CER relative to `raw` (typically aggressive thresholding or heavy CLAHE that damages fine Bengali matra/diacritic strokes) remain disabled by default.",
            "- The public API therefore defaults to mode-aware `auto`: `raw` for cropped lines and `safe_hybrid` for complete pages that may need orientation/deskew handling.",
        ]
    )
    (out_dir / "preprocessing_benchmark.md").write_text("\n".join(md_lines), encoding="utf-8")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare preprocessing presets on labeled lines.")
    parser.add_argument("--max-samples", type=int, default=40)
    args = parser.parse_args()
    print(json.dumps(run_preprocessing_benchmark(max_samples=args.max_samples), indent=2))
