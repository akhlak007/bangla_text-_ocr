"""Calibrate hybrid routing confidence thresholds against validation ground truth."""
from __future__ import annotations

import argparse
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
from verification.bengali_text import compute_cer


def load_validation_samples(max_samples: int = 40) -> list[tuple[Path, str, str]]:
    items: list[tuple[Path, str, str]] = []
    ash = PROJECT_ROOT / "datasets" / "raw" / "ashrafulsohan__bengali-handwritten-text" / "samples.jsonl"
    if ash.exists():
        for line in ash.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row.get("split") == "validation":
                p = PROJECT_ROOT / row["image_path"]
                if p.exists():
                    items.append((p, row["text_nfc"], "page"))
    synth = PROJECT_ROOT / "datasets" / "raw" / "glyphscribe_synth" / "samples.jsonl"
    if synth.exists():
        for line in synth.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row.get("split") == "val":
                p = PROJECT_ROOT / row["image_path"]
                if p.exists():
                    items.append((p, row["text_nfc"], "line"))
    return items[:max_samples]


def calibrate_thresholds(max_samples: int = 40) -> dict[str, Any]:
    samples = load_validation_samples(max_samples=max_samples)
    if not samples:
        raise RuntimeError("No validation samples available for confidence calibration.")

    engine = OrusOCREngine()
    engine.load()
    preproc = Preprocessor(PreprocessConfig.from_preset("safe_hybrid"))

    records: list[dict[str, Any]] = []
    for path, ref, mode in samples:
        prep = preproc.process(path)
        res = engine.recognize(prep.processed_bgr, mode=mode, fast=False)
        cer = compute_cer(ref, res.text_normalized)
        records.append(
            {
                "path": str(path.relative_to(PROJECT_ROOT)),
                "mode": mode,
                "mean_conf": res.mean_confidence or 0.0,
                "cer": cer,
            }
        )

    sweep = []
    for thr in [0.55, 0.65, 0.75, 0.80, 0.85, 0.90]:
        above = [r for r in records if r["mean_conf"] >= thr]
        below = [r for r in records if r["mean_conf"] < thr]
        sweep.append(
            {
                "threshold": thr,
                "accepted_pct": round(100.0 * len(above) / len(records), 1),
                "accepted_mean_cer": round(float(np.mean([r["cer"] for r in above])), 4) if above else None,
                "flagged_mean_cer": round(float(np.mean([r["cer"] for r in below])), 4) if below else None,
            }
        )

    # Pick conf_low where flagged samples have markedly higher CER, conf_high where accepted CER is lowest
    valid_high = [s for s in sweep if s["accepted_mean_cer"] is not None and s["accepted_pct"] >= 20.0]
    best_high = min(valid_high, key=lambda s: s["accepted_mean_cer"])["threshold"] if valid_high else 0.85
    best_low = round(max(0.55, best_high - 0.15), 2)

    out = {
        "validation_samples": len(records),
        "recommended_conf_low": best_low,
        "recommended_conf_high": best_high,
        "sweep": sweep,
    }
    cfg_out = PROJECT_ROOT / "configs" / "calibrated_thresholds.json"
    cfg_out.write_text(json.dumps(out, indent=2), encoding="utf-8")

    md = [
        "# Confidence Calibration Report",
        "",
        f"Evaluated on {len(records)} validation samples (`ashrafulsohan` validation split + `GlyphScribe` val split).",
        "",
        f"- **Recommended `conf_low`**: `{best_low}`",
        f"- **Recommended `conf_high`**: `{best_high}`",
        "",
        "| Threshold | Local Accepted % | Accepted Mean CER | Flagged Mean CER |",
        "|---:|---:|---:|---:|",
    ]
    for s in sweep:
        md.append(
            f"| {s['threshold']:.2f} | {s['accepted_pct']:.1f}% | {s['accepted_mean_cer']} | {s['flagged_mean_cer']} |"
        )
    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "calibration_report.md").write_text("\n".join(md), encoding="utf-8")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calibrate local OCR confidence thresholds.")
    parser.add_argument("--max-samples", type=int, default=40)
    args = parser.parse_args()
    print(json.dumps(calibrate_thresholds(max_samples=args.max_samples), indent=2))
