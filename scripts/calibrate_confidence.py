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
    page_items: list[tuple[Path, str, str]] = []
    line_items: list[tuple[Path, str, str]] = []
    ash = PROJECT_ROOT / "datasets" / "raw" / "ashrafulsohan__bengali-handwritten-text" / "samples.jsonl"
    if ash.exists():
        for line in ash.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row.get("split") == "validation":
                p = PROJECT_ROOT / row["image_path"]
                if p.exists():
                    page_items.append((p, row["text_nfc"], "page"))
    synth = PROJECT_ROOT / "datasets" / "raw" / "glyphscribe_synth" / "samples.jsonl"
    if synth.exists():
        for line in synth.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row.get("split") == "val":
                p = PROJECT_ROOT / row["image_path"]
                if p.exists():
                    line_items.append((p, row["text_nfc"], "line"))

    # Stratify instead of allowing the first manifest to consume the full cap.
    page_cap = min(len(page_items), (max_samples + 1) // 2)
    line_cap = min(len(line_items), max_samples // 2)
    selected = page_items[:page_cap] + line_items[:line_cap]
    if len(selected) < max_samples:
        remaining = page_items[page_cap:] + line_items[line_cap:]
        selected.extend(remaining[: max_samples - len(selected)])
    return selected


def _confidence_sweep(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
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
    return sweep


def _recommend(sweep: list[dict[str, Any]]) -> tuple[float, float]:
    valid_high = [s for s in sweep if s["accepted_mean_cer"] is not None and s["accepted_pct"] >= 20.0]
    best_high = min(valid_high, key=lambda s: s["accepted_mean_cer"])["threshold"] if valid_high else 0.85
    return round(max(0.55, best_high - 0.15), 2), best_high


def calibrate_thresholds(max_samples: int = 40) -> dict[str, Any]:
    samples = load_validation_samples(max_samples=max_samples)
    if not samples:
        raise RuntimeError("No validation samples available for confidence calibration.")

    engine = OrusOCREngine()
    engine.load()
    preproc = Preprocessor(PreprocessConfig.from_preset("safe_hybrid"))

    records: list[dict[str, Any]] = []
    for path, ref, mode in samples:
        resolved_preset = "raw" if mode == "line" else "safe_hybrid"
        preproc = Preprocessor(PreprocessConfig.from_preset(resolved_preset))
        prep = preproc.process(path)
        res = engine.recognize(prep.processed_bgr, mode=mode, fast=False)
        cer = compute_cer(ref, res.text_normalized)
        records.append(
            {
                "path": str(path.relative_to(PROJECT_ROOT)),
                "mode": mode,
                "resolved_preset": resolved_preset,
                "mean_conf": res.mean_confidence or 0.0,
                "cer": cer,
            }
        )

    sweep = _confidence_sweep(records)
    best_low, best_high = _recommend(sweep)
    by_mode: dict[str, Any] = {}
    for mode in ("line", "page"):
        mode_records = [record for record in records if record["mode"] == mode]
        if mode_records:
            mode_sweep = _confidence_sweep(mode_records)
            mode_low, mode_high = _recommend(mode_sweep)
            by_mode[mode] = {
                "samples": len(mode_records),
                "resolved_preset": "raw" if mode == "line" else "safe_hybrid",
                "recommended_conf_low": mode_low,
                "recommended_conf_high": mode_high,
                "sweep": mode_sweep,
            }

    out = {
        "validation_samples": len(records),
        "recommended_conf_low": best_low,
        "recommended_conf_high": best_high,
        "composition": {
            "line": sum(record["mode"] == "line" for record in records),
            "page": sum(record["mode"] == "page" for record in records),
        },
        "by_mode": by_mode,
        "sweep": sweep,
    }
    cfg_out = PROJECT_ROOT / "configs" / "calibrated_thresholds.json"
    cfg_out.write_text(json.dumps(out, indent=2), encoding="utf-8")

    md = [
        "# Confidence Calibration Report",
        "",
        f"Evaluated on {len(records)} stratified validation samples: {out['composition']['page']} pages with `safe_hybrid` and {out['composition']['line']} cropped lines with `raw`.",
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
