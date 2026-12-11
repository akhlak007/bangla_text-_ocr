"""Evaluate a fine-tuned checkpoint vs baseline on untouched test data with regression gating."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.database import AppDatabase
from engines.orus_engine import OrusOCREngine
from preprocessing.pipeline import PreprocessConfig, Preprocessor
from verification.bengali_text import compute_cer, compute_wer


def load_untouched_test_items(max_items: int = 30) -> list[tuple[Path, str, str]]:
    items: list[tuple[Path, str, str]] = []
    rupom = PROJECT_ROOT / "datasets" / "raw" / "rupomkhondaker__Bangla_OCR_Hand_writing" / "samples.jsonl"
    if rupom.exists():
        for line in rupom.read_text(encoding="utf-8").splitlines()[:max_items]:
            r = json.loads(line)
            p = PROJECT_ROOT / r["image_path"]
            if p.exists():
                items.append((p, r["text_nfc"], "line"))
    return items


def compare_and_gate_deployment(
    candidate_path: Path,
    version_name: str,
    max_items: int = 30,
    max_regression_rate: float = 0.20,
    min_improvement: float = 0.005,
    register: bool = True,
) -> dict[str, Any]:
    items = load_untouched_test_items(max_items=max_items)
    if not items:
        raise RuntimeError("No untouched test items found.")

    baseline_engine = OrusOCREngine()
    candidate_engine = OrusOCREngine(rec_model_path=candidate_path, model_version=version_name)
    baseline_engine.load()
    candidate_engine.load()
    preproc = Preprocessor(PreprocessConfig.from_preset("safe_hybrid"))

    base_cers, cand_cers, base_wers, cand_wers = [], [], [], []
    base_ms, cand_ms = [], []
    regressions: list[dict[str, Any]] = []

    for img_p, ref, mode in items:
        prep = preproc.process(img_p)
        t0 = time.perf_counter()
        rb = baseline_engine.recognize(prep.processed_bgr, mode=mode)
        base_ms.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        rc = candidate_engine.recognize(prep.processed_bgr, mode=mode)
        cand_ms.append((time.perf_counter() - t1) * 1000.0)

        bc = compute_cer(ref, rb.text_normalized)
        cc = compute_cer(ref, rc.text_normalized)
        base_cers.append(bc)
        cand_cers.append(cc)
        base_wers.append(compute_wer(ref, rb.text_normalized))
        cand_wers.append(compute_wer(ref, rc.text_normalized))

        if cc > bc + 0.05:
            regressions.append(
                {
                    "image": str(img_p.relative_to(PROJECT_ROOT)),
                    "ref": ref,
                    "baseline": rb.text_normalized,
                    "candidate": rc.text_normalized,
                    "baseline_cer": round(bc, 4),
                    "candidate_cer": round(cc, 4),
                }
            )

    mean_base_cer = float(np.mean(base_cers))
    mean_cand_cer = float(np.mean(cand_cers))
    mean_base_wer = float(np.mean(base_wers))
    mean_cand_wer = float(np.mean(cand_wers))
    reg_rate = len(regressions) / max(1, len(items))
    improved = (mean_base_cer - mean_cand_cer) >= min_improvement
    acceptable_reg = reg_rate <= max_regression_rate
    deploy_approved = improved and acceptable_reg

    if register:
        db = AppDatabase()
        db.register_model(
            engine="orus",
            version=version_name,
            path=str(candidate_path),
            base_model="Orus-OCR-0.1-alpha",
            cer_test=round(mean_cand_cer, 4),
            wer_test=round(mean_cand_wer, 4),
            latency_ms=round(float(np.mean(cand_ms)), 2),
            is_active=deploy_approved,
            status="promoted" if deploy_approved else "evaluated_not_promoted",
            notes=f"Regressions={len(regressions)}/{len(items)}, baseline_cer={mean_base_cer:.4f}",
        )

    return {
        "candidate_path": str(candidate_path),
        "version_name": version_name,
        "test_samples": len(items),
        "baseline_cer": round(mean_base_cer, 4),
        "candidate_cer": round(mean_cand_cer, 4),
        "baseline_wer": round(mean_base_wer, 4),
        "candidate_wer": round(mean_cand_wer, 4),
        "baseline_latency_ms": round(float(np.mean(base_ms)), 2),
        "candidate_latency_ms": round(float(np.mean(cand_ms)), 2),
        "regression_count": len(regressions),
        "regression_rate": round(reg_rate, 4),
        "deploy_approved": deploy_approved,
        "decision_reason": (
            "Approved for production activation."
            if deploy_approved
            else "Held back from deployment: insufficient improvement or excessive regressions on untouched test set."
        ),
        "regressions_sample": regressions[:10],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--version", required=True)
    ap.add_argument("--max-items", type=int, default=30)
    ap.add_argument("--no-register", action="store_true")
    args = ap.parse_args()
    out = compare_and_gate_deployment(
        Path(args.candidate), args.version, max_items=args.max_items, register=not args.no_register
    )
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
