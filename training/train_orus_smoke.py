"""CLI smoke test and fine-tuning runner for Orus-OCR."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.database import AppDatabase
from training.orus_trainer import OrusTrainConfig, train_orus


def load_sample_pairs() -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Load training pairs from verified feedback first, falling back to GraDeT sample_train."""
    db = AppDatabase()
    verified = db.list_feedback(only_training_eligible=True)
    pairs: list[tuple[str, str]] = []
    for item in verified:
        img_ref = item.get("cropped_line_path") or item.get("original_image_path")
        if img_ref:
            p = Path(img_ref)
            if not p.is_absolute():
                p = PROJECT_ROOT / p
            if p.exists() and item.get("corrected_text", "").strip():
                pairs.append((str(p), item["corrected_text"].strip()))

    # Supplement with local sample_train if fewer than 6 verified items exist (for smoke test)
    sample_csv = PROJECT_ROOT / "third_party" / "GraDeT-HTR" / "sample_train" / "labels" / "label.csv"
    sample_imgs = PROJECT_ROOT / "third_party" / "GraDeT-HTR" / "sample_train" / "images"
    if len(pairs) < 6 and sample_csv.exists():
        with open(sample_csv, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                img_p = sample_imgs / row["image_id"].strip()
                txt = row["text"].strip()
                if img_p.exists() and txt:
                    pairs.append((str(img_p), txt))

    split_idx = max(1, int(len(pairs) * 0.8))
    return pairs[:split_idx], pairs[split_idx:] or pairs[:2]


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Orus-OCR fine-tuning or smoke test.")
    ap.add_argument("--name", default="orus_smoke")
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--eval-every", type=int, default=3)
    ap.add_argument("--resume", default=str(PROJECT_ROOT / "models" / "orus" / "orus_rec.pt"))
    ap.add_argument("--output-dir", default=str(PROJECT_ROOT / "runs" / "orus_smoke"))
    ap.add_argument("--no-onnx", action="store_true")
    ap.add_argument("--job-id", default=None)
    ap.add_argument("--summary-out", default=None, help="Optional JSON path for a persistent smoke-run summary.")
    args = ap.parse_args()

    train_items, val_items = load_sample_pairs()
    db = AppDatabase() if args.job_id else None
    cfg = OrusTrainConfig(
        run_name=args.name,
        resume_ckpt=args.resume,
        output_dir=args.output_dir,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        eval_every=args.eval_every,
        export_onnx=not args.no_onnx,
    )
    summary = train_orus(train_items, val_items, cfg, db=db, job_id=args.job_id)
    if db is not None and args.job_id:
        db.update_training_job(
            args.job_id,
            status="completed",
            metrics=summary,
            checkpoint_path=summary["best_ckpt"],
            finished=True,
        )
    rendered = json.dumps(summary, ensure_ascii=False, indent=2)
    if args.summary_out:
        summary_path = Path(args.summary_out)
        if not summary_path.is_absolute():
            summary_path = PROJECT_ROOT / summary_path
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(rendered, encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
