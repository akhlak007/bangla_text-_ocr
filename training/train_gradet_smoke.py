"""CPU/GPU smoke training script for GraDeT-HTR (DTrOCRLMHeadModel + BnGraphemizer)."""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GRADET_ROOT = PROJECT_ROOT / "third_party" / "GraDeT-HTR"
for p in (str(PROJECT_ROOT), str(GRADET_ROOT), str(GRADET_ROOT / "GraDeT_HTR")):
    if p not in sys.path:
        sys.path.insert(0, p)

from backend.database import AppDatabase
from engines.gradet_engine import (
    OfflineBnGraphemizer,
    _ensure_gradet_paths,
    apply_gradet_transformers_compat,
)


def _preprocess_img(path: Path, size: tuple[int, int] = (32, 128)) -> torch.Tensor:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (size[1], size[0]), interpolation=cv2.INTER_LINEAR)
    arr = (resized.astype(np.float32) / 255.0 - 0.5) / 0.5
    return torch.from_numpy(arr).permute(2, 0, 1)


def run_gradet_smoke(
    steps: int = 4,
    batch_size: int = 2,
    lr: float = 1e-4,
    output_dir: Path = PROJECT_ROOT / "runs" / "gradet_smoke",
    compact: bool = True,
    job_id: str | None = None,
) -> dict[str, Any]:
    _ensure_gradet_paths()
    from GraDeT_HTR.config import DTrOCRConfig  # type: ignore
    from GraDeT_HTR.model import DTrOCRLMHeadModel  # type: ignore

    sample_csv = GRADET_ROOT / "sample_train" / "labels" / "label.csv"
    sample_imgs = GRADET_ROOT / "sample_train" / "images"
    vocab_file = GRADET_ROOT / "tokenization" / "bn_grapheme_1296_from_bengali.ai.buet.txt"

    tok = OfflineBnGraphemizer(vocab_file=vocab_file, max_length=24)
    rows = list(csv.DictReader(open(sample_csv, "r", encoding="utf-8")))
    samples = []
    for r in rows:
        p = sample_imgs / r["image_id"].strip()
        if p.exists():
            t = tok.tokenize(r["text"].strip(), add_bos=True, add_eos=True)
            samples.append((_preprocess_img(p), t["input_ids"]))

    # Compact CPU smoke architecture keeps RAM under ~200 MB; full GPU uses 768/12/12
    cfg_dict = (
        dict(
            vocab_size=len(tok.vocab),
            max_position_embeddings=256,
            hidden_size=192,
            num_hidden_layers=2,
            num_attention_heads=4,
            image_size=(32, 128),
            patch_size=(4, 8),
            bn_vocab_file=str(vocab_file),
        )
        if compact
        else dict(
            vocab_size=1420,
            max_position_embeddings=256,
            hidden_size=768,
            num_hidden_layers=12,
            num_attention_heads=12,
            image_size=(32, 128),
            patch_size=(4, 8),
            bn_vocab_file=str(vocab_file),
        )
    )
    cfg = DTrOCRConfig(**cfg_dict)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = apply_gradet_transformers_compat(DTrOCRLMHeadModel(cfg)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    pad_id = tok.pad_token_id
    max_seq = max(len(ids) for _, ids in samples)

    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_dir / "gradet_smoke.pth"
    losses: list[float] = []
    t0 = time.perf_counter()

    model.train()
    for step in range(1, steps + 1):
        batch = [samples[(step * batch_size + k) % len(samples)] for k in range(min(batch_size, len(samples)))]
        px = torch.stack([b[0] for b in batch]).to(device)
        padded_ids = []
        masks = []
        for _, ids in batch:
            pad_len = max_seq - len(ids)
            padded_ids.append(ids + [pad_id] * pad_len)
            masks.append([1] * len(ids) + [0] * pad_len)
        input_ids = torch.tensor(padded_ids, dtype=torch.long, device=device)
        attn_mask = torch.tensor(masks, dtype=torch.long, device=device)

        opt.zero_grad(set_to_none=True)
        out = model(pixel_values=px, input_ids=input_ids, attention_mask=attn_mask, labels=input_ids)
        out.loss.backward()
        opt.step()
        losses.append(round(float(out.loss.item()), 5))

    torch.save({"model_state_dict": model.state_dict(), "config": cfg_dict, "losses": losses}, str(ckpt_path))
    summary = {
        "device": str(device),
        "compact_smoke_config": compact,
        "steps": steps,
        "losses": losses,
        "checkpoint_path": str(ckpt_path),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    if job_id:
        AppDatabase().update_training_job(
            job_id, status="completed", metrics=summary, checkpoint_path=str(ckpt_path), finished=True
        )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--full-arch", action="store_true")
    ap.add_argument("--job-id", default=None)
    ap.add_argument("--summary-out", default=None, help="Optional JSON path for a persistent smoke-run summary.")
    args = ap.parse_args()
    res = run_gradet_smoke(
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        compact=not args.full_arch,
        job_id=args.job_id,
    )
    rendered = json.dumps(res, indent=2)
    if args.summary_out:
        summary_path = Path(args.summary_out)
        if not summary_path.is_absolute():
            summary_path = PROJECT_ROOT / summary_path
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(rendered, encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
