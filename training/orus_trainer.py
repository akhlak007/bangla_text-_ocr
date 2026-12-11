"""Reproducible PyTorch trainer and ONNX exporter for Orus-OCR RecNet (CPU and CUDA compatible)."""
from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ORUS_SRC_DIR = PROJECT_ROOT / "third_party" / "Orus-OCR-V1.0" / "orus"
if str(ORUS_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(ORUS_SRC_DIR))


@dataclass
class OrusTrainConfig:
    run_name: str = "orus_finetune"
    resume_ckpt: str = str(PROJECT_ROOT / "models" / "orus" / "orus_rec.pt")
    output_dir: str = str(PROJECT_ROOT / "runs" / "orus_smoke")
    steps: int = 20
    batch_size: int = 4
    grad_accum_steps: int = 1
    lr: float = 2e-5
    weight_decay: float = 0.01
    eval_every: int = 10
    patience: int = 5
    height: int = 48
    use_warp_aug: bool = True
    seed: int = 42
    export_onnx: bool = True


def prepare_ink_crop(image_path: str | Path, height: int = 48) -> np.ndarray:
    """Convert a line/word image into a 3*height ink map [3*height, W] uint8 (255 = ink)."""
    from indra_ocr.rec_preproc import crop_line  # type: ignore

    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"Unable to read image: {image_path}")
    h, w = gray.shape[:2]
    bg = int(np.percentile(gray, 92)) if gray.size else 255
    pad_y = max(12, h)
    pad_x = max(12, h // 2)
    padded = cv2.copyMakeBorder(gray, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=bg)
    box = [float(pad_x), float(pad_y), float(pad_x + w), float(pad_y + h)]
    return crop_line(padded, box, height=height, window=3)


def _collate_samples(samples: list[tuple[np.ndarray, list[int]]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    max_w = int(math.ceil(max(im.shape[1] for im, _ in samples) / 8.0) * 8)
    max_w = max(max_w, 32)
    h = samples[0][0].shape[0]
    x = np.zeros((len(samples), 1, h, max_w), dtype=np.float32)
    widths = []
    targets = []
    target_lens = []
    for i, (im, ids) in enumerate(samples):
        x[i, 0, :, : im.shape[1]] = im.astype(np.float32) / 255.0
        widths.append(im.shape[1])
        targets.extend(ids)
        target_lens.append(len(ids))
    return (
        torch.from_numpy(x),
        torch.tensor(widths, dtype=torch.long),
        torch.tensor(targets, dtype=torch.long),
        torch.tensor(target_lens, dtype=torch.long),
    )


def export_orus_onnx(ckpt_path: Path, onnx_out: Path) -> dict[str, Any]:
    """Export trained RecNet PyTorch checkpoint to FP32 ONNX and verify argmax parity."""
    import onnx
    import onnxruntime as ort
    from ocr_model import RecNet  # type: ignore

    ck = torch.load(str(ckpt_path), map_location="cpu")
    net = RecNet(**ck["cfg"]).eval()
    net.load_state_dict(ck["model"])
    x = torch.zeros(2, 1, 3 * net.height, 256)
    w = torch.tensor([256, 200])
    onnx_out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        net,
        (x, w),
        str(onnx_out),
        input_names=["x", "widths"],
        output_names=["logits", "lengths"],
        dynamic_axes={"x": {0: "B", 3: "W"}, "widths": {0: "B"}, "logits": {0: "B", 1: "T"}, "lengths": {0: "B"}},
        opset_version=17,
        dynamo=False,
    )
    m = onnx.load(str(onnx_out))
    for k, v in {
        "name": ck.get("name", "Orus-OCR-finetuned"),
        "vocab": json.dumps(ck["chars"], ensure_ascii=False),
        "cfg": json.dumps(ck["cfg"]),
        "val": json.dumps(ck.get("val", {})),
    }.items():
        m.metadata_props.add(key=k, value=v)
    onnx.save(m, str(onnx_out))

    xr = (torch.rand(3, 1, 3 * net.height, 320) > 0.85).float()
    wr = torch.tensor([320, 250, 100])
    with torch.no_grad():
        ref = net(xr, wr)[0].numpy()
    sess = ort.InferenceSession(str(onnx_out), providers=["CPUExecutionProvider"])
    got = sess.run(["logits"], {"x": xr.numpy(), "widths": wr.numpy()})[0]
    agree = float((got.argmax(-1) == ref.argmax(-1)).mean())
    if agree <= 0.999:
        raise RuntimeError(f"ONNX export parity check failed: argmax agreement={agree:.4f}")
    return {
        "onnx_path": str(onnx_out),
        "size_mb": round(onnx_out.stat().st_size / 1e6, 3),
        "argmax_agreement": round(agree, 6),
    }


def train_orus(
    train_items: list[tuple[str, str]],
    val_items: list[tuple[str, str]],
    cfg: OrusTrainConfig,
    db: Any | None = None,
    job_id: str | None = None,
) -> dict[str, Any]:
    """Train or fine-tune Orus RecNet on (image_path, text) pairs with checkpointing and metrics."""
    from ocr_aug import with_warp  # type: ignore
    from ocr_model import RecNet, adapt  # type: ignore
    from ocr_train import gpu_aug  # type: ignore
    from rapidfuzz.distance import Levenshtein
    from vocab import CHARS, decode, encode  # type: ignore

    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_cfg = dict(c=128, e=256, depth=10, rnn=128, height=cfg.height)
    resume_path = Path(cfg.resume_ckpt)
    ck = None
    if resume_path.exists():
        ck = torch.load(str(resume_path), map_location="cpu")
        if isinstance(ck, dict) and "cfg" in ck:
            model_cfg = dict(ck["cfg"])
            model_cfg.setdefault("height", 32)
    model = RecNet(**model_cfg)

    if ck is not None:
        sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        model.load_state_dict(adapt(sd, model), strict=False)
        resumed_from = str(resume_path)
    else:
        resumed_from = "scratch"

    crop_height = int(model.height)

    encoded_train: list[tuple[np.ndarray, list[int], str]] = []
    for img_p, text in train_items:
        ids = encode(text)
        if ids:
            crop = prepare_ink_crop(img_p, height=crop_height)
            # Ensure width can accommodate CTC target length
            if len(ids) + sum(a == b for a, b in zip(ids, ids[1:])) <= max(1, crop.shape[1] // 4):
                encoded_train.append((crop, ids, text))

    encoded_val: list[tuple[np.ndarray, list[int], str]] = []
    for img_p, text in val_items:
        ids = encode(text)
        if ids:
            crop = prepare_ink_crop(img_p, height=crop_height)
            encoded_val.append((crop, ids, text))

    if not encoded_train:
        raise ValueError("No valid training samples remained after vocabulary encoding.")
    if not encoded_val:
        encoded_val = encoded_train[: min(4, len(encoded_train))]

    model.to(device)
    aug_fn = with_warp(gpu_aug) if cfg.use_warp_aug else gpu_aug
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=cfg.lr,
        total_steps=max(1, cfg.steps),
        pct_start=min(0.2, max(0.05, 1.0 / max(2, cfg.steps))),
        div_factor=10,
        final_div_factor=50,
    )

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_jsonl = out_dir / f"{cfg.run_name}_metrics.jsonl"
    best_ckpt = out_dir / f"{cfg.run_name}_best.pt"
    last_ckpt = out_dir / f"{cfg.run_name}_last.pt"

    def evaluate_val() -> tuple[float, float]:
        model.eval()
        ed_total = 0
        char_total = 0
        loss_vals: list[float] = []
        with torch.no_grad():
            for i in range(0, len(encoded_val), cfg.batch_size):
                chunk = encoded_val[i : i + cfg.batch_size]
                bx, bw, btg, btl = _collate_samples([(c, ids) for c, ids, _ in chunk])
                bx, bw, btg, btl = bx.to(device), bw.to(device), btg.to(device), btl.to(device)
                lg, ln = model(bx, bw)
                lp = F.log_softmax(lg.float(), -1).transpose(0, 1)
                vloss = F.ctc_loss(lp, btg, ln, btl, blank=0, zero_infinity=True)
                loss_vals.append(float(vloss.item()))
                preds = lg.argmax(-1).cpu().numpy()
                for k, (_, _, ref_txt) in enumerate(chunk):
                    pred_txt = decode(preds[k, : int(ln[k])])
                    ed_total += Levenshtein.distance(pred_txt, ref_txt)
                    char_total += max(1, len(ref_txt))
        model.train()
        return float(np.mean(loss_vals)), ed_total / max(1, char_total)

    best_val_cer = float("inf")
    no_improve_evals = 0
    history: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    model.train()
    opt.zero_grad(set_to_none=True)

    for step in range(1, cfg.steps + 1):
        idxs = rng.integers(0, len(encoded_train), size=min(cfg.batch_size, len(encoded_train)))
        batch = [(encoded_train[int(i)][0], encoded_train[int(i)][1]) for i in idxs]
        bx, bw, btg, btl = _collate_samples(batch)
        bx = aug_fn(bx.to(device))
        bw, btg, btl = bw.to(device), btg.to(device), btl.to(device)

        use_amp = device.type == "cuda"
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            lg, ln = model(bx, bw)
        lp = F.log_softmax(lg.float(), -1).transpose(0, 1)
        loss = F.ctc_loss(lp, btg, ln, btl, blank=0, zero_infinity=True) / cfg.grad_accum_steps
        loss.backward()

        if step % cfg.grad_accum_steps == 0 or step == cfg.steps:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)

        step_loss = float(loss.item() * cfg.grad_accum_steps)
        entry: dict[str, Any] = {
            "step": step,
            "train_loss": round(step_loss, 5),
            "lr": float(sched.get_last_lr()[0]),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }

        if step % cfg.eval_every == 0 or step == cfg.steps:
            val_loss, val_cer = evaluate_val()
            entry["val_loss"] = round(val_loss, 5)
            entry["val_cer"] = round(val_cer, 5)
            ck_payload = {
                "model": model.state_dict(),
                "cfg": model_cfg,
                "chars": CHARS,
                "val": {"val_cer": val_cer, "val_loss": val_loss},
                "step": step,
                "name": cfg.run_name,
            }
            torch.save(ck_payload, str(last_ckpt))
            if val_cer <= best_val_cer:
                best_val_cer = val_cer
                no_improve_evals = 0
                torch.save(ck_payload, str(best_ckpt))
            else:
                no_improve_evals += 1

        history.append(entry)
        with open(log_jsonl, "a", encoding="utf-8") as lf:
            lf.write(json.dumps(entry) + "\n")

        if db is not None and job_id is not None:
            db.update_training_job(
                job_id,
                metrics={"latest": entry, "history_len": len(history), "best_val_cer": best_val_cer},
                checkpoint_path=str(best_ckpt) if best_ckpt.exists() else str(last_ckpt),
            )

        if no_improve_evals >= cfg.patience:
            break

    onnx_info = None
    if cfg.export_onnx and best_ckpt.exists():
        onnx_info = export_orus_onnx(best_ckpt, out_dir / f"{cfg.run_name}.onnx")

    return {
        "config": asdict(cfg),
        "device": str(device),
        "resumed_from": resumed_from,
        "train_samples": len(encoded_train),
        "val_samples": len(encoded_val),
        "best_val_cer": round(best_val_cer, 5),
        "best_ckpt": str(best_ckpt),
        "last_ckpt": str(last_ckpt),
        "onnx_export": onnx_info,
        "history": history,
    }
