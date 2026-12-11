"""Local Orus OCR engine wrapper supporting offline CPU ONNX checkpoints."""
from __future__ import annotations

import os
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import psutil

from engines.base import BaseOCREngine, LinePrediction, OCRResult
from verification.bengali_text import detect_script, format_ocr_outputs

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ORUS_SRC_DIR = PROJECT_ROOT / "adaptive_bangla_htr" / "_vendor" / "orus_runtime"
DEFAULT_ORUS_DIR = PROJECT_ROOT / "models" / "orus"

REQUIRED_ORUS_FILES = [
    "orus_rec.onnx",
    "orus_lm.npz",
    "orus_lex.txt.gz",
    "orus_pic.onnx",
    "orus_hand.onnx",
    "orus_hand.json",
]


def _ensure_orus_on_path() -> None:
    src_str = str(ORUS_SRC_DIR)
    if src_str not in sys.path:
        sys.path.insert(0, src_str)


class OrusOCREngine(BaseOCREngine):
    """Wraps the locally installed Orus release for offline Bengali/English OCR."""

    name = "orus"

    def __init__(
        self,
        weights_dir: str | Path | None = None,
        rec_model_path: str | Path | None = None,
        det_model_path: str | Path | None = None,
        threads: int = 4,
        enable_tta: bool = True,
        tta_threshold: float = 0.80,
        enable_lexicon: bool = True,
        enable_handwritten_flag: bool = True,
        min_line_conf: float = 0.35,
        model_version: str | None = None,
    ):
        self.weights_dir = Path(weights_dir or os.environ.get("ORUS_WEIGHTS") or DEFAULT_ORUS_DIR)
        self.rec_model_path = Path(rec_model_path) if rec_model_path else self.weights_dir / "orus_rec.onnx"
        self.det_model_path = Path(det_model_path) if det_model_path else self.weights_dir / "det.onnx"
        self.threads = threads
        self.enable_tta = enable_tta
        self.tta_threshold = tta_threshold
        self.enable_lexicon = enable_lexicon
        self.enable_handwritten_flag = enable_handwritten_flag
        self.min_line_conf = min_line_conf
        self.model_version = model_version or self._version_from_manifest()

        self._ocr = None
        self._rec = None
        self._det = None
        self._hand = None
        self._loaded = False

    def _version_from_manifest(self) -> str:
        manifest_path = self.weights_dir / "manifest.json"
        if manifest_path.exists():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                version = str(manifest.get("active_orus_version", "")).strip()
                if version:
                    return version
            except (OSError, ValueError, TypeError):
                pass
        return "Orus-OCR (local weights)"

    def weights_status(self) -> dict[str, Any]:
        missing = [f for f in REQUIRED_ORUS_FILES if not (self.weights_dir / f).exists()]
        has_rec = self.rec_model_path.exists()
        has_det = self.det_model_path.exists()
        return {
            "weights_dir": str(self.weights_dir),
            "rec_model_path": str(self.rec_model_path),
            "rec_exists": has_rec,
            "det_model_path": str(self.det_model_path),
            "det_exists": has_det,
            "missing_artifacts": missing,
            "offline_ready": has_rec and has_det and len(missing) <= 1,
        }

    def health_check(self) -> dict[str, Any]:
        status = self.weights_status()
        status.update(
            {
                "engine": self.name,
                "model_version": self.model_version,
                "loaded": self._loaded,
                "threads": self.threads,
            }
        )
        return status

    def _resolve_det_path(self) -> str:
        if self.det_model_path.exists():
            return str(self.det_model_path)
        from indra_ocr import model_dir

        return str(Path(model_dir(None)) / "det.onnx")

    def load(self) -> None:
        if self._loaded:
            return
        _ensure_orus_on_path()
        import ocr as orus_ocr  # type: ignore

        if not self.rec_model_path.exists():
            raise FileNotFoundError(
                f"Orus recognizer weights not found at {self.rec_model_path}. "
                "Run scripts/download_models.py first."
            )

        det_path = self._resolve_det_path()
        lm_path = self.weights_dir / "orus_lm.npz"
        lex_path = self.weights_dir / "orus_lex.txt.gz"
        pic_path = self.weights_dir / "orus_pic.onnx"
        hand_path = self.weights_dir / "orus_hand.onnx"

        self._rec = orus_ocr.Recognizer(
            str(self.rec_model_path),
            threads=self.threads,
            lm=str(lm_path) if lm_path.exists() else None,
            lex=str(lex_path) if (self.enable_lexicon and lex_path.exists()) else None,
        )
        self._det = orus_ocr.Detector(
            det_path,
            threads=self.threads,
            pic=str(pic_path) if pic_path.exists() else None,
        )
        self._hand = (
            orus_ocr.HandFlag(str(hand_path), threads=min(2, self.threads))
            if (self.enable_handwritten_flag and hand_path.exists())
            else None
        )
        self._loaded = True

    def recognize(
        self,
        image_bgr: np.ndarray,
        mode: str = "page",
        fast: bool = False,
    ) -> OCRResult:
        """Run Orus OCR on a BGR/gray image.

        mode='page': detects lines with Indra det.onnx and reconstructs reading order.
        mode='line': treats the image as a single cropped line/word without line detection.
        """
        self.load()
        _ensure_orus_on_path()
        import ocr as orus_ocr  # type: ignore
        from indra_ocr.rec_preproc import crop_line

        proc = psutil.Process(os.getpid())
        mem_before = proc.memory_info().rss / (1024 * 1024)
        gray = image_bgr if image_bgr.ndim == 2 else cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

        tta = None if (fast or not self.enable_tta) else self.tta_threshold
        orig_lex = self._rec.lex
        if fast:
            self._rec.lex = None

        try:
            t0 = time.perf_counter()
            if mode == "line":
                h, w = gray.shape[:2]
                bg = int(np.percentile(gray, 92)) if gray.size else 255
                pad_y = max(12, h)
                pad_x = max(12, h // 2)
                padded = cv2.copyMakeBorder(
                    gray, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=bg
                )
                box = [float(pad_x), float(pad_y), float(pad_x + w), float(pad_y + h)]
                t1 = time.perf_counter()
                crops = [crop_line(padded, box, height=self._rec.height, window=3)]
                rec_res = self._rec.read_crops(crops, tta=tta)
                t2 = time.perf_counter()
                txt, conf = rec_res[0]
                lines_raw = [
                    dict(
                        bbox=[0.0, 0.0, float(w), float(h)],
                        text=txt,
                        conf=round(float(conf), 4),
                        lang=detect_script(txt),
                    )
                ]
                raw_text = txt
                hw_flag, hw_score = (None, None)
                t3 = t2
            else:
                boxes = self._det(gray)
                t1 = time.perf_counter()
                crops = [
                    crop_line(gray, b[:4], height=self._rec.height, window=3) for b in boxes
                ]
                rec_res = self._rec.read_crops(crops, tta=tta) if crops else []
                t2 = time.perf_counter()
                lines_raw = [
                    dict(
                        bbox=[round(float(v), 1) for v in b[:4]],
                        text=t,
                        conf=round(float(c), 4),
                        lang=detect_script(t),
                    )
                    for b, (t, c) in zip(boxes, rec_res)
                    if c >= self.min_line_conf and t.strip()
                ]
                raw_text = orus_ocr.assemble(orus_ocr.chain(lines_raw)) if lines_raw else ""
                if self._hand is not None:
                    bgr_for_hand = (
                        image_bgr
                        if image_bgr.ndim == 3
                        else cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                    )
                    hw_flag, hw_score = self._hand(bgr_for_hand)
                else:
                    hw_flag, hw_score = (None, None)
                t3 = time.perf_counter()
        finally:
            self._rec.lex = orig_lex

        mem_after = proc.memory_info().rss / (1024 * 1024)
        formatted = format_ocr_outputs(raw_text)
        line_preds = [
            LinePrediction(
                bbox=l["bbox"],
                text=l["text"],
                conf=l["conf"],
                confidence_calibrated=True,
                lang=l["lang"],
            )
            for l in lines_raw
        ]
        confs = [l.conf for l in line_preds if l.conf is not None]
        mean_conf = round(float(np.mean(confs)), 4) if confs else 0.0

        return OCRResult(
            engine=self.name,
            model_version=self._rec.name if hasattr(self._rec, "name") else self.model_version,
            language=detect_script(formatted["verbatim"]),
            text_verbatim=formatted["verbatim"],
            text_normalized=formatted["normalized"],
            lines=line_preds,
            handwritten=None if hw_flag is None else ("Yes" if hw_flag else "No"),
            handwritten_score=None if hw_score is None else round(float(hw_score), 4),
            mean_confidence=mean_conf,
            confidence_calibrated=True,
            latency_ms={
                "detect": round(1000.0 * (t1 - t0), 2),
                "recognize": round(1000.0 * (t2 - t1), 2),
                "handwritten": round(1000.0 * (t3 - t2), 2),
                "total": round(1000.0 * (t3 - t0), 2),
            },
            memory_mb=round(max(mem_before, mem_after), 2),
            provenance={
                "mode": mode,
                "fast": fast,
                "rec_model": str(self.rec_model_path),
                "det_model": str(self.det_model_path) if mode == "page" else None,
            },
        )
