"""QuwsarOhi/bengali_word_ocr local engine wrapper.

Wraps the upstream DenseNet121 + BiGRU CTC recognizer (trained on the
BanglaWriting word-level dataset, paper: NCCC 2021) for offline Bengali
handwritten word recognition.

The upstream project only ships a TensorFlow SavedModel saved with a 2021-era
Keras (which TF >= 2.16 cannot revive because of legacy optimizer slots).  We
therefore reload the export as a TF1 ``MetaGraphDef`` graph and evaluate the
``dense2`` softmax output directly, decoding with greedy CTC.

Character vocabulary is not embedded in the checkpoint; it is reconstructed from
the BanglaWriting word annotations and stored in
``models/bengali_word_ocr/charset.json`` (see
``scripts/build_bengali_word_ocr_vocab.py``).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

# Configure BLAS/TF threading before TensorFlow is imported. Large default
# thread pools can fail to allocate on constrained local machines.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import cv2
import numpy as np
import psutil

from engines.base import BaseOCREngine, LinePrediction, OCRResult
from verification.bengali_text import detect_script, format_ocr_outputs

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS_DIR = PROJECT_ROOT / "third_party" / "bengali_word_ocr" / "OCR_v2" / "ocr_DenseNet121_GRU"
PROJECT_VOCAB_PATH = PROJECT_ROOT / "models" / "bengali_word_ocr" / "charset.json"
PACKAGED_VOCAB_PATH = Path(__file__).with_name("resources") / "bengali_word_ocr_charset.json"
DEFAULT_VOCAB_PATH = PROJECT_VOCAB_PATH if PROJECT_VOCAB_PATH.is_file() else PACKAGED_VOCAB_PATH

INPUT_W = 200
INPUT_H = 50
IMAGENET_MEAN = np.array([103.939, 116.779, 123.68], dtype="float32")

FALLBACK_CHARSET = (
    "।ঁংঃঅআইঈউঋএঐওঔকখগঘঙচছজঝঞটঠডঢণতথদধনপফবভমযরলশষসহািীুূৃেৈোৌ্ৎড়ঢ়য়০১২৩৪৫৬৭৮৯"
)


class BengaliWordOCRReadinessError(RuntimeError):
    """The optional Bengali Word OCR runtime or its artifacts are unusable."""


class BengaliWordOCREngine(BaseOCREngine):
    """Offline Bengali handwritten word/line OCR using the bengali_word_ocr model."""

    name = "bengali_word_ocr"

    def __init__(
        self,
        weights_dir: str | Path | None = None,
        vocab_path: str | Path | None = None,
        threads: int = 2,
        strip_edge_danda: bool = True,
    ):
        self.weights_dir = Path(weights_dir or DEFAULT_WEIGHTS_DIR)
        self.vocab_path = Path(vocab_path or DEFAULT_VOCAB_PATH)
        self.threads = max(1, int(threads))
        self.strip_edge_danda = strip_edge_danda

        self.charset, self._vocab_valid, self._vocab_error = self._load_charset()
        self.blank_index = len(self.charset)

        self._tf = None
        self._graph = None
        self._session = None
        self._image_input = None
        self._txt_input = None
        self._logits = None
        self._loaded = False
        self.model_version = "bengali_word_ocr (DenseNet121+GRU, BanglaWriting)"

    # ------------------------------------------------------------------ setup
    def _load_charset(self) -> tuple[list[str], bool, str | None]:
        if self.vocab_path.exists():
            try:
                payload = json.loads(self.vocab_path.read_text(encoding="utf-8"))
                chars = payload.get("charset") if isinstance(payload, dict) else payload
                if not isinstance(chars, list) or not chars:
                    raise ValueError("charset must be a non-empty JSON list")
                if any(not isinstance(char, str) or len(char) != 1 for char in chars):
                    raise ValueError("every charset entry must be exactly one Unicode character")
                if len(set(chars)) != len(chars):
                    raise ValueError("charset entries must be unique")
                if isinstance(payload, dict):
                    if payload.get("size") != len(chars):
                        raise ValueError("size must equal the number of charset entries")
                    if payload.get("blank_index") != len(chars):
                        raise ValueError("blank_index must immediately follow the charset")
                return list(chars), True, None
            except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
                return list(FALLBACK_CHARSET), False, str(exc)
        return list(FALLBACK_CHARSET), False, "vocabulary file does not exist"

    def _saved_model_dir(self) -> Path:
        return self.weights_dir

    def weights_status(self) -> dict[str, Any]:
        model_dir = self._saved_model_dir()
        has_pb = (model_dir / "saved_model.pb").exists()
        has_vars = (model_dir / "variables").exists()
        return {
            "weights_dir": str(model_dir),
            "saved_model_exists": has_pb,
            "variables_exist": has_vars,
            "vocab_path": str(self.vocab_path),
            "vocab_exists": self.vocab_path.is_file(),
            "vocab_valid": self._vocab_valid,
            "vocab_error": self._vocab_error,
            "vocab_size": len(self.charset),
            "blank_index": self.blank_index,
        }

    def health_check(self) -> dict[str, Any]:
        status = self.weights_status()
        try:
            import importlib.util

            has_tf = importlib.util.find_spec("tensorflow") is not None
        except (ImportError, ValueError):
            has_tf = False
        status.update(
            {
                "engine": self.name,
                "model_version": self.model_version,
                "tensorflow_available": has_tf,
                "loaded": self._loaded,
                "offline_ready": bool(
                    status["saved_model_exists"]
                    and status["variables_exist"]
                    and status["vocab_valid"]
                    and has_tf
                ),
            }
        )
        return status

    def load(self) -> None:
        if self._loaded:
            return
        if not self._vocab_valid:
            raise BengaliWordOCRReadinessError(
                f"bengali_word_ocr vocabulary is missing or invalid at {self.vocab_path}: "
                f"{self._vocab_error}. Run: python scripts/build_bengali_word_ocr_vocab.py"
            )
        model_dir = self._saved_model_dir()
        if not (model_dir / "saved_model.pb").exists():
            raise BengaliWordOCRReadinessError(
                f"bengali_word_ocr SavedModel not found at {model_dir}. "
                "Run: git clone https://github.com/QuwsarOhi/bengali_word_ocr "
                "third_party/bengali_word_ocr"
            )
        try:
            import tensorflow.compat.v1 as tf
        except Exception as exc:  # pragma: no cover - depends on optional native runtime
            raise BengaliWordOCRReadinessError(
                "A working TensorFlow runtime is required for the bengali_word_ocr engine. "
                "Install it with: pip install -r requirements-bengali-word-ocr.txt"
            ) from exc

        graph = tf.Graph()
        config = tf.ConfigProto(
            intra_op_parallelism_threads=self.threads,
            inter_op_parallelism_threads=self.threads,
        )
        config.gpu_options.allow_growth = True
        session = None
        try:
            session = tf.Session(graph=graph, config=config)
            with graph.as_default():
                tf.saved_model.loader.load(session, [tf.saved_model.SERVING], str(model_dir))
                self._image_input = graph.get_tensor_by_name("serving_default_image:0")
                self._txt_input = graph.get_tensor_by_name("serving_default_txt:0")
                # CTCLayer output is the dense2 softmax; the graph also exposes it via
                # the "ctc_loss" serving signature.
                self._logits = graph.get_tensor_by_name("StatefulPartitionedCall:0")
            output_classes = self._logits.shape.as_list()[-1]
            expected_classes = len(self.charset) + 1
            if output_classes is not None and output_classes != expected_classes:
                raise ValueError(
                    f"model has {output_classes} output classes; vocabulary requires {expected_classes}"
                )
        except Exception as exc:
            if session is not None:
                session.close()
            raise BengaliWordOCRReadinessError(
                f"bengali_word_ocr SavedModel at {model_dir} is incompatible or damaged: {exc}"
            ) from exc

        self._tf = tf
        self._graph = graph
        self._session = session
        self._loaded = True

    # -------------------------------------------------------------- inference
    def _preprocess_word(self, gray: np.ndarray) -> np.ndarray:
        resized = cv2.resize(gray, (INPUT_W, INPUT_H), interpolation=cv2.INTER_LINEAR)
        resized = resized.astype("float32")
        transposed = np.transpose(resized, (1, 0))  # (INPUT_W, INPUT_H)
        stacked = np.stack([transposed, transposed, transposed], axis=-1)
        bgr = stacked[..., ::-1]
        normalized = bgr - IMAGENET_MEAN
        return normalized[None, ...].astype("float32")

    def _decode(self, probs: np.ndarray) -> tuple[str, float]:
        indices = np.argmax(probs, axis=-1)
        top_probs = np.max(probs, axis=-1)
        chars: list[str] = []
        kept_probs: list[float] = []
        prev = -1
        for step, idx in enumerate(indices):
            idx = int(idx)
            if idx != prev and idx != self.blank_index and idx < len(self.charset):
                chars.append(self.charset[idx])
                kept_probs.append(float(top_probs[step]))
            prev = idx
        text = "".join(chars)
        if self.strip_edge_danda:
            text = text.strip("। \t\r\n")
        conf = round(float(np.mean(kept_probs)), 4) if kept_probs else 0.0
        return text, conf

    def _recognize_word(self, gray: np.ndarray) -> tuple[str, float]:
        self.load()
        tensor = self._preprocess_word(gray)
        # The CTC text input is unused by the forward softmax but is required by
        # the traced serving function; feed a minimal valid label.
        dummy_txt = np.zeros((1, 1), dtype="float32")
        try:
            probs = self._session.run(
                self._logits,
                {self._image_input: tensor, self._txt_input: dummy_txt},
            )[0]
        except Exception as exc:
            raise BengaliWordOCRReadinessError(
                f"bengali_word_ocr SavedModel inference failed: {exc}"
            ) from exc
        expected_classes = len(self.charset) + 1
        if probs.ndim != 2 or probs.shape[-1] != expected_classes:
            raise BengaliWordOCRReadinessError(
                f"bengali_word_ocr returned shape {probs.shape}; expected "
                f"[time, {expected_classes}] for the configured vocabulary"
            )
        return self._decode(probs)

    # ------------------------------------------------------------ segmentation
    @staticmethod
    def _binarize(gray: np.ndarray) -> np.ndarray:
        if gray.ndim != 2:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        _, bw = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        return bw

    @classmethod
    def _segment_lines(cls, gray: np.ndarray) -> list[tuple[int, int]]:
        bw = cls._binarize(gray)
        rows = (bw > 0).sum(axis=1)
        min_ink = max(2, int(0.01 * bw.shape[1]))
        active = rows > min_ink
        spans: list[tuple[int, int]] = []
        start = None
        gap = 0
        max_gap = max(4, int(0.02 * bw.shape[0]))
        for y, flag in enumerate(active):
            if flag:
                if start is None:
                    start = y
                gap = 0
            elif start is not None:
                gap += 1
                if gap > max_gap:
                    spans.append((start, y - gap))
                    start = None
                    gap = 0
        if start is not None:
            spans.append((start, bw.shape[0]))
        return [s for s in spans if s[1] - s[0] >= 8]

    @staticmethod
    def _tighten_vertical(gray: np.ndarray, pad: int = 2) -> np.ndarray:
        bw = BengaliWordOCREngine._binarize(gray)
        rows = np.where((bw > 0).sum(axis=1) > 0)[0]
        if rows.size == 0:
            return gray
        y0 = max(0, int(rows[0]) - pad)
        y1 = min(gray.shape[0], int(rows[-1]) + 1 + pad)
        return gray[y0:y1, :]

    @classmethod
    def _word_gap_threshold(cls, bw: np.ndarray) -> int:
        """Adaptive word-gap threshold from foreground column-run widths.

        Intra-word blobs are typically narrow; word spaces are wider.  Using a
        fraction of the median glyph-run width adapts to the line's scale.
        """
        h, w = bw.shape[:2]
        col = (bw > 0).sum(axis=0)
        ink = col > max(1, int(0.01 * h))
        runs: list[int] = []
        run = 0
        for flag in ink:
            if flag:
                run += 1
            elif run:
                runs.append(run)
                run = 0
        if run:
            runs.append(run)
        if not runs:
            return max(6, int(0.08 * w))
        median_run = float(np.median(runs))
        return max(6, int(round(0.55 * median_run)))

    @classmethod
    def _segment_words(cls, gray: np.ndarray, offset_x: int = 0, offset_y: int = 0) -> list[tuple[list[float], np.ndarray]]:
        bw = cls._binarize(gray)
        h, w = bw.shape[:2]
        col = (bw > 0).sum(axis=0)
        ink = col > max(1, int(0.01 * h))
        threshold = cls._word_gap_threshold(bw)

        spans: list[tuple[int, int]] = []
        start = None
        gap = 0
        for x, flag in enumerate(ink):
            if flag:
                if start is None:
                    start = x
                gap = 0
            elif start is not None:
                gap += 1
                if gap >= threshold:
                    spans.append((start, x - gap + 1))
                    start = None
                    gap = 0
        if start is not None:
            spans.append((start, w))

        word_crops: list[tuple[list[float], np.ndarray]] = []
        for x0, x1 in spans:
            if x1 - x0 < 4:
                continue
            crop = cls._tighten_vertical(gray[:, x0:x1])
            if crop.size == 0:
                continue
            bbox = [
                float(offset_x + x0),
                float(offset_y),
                float(offset_x + x1),
                float(offset_y + gray.shape[0]),
            ]
            word_crops.append((bbox, crop))
        return word_crops

    # ---------------------------------------------------------------- public
    def recognize(self, image_bgr: np.ndarray, mode: str = "auto", **kwargs: Any) -> OCRResult:
        self.load()
        proc = psutil.Process(os.getpid())
        mem_before = proc.memory_info().rss / (1024 * 1024)
        t0 = time.perf_counter()

        gray = image_bgr if image_bgr.ndim == 2 else cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        if gray.dtype != np.uint8:
            gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype("uint8")

        line_preds: list[LinePrediction] = []
        word_texts: list[str] = []

        if mode == "word":
            bw = self._binarize(gray)
            ys = np.where((bw > 0).sum(axis=1) > 0)[0]
            xs = np.where((bw > 0).sum(axis=0) > 0)[0]
            if ys.size and xs.size:
                pad = 2
                y0w, y1w = max(0, int(ys[0]) - pad), min(gray.shape[0], int(ys[-1]) + 1 + pad)
                x0w, x1w = max(0, int(xs[0]) - pad), min(gray.shape[1], int(xs[-1]) + 1 + pad)
                word_img = gray[y0w:y1w, x0w:x1w]
            else:
                word_img = gray
            text, conf = self._recognize_word(word_img)
            h, w = gray.shape[:2]
            if text.strip():
                line_preds.append(
                    LinePrediction(
                        bbox=[0.0, 0.0, float(w), float(h)],
                        text=text,
                        conf=conf,
                        confidence_calibrated=False,
                        lang=detect_script(text),
                    )
                )
                word_texts.append(text)
        else:
            if mode == "line":
                line_spans = [(0, gray.shape[0])]
            else:  # "page" or "auto"
                line_spans = self._segment_lines(gray) or [(0, gray.shape[0])]
            for (ly0, ly1) in line_spans:
                line_img = gray[int(ly0):int(ly1), :]
                for bbox, crop in self._segment_words(line_img, offset_y=int(ly0)):
                    text, conf = self._recognize_word(crop)
                    if not text.strip():
                        continue
                    line_preds.append(
                        LinePrediction(
                            bbox=bbox,
                            text=text,
                            conf=conf,
                            confidence_calibrated=False,
                            lang=detect_script(text),
                        )
                    )
                    word_texts.append(text)

        raw_text = " ".join(word_texts)
        formatted = format_ocr_outputs(raw_text)
        confs = [lp.conf for lp in line_preds if lp.conf is not None]
        mean_conf = round(float(np.mean(confs)), 4) if confs else 0.0
        mem_after = proc.memory_info().rss / (1024 * 1024)
        total_ms = round(1000.0 * (time.perf_counter() - t0), 2)

        return OCRResult(
            engine=self.name,
            model_version=self.model_version,
            language=detect_script(formatted["verbatim"]),
            text_verbatim=formatted["verbatim"],
            text_normalized=formatted["normalized"],
            lines=line_preds,
            handwritten="Yes",
            handwritten_score=None,
            mean_confidence=mean_conf,
            confidence_calibrated=False,
            latency_ms={"total": total_ms},
            memory_mb=round(max(mem_before, mem_after), 2),
            provenance={
                "mode": mode,
                "weights_dir": str(self._saved_model_dir()),
                "charset_size": len(self.charset),
                "blank_index": self.blank_index,
            },
        )

    def recognize_text(self, image_bgr: np.ndarray, mode: str = "auto") -> str:
        return self.recognize(image_bgr, mode=mode).text_verbatim


def _image_loader(path: str | Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return image


if __name__ == "__main__":  # pragma: no cover - manual smoke helper
    import sys

    if len(sys.argv) < 2:
        print("usage: python -m engines.bengali_word_ocr_engine IMAGE [word|line|page]")
        raise SystemExit(2)
    image_path = sys.argv[1]
    ocr_mode = sys.argv[2] if len(sys.argv) > 2 else "auto"
    engine = BengaliWordOCREngine()
    print(json.dumps(engine.health_check(), ensure_ascii=False, indent=2))
    out = engine.recognize(_image_loader(image_path), mode=ocr_mode)
    print(out.text_verbatim)
