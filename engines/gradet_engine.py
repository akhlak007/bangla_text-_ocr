"""GraDeT-HTR secondary local engine and Bengali grapheme tokenizer wrapper."""
from __future__ import annotations

import os
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import psutil
from PIL import Image

from engines.base import BaseOCREngine, LinePrediction, OCRResult
from verification.bengali_text import detect_script, format_ocr_outputs

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GRADET_ROOT = PROJECT_ROOT / "third_party" / "GraDeT-HTR"
DEFAULT_VOCAB_FILE = GRADET_ROOT / "tokenization" / "bn_grapheme_1296_from_bengali.ai.buet.txt"
DEFAULT_WEIGHTS_PATH = PROJECT_ROOT / "models" / "gradet" / "gradet_htr.pth"


def _ensure_gradet_paths() -> None:
    import types

    for p in (str(GRADET_ROOT), str(GRADET_ROOT / "GraDeT_HTR")):
        if p not in sys.path:
            sys.path.insert(0, p)

    # Provide pure-Python shims only when optional native/GitHub packages are absent
    if "marisa_trie" not in sys.modules:
        try:
            import marisa_trie  # type: ignore  # noqa: F401
        except ImportError:
            stub_mt = types.ModuleType("marisa_trie")
            stub_mt.Trie = object  # type: ignore[attr-defined]
            sys.modules["marisa_trie"] = stub_mt

    if "normalizer" not in sys.modules:
        try:
            import normalizer  # type: ignore  # noqa: F401
        except ImportError:
            stub_norm = types.ModuleType("normalizer")
            stub_norm.normalize = lambda text, *a, **kw: unicodedata.normalize("NFKC", str(text))  # type: ignore[attr-defined]
            sys.modules["normalizer"] = stub_norm

    if "transformers.generation.beam_search" not in sys.modules:
        try:
            import transformers.generation.beam_search  # type: ignore  # noqa: F401
        except ImportError:
            stub_bs = types.ModuleType("transformers.generation.beam_search")
            stub_bs.BeamScorer = object  # type: ignore[attr-defined]
            stub_bs.BeamSearchScorer = object  # type: ignore[attr-defined]
            sys.modules["transformers.generation.beam_search"] = stub_bs


def apply_gradet_transformers_compat(model: Any) -> Any:
    """Adapt GraDeT-HTR GPT2Block forward signature/return for transformers >= 5.x without altering state_dict keys."""
    import inspect

    for block in model.transformer.hidden_layers:
        sig = inspect.signature(type(block).forward)
        if "layer_past" not in sig.parameters:
            orig_forward = type(block).forward

            def _compat_forward(
                hidden_states: Any,
                layer_past: Any = None,
                attention_mask: Any = None,
                use_cache: bool = False,
                _blk: Any = block,
                _orig: Any = orig_forward,
                **kw: Any,
            ) -> tuple[Any, Any]:
                out = _orig(
                    _blk,
                    hidden_states,
                    cache=layer_past,
                    attention_mask=attention_mask,
                    use_cache=use_cache,
                    **kw,
                )
                return out if isinstance(out, tuple) else (out, None)

            block.forward = _compat_forward  # type: ignore[method-assign]
    return model


def _fallback_normalize(text: str, mode: str = "NFKC") -> str:
    return unicodedata.normalize(mode, text)


class OfflineBnGraphemizer:
    """Grapheme-based Bengali tokenizer using GraDeT-HTR's 1,296-grapheme vocabulary."""

    def __init__(self, vocab_file: str | Path = DEFAULT_VOCAB_FILE, max_length: int = 128):
        import importlib.util

        trie_path = GRADET_ROOT / "BnGraphemizer" / "trie_tokenizer.py"
        spec = importlib.util.spec_from_file_location("gradet_trie_tokenizer", str(trie_path))
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load TrieTokenizer from {trie_path}")
        trie_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(trie_mod)
        TrieTokenizer = trie_mod.TrieTokenizer

        self.vocab_file = Path(vocab_file)
        if not self.vocab_file.exists():
            raise FileNotFoundError(f"GraDeT grapheme vocab not found: {self.vocab_file}")

        try:
            from normalizer import normalize as buet_norm  # type: ignore

            self._norm_fn = lambda t: buet_norm(
                t, punct_replacement=None, url_replacement=None, emoji_replacement=None, apply_unicode_norm_last=True
            )
            self.normalizer_backend = "csebuetnlp/normalizer"
        except Exception:
            self._norm_fn = lambda t: _fallback_normalize(t, "NFKC")
            self.normalizer_backend = "unicodedata_NFKC"

        with open(self.vocab_file, "r", encoding="utf-8") as f:
            raw_tokens = sorted(set(line.strip() for line in f if line.strip()))

        self.oov_token = "▁"
        self.blank_token = "_"
        self.bos_token = "_"
        self.eos_token = "_"
        self.vocab = [self.oov_token, self.blank_token] + [
            t for t in raw_tokens if t not in (self.oov_token, self.blank_token)
        ]
        self.word2index = {tok: idx for idx, tok in enumerate(self.vocab)}
        self.pad_token_id = self.word2index[self.blank_token]
        self.bos_token_id = self.word2index[self.bos_token]
        self.eos_token_id = self.word2index[self.eos_token]
        self.oov_token_id = self.word2index[self.oov_token]
        self.model_max_length = max_length
        self.tokenizer = TrieTokenizer(self.vocab, separator="")

    def normalize(self, text: str) -> str:
        t = self._norm_fn(unicodedata.normalize("NFKC", text))
        return t.replace("\u200c", "").replace("\u200d", "")

    def tokenize(self, text: str, add_bos: bool = True, add_eos: bool = True) -> dict[str, Any]:
        norm = self.normalize(text)
        tokens = self.tokenizer.tokenize(norm)
        if add_bos:
            tokens = [self.bos_token] + tokens
        if add_eos:
            tokens = tokens + [self.eos_token]
        tokens = tokens[: self.model_max_length]
        ids = [self.word2index.get(t, self.oov_token_id) for t in tokens]
        return {"tokens": tokens, "input_ids": ids, "attention_mask": [1] * len(ids)}

    def decode(self, ids: list[int]) -> str:
        out = []
        for idx in ids:
            if 0 <= idx < len(self.vocab):
                tok = self.vocab[idx]
                if tok not in (self.blank_token, self.bos_token, self.eos_token, self.oov_token):
                    out.append(tok)
        return "".join(out)


class GraDeTHTREngine(BaseOCREngine):
    """Secondary HTR engine wrapping GraDeT-HTR (DTrOCR decoder-only transformer + BnGraphemizer)."""

    name = "gradet"

    def __init__(
        self,
        weights_path: str | Path | None = None,
        vocab_file: str | Path | None = None,
        device: str = "cpu",
        image_size: tuple[int, int] = (32, 128),
        small_config: dict[str, Any] | None = None,
    ):
        self.weights_path = Path(weights_path or DEFAULT_WEIGHTS_PATH)
        self.vocab_file = Path(vocab_file or DEFAULT_VOCAB_FILE)
        self.device = device
        self.image_size = image_size
        self.small_config = small_config
        self._tokenizer: OfflineBnGraphemizer | None = None
        self._model = None
        self._loaded = False

    def get_tokenizer(self) -> OfflineBnGraphemizer:
        if self._tokenizer is None:
            self._tokenizer = OfflineBnGraphemizer(self.vocab_file)
        return self._tokenizer

    def health_check(self) -> dict[str, Any]:
        weights_exists = self.weights_path.exists()
        tok = self.get_tokenizer() if self.vocab_file.exists() else None
        return {
            "engine": self.name,
            "weights_path": str(self.weights_path),
            "weights_available": weights_exists,
            "author_request_required": not weights_exists,
            "author_contact": "mahmudulyeamim@gmail.com",
            "vocab_file": str(self.vocab_file),
            "vocab_exists": self.vocab_file.exists(),
            "vocab_size": len(tok.vocab) if tok else 0,
            "normalizer_backend": tok.normalizer_backend if tok else None,
            "loaded": self._loaded,
            "note": (
                "Pretrained GraDeT-HTR weights require author email approval; "
                "smoke-trained or user-provided checkpoints are supported locally."
                if not weights_exists
                else "Checkpoint available locally."
            ),
        }

    def load(self) -> None:
        if self._loaded:
            return
        if not self.weights_path.exists():
            raise FileNotFoundError(
                f"GraDeT-HTR weights not found at {self.weights_path}. "
                "Pretrained weights require author approval (mahmudulyeamim@gmail.com), "
                "or run training/train_gradet_smoke.py to create a local smoke checkpoint."
            )
        import torch

        _ensure_gradet_paths()
        from GraDeT_HTR.config import DTrOCRConfig  # type: ignore
        from GraDeT_HTR.model import DTrOCRLMHeadModel  # type: ignore

        ckpt = torch.load(str(self.weights_path), map_location="cpu")
        cfg_kwargs = dict(
            vocab_size=1420,
            bn_vocab_file=str(self.vocab_file),
            image_size=self.image_size,
        )
        if isinstance(ckpt, dict) and "config" in ckpt:
            cfg_kwargs.update(ckpt["config"])
        elif self.small_config:
            cfg_kwargs.update(self.small_config)

        cfg = DTrOCRConfig(**cfg_kwargs)
        self._model = apply_gradet_transformers_compat(DTrOCRLMHeadModel(cfg))
        sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        cleaned_sd = {
            (k.replace("_orig_mod.", "", 1) if k.startswith("_orig_mod.") else k): v
            for k, v in sd.items()
        }
        self._model.load_state_dict(cleaned_sd, strict=False)
        self._model.eval().to(self.device)
        self.get_tokenizer()
        self._loaded = True

    def _preprocess_word_image(self, image_bgr: np.ndarray) -> Any:
        import torch

        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB) if image_bgr.ndim == 3 else cv2.cvtColor(
            image_bgr, cv2.COLOR_GRAY2RGB
        )
        pil = Image.fromarray(rgb).resize((self.image_size[1], self.image_size[0]), Image.BILINEAR)
        arr = np.asarray(pil, dtype=np.float32) / 255.0
        # Standard ViT normalization mean=0.5, std=0.5
        arr = (arr - 0.5) / 0.5
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
        return tensor

    def recognize(self, image_bgr: np.ndarray, **kwargs: Any) -> OCRResult:
        import torch

        self.load()
        assert self._model is not None and self._tokenizer is not None

        proc = psutil.Process(os.getpid())
        mem_before = proc.memory_info().rss / (1024 * 1024)
        t0 = time.perf_counter()

        pixel_values = self._preprocess_word_image(image_bgr).to(self.device)
        bos_id = self._tokenizer.bos_token_id
        input_ids = torch.tensor([[bos_id]], dtype=torch.long, device=self.device)
        attn_mask = torch.ones_like(input_ids)

        max_new = int(kwargs.get("max_new_tokens", 24))
        generated = input_ids
        with torch.no_grad():
            for _ in range(max_new):
                out = self._model(
                    pixel_values=pixel_values,
                    input_ids=generated,
                    attention_mask=attn_mask,
                    use_cache=False,
                )
                next_tok = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())
                generated = torch.cat(
                    [generated, torch.tensor([[next_tok]], dtype=torch.long, device=self.device)],
                    dim=-1,
                )
                attn_mask = torch.cat(
                    [attn_mask, torch.ones((1, 1), dtype=torch.long, device=self.device)], dim=-1
                )
                if next_tok == self._tokenizer.eos_token_id and generated.shape[1] > 2:
                    break

        t1 = time.perf_counter()
        mem_after = proc.memory_info().rss / (1024 * 1024)
        text = self._tokenizer.decode(generated[0].tolist()).strip()
        formatted = format_ocr_outputs(text)
        h, w = image_bgr.shape[:2]

        return OCRResult(
            engine=self.name,
            model_version=f"GraDeT-HTR ({self.weights_path.name})",
            language=detect_script(formatted["verbatim"]),
            text_verbatim=formatted["verbatim"],
            text_normalized=formatted["normalized"],
            lines=[
                LinePrediction(
                    bbox=[0.0, 0.0, float(w), float(h)],
                    text=formatted["verbatim"],
                    conf=None,
                    confidence_calibrated=False,
                    lang=detect_script(formatted["verbatim"]),
                )
            ],
            mean_confidence=None,
            confidence_calibrated=False,
            latency_ms={"total": round(1000.0 * (t1 - t0), 2)},
            memory_mb=round(max(mem_before, mem_after), 2),
            provenance={"weights_path": str(self.weights_path)},
        )
