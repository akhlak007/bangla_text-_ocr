"""Tests for Bengali Unicode verification, grapheme/conjunct analysis, and image preprocessing."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from preprocessing.pipeline import PreprocessConfig, Preprocessor, load_image_preserving_original
from verification.bengali_text import (
    UNREADABLE_MARKER,
    align_characters,
    align_words,
    compute_cer,
    compute_conjunct_metrics,
    compute_grapheme_error_rate,
    compute_wer,
    detect_script,
    extract_bengali_conjuncts,
    format_ocr_outputs,
    highlight_uncertain_spans,
    normalize_bengali_text,
    split_bengali_graphemes,
)


def test_unicode_modes_preserve_names_and_numbers():
    # Decomposed Bengali vowel sign 'ো' (\u09c7\u09be) -> NFC '\u09cb' + mixed English/digits/danda
    raw = "রহিম গ\u09c7\u09beপাল ১২৩৪ এবং Dhaka-1207  ।"
    out = format_ocr_outputs(raw)
    assert "\u09cb" in out["verbatim"]  # NFC composed vowel sign
    assert "১২৩৪" in out["verbatim"]
    assert "Dhaka-1207" in out["verbatim"]
    assert "১২৩৪" in out["normalized"]
    assert "Dhaka-1207" in out["normalized"]
    assert out["normalized"].endswith("।")
    # Normalized mode collapses space before danda without altering digits/names
    assert "  ।" not in out["normalized"]


def test_grapheme_and_conjunct_splitting():
    text = "ক্ষমা, বিজ্ঞান ও রবীন্দ্রনাথ"
    clusters = split_bengali_graphemes(text)
    conjuncts = extract_bengali_conjuncts(text)
    assert len(conjuncts) >= 3  # ক্ষ, জ্ঞ, ন্দ্র
    assert compute_cer(text, text) == 0.0
    assert compute_wer(text, text) == 0.0
    assert compute_grapheme_error_rate(text, text) == 0.0
    cm = compute_conjunct_metrics(text, "কমা, বিজ্ঞান ও রবীন্দ্রনাথ")
    assert cm["ref_conjuncts"] >= 3
    assert cm["conjunct_errors"] >= 1


def test_script_detection_and_alignments():
    assert detect_script("আমি বাংলায় লিখি") == "bn"
    assert detect_script("Hello Handwritten World") == "en"
    assert detect_script("আমি Python এবং বাংলা লিখি") == "bn+en"
    assert detect_script("১২৩৪৫") == "numeric"
    assert len(align_words("আমি ভাত খাই", "আমি রুটি খাই")) >= 2
    assert len(align_characters("কথা", "কথা")) == 1


def test_uncertain_spans_and_unreadable_marker():
    lines = [
        {"text": "স্বাভাবিক লেখা", "conf": 0.94, "bbox": [0, 0, 100, 20]},
        {"text": "???", "conf": 0.25, "bbox": [0, 30, 100, 50]},
    ]
    res = highlight_uncertain_spans(lines, conf_threshold=0.80, unreadable_threshold=0.40)
    assert res["needs_review"] is True
    assert res["lines"][0]["uncertain"] is False
    assert res["lines"][1]["unreadable"] is True
    assert res["lines"][1]["display_text"] == UNREADABLE_MARKER


def test_corrupt_image_handling():
    with pytest.raises(ValueError):
        load_image_preserving_original(b"not-an-image-bytes-12345")
    with pytest.raises(FileNotFoundError):
        load_image_preserving_original("nonexistent_file_xyz.png")


def test_preprocessor_preserves_original_and_runs_presets():
    canvas = np.full((200, 400, 3), 245, dtype=np.uint8)
    cv2.putText(canvas, "Test Line 123", (30, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)
    for preset in ("raw", "safe_hybrid", "scan_enhance", "photo_cleanup", "aggressive_binary"):
        prep = Preprocessor(PreprocessConfig.from_preset(preset)).process(canvas)
        assert prep.original_bgr.shape == canvas.shape
        assert np.array_equal(prep.original_bgr, canvas)
        assert prep.processed_bgr.shape[0] > 0
        assert "quality_score" in prep.quality
