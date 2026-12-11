"""Bengali Unicode normalization, grapheme/conjunct analysis, alignment, and verification."""
from __future__ import annotations

import difflib
import re
import unicodedata
from dataclasses import dataclass, asdict
from typing import Any

UNREADABLE_MARKER = "[UNREADABLE]"

_BN_RE = re.compile(r"[\u0980-\u09E5\u09F0-\u09FF]")
_EN_RE = re.compile(r"[A-Za-z]")
_DIGIT_BN_RE = re.compile(r"[\u09E6-\u09EF]")
_DIGIT_LAT_RE = re.compile(r"[0-9]")
_HASANTA = "\u09CD"

# Bengali consonant + optional nukta/hasanta-consonant chains + vowel signs + modifiers
_BN_CONSONANT = r"[\u0995-\u09B9\u09DC\u09DD\u09DF\u09F0\u09F1]"
_BN_SIGN = r"[\u09BC\u09BE-\u09CC\u09D7\u0981-\u0983]"
_BN_AKSHARA_RE = re.compile(
    rf"(?:{_BN_CONSONANT}(?:\u09CD(?:[\u200C\u200D])?{_BN_CONSONANT})*\u09CD?{_BN_SIGN}*|"
    rf"[\u0985-\u0994\u09E0\u09E1]{_BN_SIGN}*|"
    rf"[\u09E6-\u09EF]+|"
    rf"[\u0980-\u09FF])"
)

_SAFE_PUNCT_TRANS = str.maketrans({
    "\u09F7": "।",  # Bengali currency numerator four often confused for danda
    "\u00A0": " ",
    "\u200B": "",
    "−": "-",
    "‐": "-",
    "‑": "-",
})


@dataclass
class AlignmentOp:
    op: str
    a: str
    b: str
    a_start: int
    a_end: int
    b_start: int
    b_end: int


@dataclass
class UncertainSpan:
    line_index: int
    text: str
    reason: str
    confidence: float | None
    cloud_suggestion: str | None = None
    unreadable: bool = False


def normalize_bengali_text(text: str, mode: str = "verbatim") -> str:
    """Normalize Bengali Unicode without altering semantic tokens.

    - mode='verbatim': NFC normalization only (plus line ending standardization).
      Preserves original spacing, punctuation, numbers, and names.
    - mode='normalized': NFC + safe punctuation/danda/whitespace normalization.
      Never rewrites names, numbers, or addresses.
    """
    if not text:
        return ""
    nfc = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    if mode == "verbatim":
        return nfc

    cleaned_lines: list[str] = []
    for raw_line in nfc.split("\n"):
        line = raw_line.translate(_SAFE_PUNCT_TRANS)
        # Remove stray ZWJ/ZWNJ only when not adjacent to hasanta (preserve Khanda Ta / Ya-phala forms)
        line = re.sub(r"(?<!\u09CD)[\u200C\u200D](?!\u09CD)", "", line)
        line = re.sub(r"[ \t]+", " ", line).strip()
        # Collapse space right before Bengali danda or English sentence punctuation
        line = re.sub(r"\s+([।॥,.;:?!])", r"\1", line)
        cleaned_lines.append(line)
    # Collapse >2 consecutive blank lines
    joined = "\n".join(cleaned_lines)
    joined = re.sub(r"\n{3,}", "\n\n", joined).strip()
    return joined


def split_bengali_graphemes(text: str) -> list[str]:
    """Split text into Bengali orthographic grapheme clusters (aksharas) and non-Bengali tokens."""
    if not text:
        return []
    nfc = unicodedata.normalize("NFC", text)
    clusters: list[str] = []
    pos = 0
    n = len(nfc)
    while pos < n:
        ch = nfc[pos]
        if "\u0980" <= ch <= "\u09FF":
            m = _BN_AKSHARA_RE.match(nfc, pos)
            if m:
                clusters.append(m.group(0))
                pos = m.end()
                continue
        clusters.append(ch)
        pos += 1
    return clusters


def extract_bengali_conjuncts(text: str) -> list[str]:
    """Extract Bengali conjunct consonant clusters (containing virama/hasanta U+09CD)."""
    return [g for g in split_bengali_graphemes(text) if _HASANTA in g]


def detect_script(text: str, min_chars: int = 2, min_share: float = 0.05) -> str:
    """Identify script composition: bn, en, bn+en, numeric, or unknown."""
    if not text:
        return "unknown"
    bn_count = len(_BN_RE.findall(text))
    en_count = len(_EN_RE.findall(text))
    total_alpha = bn_count + en_count
    if total_alpha == 0:
        if _DIGIT_BN_RE.search(text) or _DIGIT_LAT_RE.search(text):
            return "numeric"
        return "unknown"
    has_bn = bn_count >= min_chars and (bn_count / total_alpha) >= min_share
    has_en = en_count >= min_chars and (en_count / total_alpha) >= min_share
    if has_bn and has_en:
        return "bn+en"
    return "bn" if bn_count >= en_count else "en"


def _levenshtein_seq(a: list[Any], b: list[Any]) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def compute_cer(reference: str, hypothesis: str) -> float:
    """Character Error Rate over NFC-normalized strings."""
    ref = normalize_bengali_text(reference, mode="normalized")
    hyp = normalize_bengali_text(hypothesis, mode="normalized")
    if not ref:
        return 0.0 if not hyp else 1.0
    return _levenshtein_seq(list(ref), list(hyp)) / len(ref)


def compute_wer(reference: str, hypothesis: str) -> float:
    """Word Error Rate over whitespace-tokenized normalized strings."""
    ref_words = normalize_bengali_text(reference, mode="normalized").split()
    hyp_words = normalize_bengali_text(hypothesis, mode="normalized").split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    return _levenshtein_seq(ref_words, hyp_words) / len(ref_words)


def compute_grapheme_error_rate(reference: str, hypothesis: str) -> float:
    """Grapheme-level Error Rate over Bengali akshara clusters."""
    ref_g = split_bengali_graphemes(normalize_bengali_text(reference, mode="normalized"))
    hyp_g = split_bengali_graphemes(normalize_bengali_text(hypothesis, mode="normalized"))
    if not ref_g:
        return 0.0 if not hyp_g else 1.0
    return _levenshtein_seq(ref_g, hyp_g) / len(ref_g)


def compute_conjunct_metrics(reference: str, hypothesis: str) -> dict[str, float | int]:
    """Measure conjunct character preservation/errors between reference and hypothesis."""
    ref_conj = extract_bengali_conjuncts(reference)
    hyp_conj = extract_bengali_conjuncts(hypothesis)
    if not ref_conj:
        return {
            "ref_conjuncts": 0,
            "hyp_conjuncts": len(hyp_conj),
            "conjunct_errors": len(hyp_conj),
            "conjunct_error_rate": 0.0 if not hyp_conj else 1.0,
        }
    dist = _levenshtein_seq(ref_conj, hyp_conj)
    return {
        "ref_conjuncts": len(ref_conj),
        "hyp_conjuncts": len(hyp_conj),
        "conjunct_errors": dist,
        "conjunct_error_rate": dist / len(ref_conj),
    }


def exact_match(reference: str, hypothesis: str) -> bool:
    return normalize_bengali_text(reference, mode="normalized") == normalize_bengali_text(
        hypothesis, mode="normalized"
    )


def compute_metrics(reference: str, hypothesis: str) -> dict[str, Any]:
    """Compute complete OCR evaluation metrics for a single prediction."""
    cer = compute_cer(reference, hypothesis)
    wer = compute_wer(reference, hypothesis)
    ger = compute_grapheme_error_rate(reference, hypothesis)
    conj = compute_conjunct_metrics(reference, hypothesis)
    return {
        "cer": round(cer, 6),
        "wer": round(wer, 6),
        "grapheme_error_rate": round(ger, 6),
        "exact_match": exact_match(reference, hypothesis),
        **conj,
    }


def align_characters(a: str, b: str) -> list[dict[str, Any]]:
    """Character-level diff alignment between two transcriptions."""
    sm = difflib.SequenceMatcher(None, list(a), list(b))
    ops = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        ops.append(
            asdict(
                AlignmentOp(
                    op=tag,
                    a="".join(a[i1:i2]),
                    b="".join(b[j1:j2]),
                    a_start=i1,
                    a_end=i2,
                    b_start=j1,
                    b_end=j2,
                )
            )
        )
    return ops


def align_words(a: str, b: str) -> list[dict[str, Any]]:
    """Word-level alignment between local and cloud/reference texts."""
    aw = a.split()
    bw = b.split()
    sm = difflib.SequenceMatcher(None, aw, bw)
    ops = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        ops.append(
            {
                "op": tag,
                "local": " ".join(aw[i1:i2]),
                "other": " ".join(bw[j1:j2]),
                "local_range": [i1, i2],
                "other_range": [j1, j2],
            }
        )
    return ops


def is_garbled_or_unrecognized(text: str) -> bool:
    """Detect replacement chars, empty tokens, or excessive isolated symbols."""
    if not text or not text.strip():
        return True
    if "\ufffd" in text or "□" in text:
        return True
    stripped = text.strip()
    valid_chars = len(_BN_RE.findall(stripped)) + len(_EN_RE.findall(stripped)) + len(
        _DIGIT_BN_RE.findall(stripped)
    ) + len(_DIGIT_LAT_RE.findall(stripped))
    if len(stripped) >= 3 and valid_chars == 0:
        return True
    return False


def highlight_uncertain_spans(
    lines: list[dict[str, Any]],
    cloud_text: str | None = None,
    conf_threshold: float = 0.80,
    unreadable_threshold: float = 0.40,
) -> dict[str, Any]:
    """Identify uncertain lines/words and mark genuinely unreadable segments."""
    uncertain_spans: list[dict[str, Any]] = []
    word_diffs: list[dict[str, Any]] = []
    processed_lines: list[dict[str, Any]] = []

    local_full = "\n".join(line.get("text", "") for line in lines).strip()
    if cloud_text:
        for op in align_words(local_full, cloud_text):
            if op["op"] != "equal":
                word_diffs.append(op)

    cloud_lines = [c.strip() for c in cloud_text.splitlines() if c.strip()] if cloud_text else []

    for idx, line in enumerate(lines):
        txt = line.get("text", "")
        conf = line.get("conf")
        reasons: list[str] = []
        unreadable = False

        if conf is not None and conf < unreadable_threshold and is_garbled_or_unrecognized(txt):
            unreadable = True
            reasons.append(f"very_low_confidence({conf:.2f})_and_garbled")
        elif conf is not None and conf < conf_threshold:
            reasons.append(f"low_confidence({conf:.2f})")

        if is_garbled_or_unrecognized(txt):
            reasons.append("unrecognized_characters")
            if conf is None or conf < unreadable_threshold:
                unreadable = True

        cloud_hint = cloud_lines[idx] if idx < len(cloud_lines) else None
        if cloud_hint and txt and compute_cer(txt, cloud_hint) > 0.30:
            reasons.append("cloud_disagreement")

        entry = dict(line)
        entry["uncertain"] = bool(reasons)
        entry["unreadable"] = unreadable
        entry["uncertainty_reasons"] = reasons
        entry["display_text"] = UNREADABLE_MARKER if unreadable else txt
        processed_lines.append(entry)

        if reasons:
            uncertain_spans.append(
                asdict(
                    UncertainSpan(
                        line_index=idx,
                        text=txt,
                        reason="; ".join(reasons),
                        confidence=conf,
                        cloud_suggestion=cloud_hint,
                        unreadable=unreadable,
                    )
                )
            )

    return {
        "lines": processed_lines,
        "uncertain_spans": uncertain_spans,
        "word_diffs": word_diffs,
        "needs_review": len(uncertain_spans) > 0,
    }


def format_ocr_outputs(raw_text: str) -> dict[str, str]:
    """Return both verbatim and normalized text representations."""
    return {
        "verbatim": normalize_bengali_text(raw_text, mode="verbatim"),
        "normalized": normalize_bengali_text(raw_text, mode="normalized"),
    }
