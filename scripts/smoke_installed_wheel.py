"""Install the built wheel into an isolated target and run real local inference."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    wheels = sorted((PROJECT_ROOT / ".tmp" / "wheels").glob("adaptive_bangla_htr-*.whl"))
    if not wheels:
        raise FileNotFoundError("No built wheel found under .tmp/wheels")

    manifest = (
        PROJECT_ROOT
        / "datasets"
        / "raw"
        / "rupomkhondaker__Bangla_OCR_Hand_writing"
        / "samples.jsonl"
    )
    sample = json.loads(manifest.read_text(encoding="utf-8").splitlines()[0])
    image_path = PROJECT_ROOT / sample["image_path"]

    with tempfile.TemporaryDirectory(prefix="bangla-htr-wheel-") as tmp:
        target = Path(tmp) / "site"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                str(wheels[-1]),
                "--target",
                str(target),
                "--no-deps",
                "--upgrade",
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        probe = """
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from adaptive_bangla_htr import BanglaHTR, RecognitionConfig
import adaptive_bangla_htr
from engines.bengali_word_ocr_engine import BengaliWordOCREngine
r = BanglaHTR().recognize(sys.argv[2], mode='line')
bengali_health = BengaliWordOCREngine(threads=1).health_check()
b = BanglaHTR(RecognitionConfig(local_engine='bengali_word_ocr', threads=1)).recognize(
    sys.argv[2], mode='line'
)
import ocr
target = Path(sys.argv[1]).resolve()
assert Path(adaptive_bangla_htr.__file__).resolve().is_relative_to(target)
assert Path(ocr.__file__).resolve().is_relative_to(target)
assert r['final_text_verbatim'].strip()
assert r['chosen_source'].startswith('local:')
assert bengali_health['vocab_valid'] is True
assert Path(bengali_health['vocab_path']).resolve().is_relative_to(target)
assert b['chosen_source'] == 'local:bengali_word_ocr'
print(json.dumps({
    'package': adaptive_bangla_htr.__file__,
    'orus_runtime': ocr.__file__,
    'source': r['chosen_source'],
    'bengali_word_source': b['chosen_source'],
    'packaged_vocab': bengali_health['vocab_path'],
}))
"""
        env = os.environ.copy()
        env["ORUS_WEIGHTS"] = str(PROJECT_ROOT / "models" / "orus")
        env["BENGALI_WORD_OCR_WEIGHTS_DIR"] = str(
            PROJECT_ROOT
            / "third_party"
            / "bengali_word_ocr"
            / "OCR_v2"
            / "ocr_DenseNet121_GRU"
        )
        env["OFFLINE_MODE"] = "true"
        completed = subprocess.run(
            [sys.executable, "-c", probe, str(target), str(image_path)],
            cwd=tmp,
            env=env,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        print(completed.stdout)
        return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
