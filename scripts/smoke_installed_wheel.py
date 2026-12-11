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
from adaptive_bangla_htr import BanglaHTR
import adaptive_bangla_htr
r = BanglaHTR().recognize(sys.argv[2], mode='line')
import ocr
target = Path(sys.argv[1]).resolve()
assert Path(adaptive_bangla_htr.__file__).resolve().is_relative_to(target)
assert Path(ocr.__file__).resolve().is_relative_to(target)
assert r['final_text_verbatim'].strip()
assert r['chosen_source'].startswith('local:')
print(json.dumps({'package': adaptive_bangla_htr.__file__, 'orus_runtime': ocr.__file__, 'source': r['chosen_source']}))
"""
        env = os.environ.copy()
        env["ORUS_WEIGHTS"] = str(PROJECT_ROOT / "models" / "orus")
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
