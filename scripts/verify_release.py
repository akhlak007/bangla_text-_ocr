"""Run reproducible release checks and write machine/human-readable evidence."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"


def run_check(name: str, command: list[str], cwd: Path = PROJECT_ROOT) -> dict[str, Any]:
    started = time.perf_counter()
    completed = subprocess.run(
        command,
        cwd=str(cwd),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    return {
        "name": name,
        "command": command,
        "cwd": str(cwd),
        "status": "passed" if completed.returncode == 0 else "failed",
        "returncode": completed.returncode,
        "elapsed_sec": round(time.perf_counter() - started, 2),
        "output_tail": completed.stdout[-6000:],
    }


def verify(full: bool = False, benchmark_samples: int = 10) -> dict[str, Any]:
    npm = shutil.which("npm")
    checks = [
        ("python_tests", [sys.executable, "-m", "pytest", "-q"], PROJECT_ROOT),
        ("editable_install", [sys.executable, "-m", "pip", "install", "-e", ".", "--no-deps"], PROJECT_ROOT),
        (
            "wheel_build",
            [sys.executable, "-m", "pip", "wheel", ".", "--no-deps", "--wheel-dir", ".tmp/wheels"],
            PROJECT_ROOT,
        ),
        ("installed_wheel_inference", [sys.executable, "scripts/smoke_installed_wheel.py"], PROJECT_ROOT),
    ]
    if npm:
        checks.append(("frontend_build", [npm, "run", "build"], PROJECT_ROOT / "frontend"))
    else:
        checks.append(("frontend_build", ["npm", "run", "build"], PROJECT_ROOT / "frontend"))

    if full:
        checks.extend(
            [
                (
                    "offline_benchmark",
                    [sys.executable, "scripts/run_benchmarks.py", "--max-per-set", str(benchmark_samples)],
                    PROJECT_ROOT,
                ),
                (
                    "confidence_calibration",
                    [sys.executable, "scripts/calibrate_confidence.py", "--max-samples", "40"],
                    PROJECT_ROOT,
                ),
                (
                    "preprocessing_benchmark",
                    [sys.executable, "scripts/benchmark_preprocessing.py", "--max-samples", "40"],
                    PROJECT_ROOT,
                ),
                (
                    "orus_smoke_training",
                    [
                        sys.executable,
                        "training/train_orus_smoke.py",
                        "--steps",
                        "2",
                        "--eval-every",
                        "2",
                        "--batch-size",
                        "2",
                        "--summary-out",
                        "reports/orus_smoke_summary.json",
                    ],
                    PROJECT_ROOT,
                ),
                (
                    "gradet_smoke_training",
                    [
                        sys.executable,
                        "training/train_gradet_smoke.py",
                        "--steps",
                        "2",
                        "--batch-size",
                        "2",
                        "--summary-out",
                        "reports/gradet_smoke_summary.json",
                    ],
                    PROJECT_ROOT,
                ),
            ]
        )

    results = [run_check(name, command, cwd) for name, command, cwd in checks]
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "full": full,
        "overall_status": "passed" if all(r["status"] == "passed" for r in results) else "failed",
        "checks": results,
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "_full" if full else ""
    json_name = f"release_verification{suffix}.json"
    evidence_name = f"TEST_EVIDENCE{suffix.upper()}.md"
    (REPORTS_DIR / json_name).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# Release Verification Evidence",
        "",
        f"Generated: `{payload['generated_at_utc']}`",
        f"Overall status: **{payload['overall_status']}**",
        "",
        "| Check | Status | Seconds | Command |",
        "|---|---|---:|---|",
    ]
    for result in results:
        command = " ".join(result["command"]).replace("|", "\\|")
        lines.append(
            f"| {result['name']} | {result['status']} | {result['elapsed_sec']} | `{command}` |"
        )
    lines.extend(["", f"Full command output tails are stored in `{json_name}`."])
    (REPORTS_DIR / evidence_name).write_text("\n".join(lines), encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Also run benchmarks, calibration, and smoke training.")
    parser.add_argument("--benchmark-samples", type=int, default=10)
    args = parser.parse_args()
    payload = verify(full=args.full, benchmark_samples=args.benchmark_samples)
    # Windows PowerShell may expose a legacy CP1252 stdout even though captured
    # subprocess output contains Unicode test symbols. ASCII-escaped JSON keeps
    # the CLI reliable without changing the UTF-8 report files.
    print(json.dumps(payload, ensure_ascii=True, indent=2))
    return 0 if payload["overall_status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
