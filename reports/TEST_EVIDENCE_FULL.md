# Release Verification Evidence

Generated: `2026-12-11T10:29:22.629593+00:00`
Overall status: **passed**

| Check | Status | Seconds | Command |
|---|---|---:|---|
| python_tests | passed | 21.79 | `E:\chat\.venv\Scripts\python.exe -m pytest -q` |
| editable_install | passed | 12.11 | `E:\chat\.venv\Scripts\python.exe -m pip install -e . --no-deps` |
| wheel_build | passed | 9.25 | `E:\chat\.venv\Scripts\python.exe -m pip wheel . --no-deps --wheel-dir .tmp/wheels` |
| installed_wheel_inference | passed | 4.07 | `E:\chat\.venv\Scripts\python.exe scripts/smoke_installed_wheel.py` |
| frontend_build | passed | 4.81 | `D:\npm.CMD run build` |
| offline_benchmark | passed | 15.66 | `E:\chat\.venv\Scripts\python.exe scripts/run_benchmarks.py --max-per-set 10` |
| confidence_calibration | passed | 12.06 | `E:\chat\.venv\Scripts\python.exe scripts/calibrate_confidence.py --max-samples 40` |
| preprocessing_benchmark | passed | 9.54 | `E:\chat\.venv\Scripts\python.exe scripts/benchmark_preprocessing.py --max-samples 40` |
| orus_smoke_training | passed | 9.81 | `E:\chat\.venv\Scripts\python.exe training/train_orus_smoke.py --steps 2 --eval-every 2 --batch-size 2 --summary-out reports/orus_smoke_summary.json` |
| gradet_smoke_training | passed | 13.55 | `E:\chat\.venv\Scripts\python.exe training/train_gradet_smoke.py --steps 2 --batch-size 2 --summary-out reports/gradet_smoke_summary.json` |

Full command output tails are stored in `release_verification_full.json`.