# Release Verification Evidence

Generated: `2026-12-13T07:34:11.967678+00:00`
Overall status: **passed**

| Check | Status | Seconds | Command |
|---|---|---:|---|
| python_tests | passed | 49.88 | `E:\chat\.venv\Scripts\python.exe -m pytest -q` |
| editable_install | passed | 43.61 | `E:\chat\.venv\Scripts\python.exe -m pip install -e . --no-deps` |
| wheel_build | passed | 22.89 | `E:\chat\.venv\Scripts\python.exe -m pip wheel . --no-deps --wheel-dir .tmp/wheels` |
| installed_wheel_inference | passed | 26.2 | `E:\chat\.venv\Scripts\python.exe scripts/smoke_installed_wheel.py` |
| frontend_build | passed | 6.38 | `D:\npm.CMD run build` |

Full command output tails are stored in `release_verification.json`.