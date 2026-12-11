# Release Verification Evidence

Generated: `2026-12-11T10:08:12.248252+00:00`
Overall status: **passed**

| Check | Status | Seconds | Command |
|---|---|---:|---|
| python_tests | passed | 28.32 | `E:\chat\.venv\Scripts\python.exe -m pytest -q` |
| editable_install | passed | 14.91 | `E:\chat\.venv\Scripts\python.exe -m pip install -e . --no-deps` |
| wheel_build | passed | 12.07 | `E:\chat\.venv\Scripts\python.exe -m pip wheel . --no-deps --wheel-dir .tmp/wheels` |
| frontend_build | passed | 6.45 | `D:\npm.CMD run build` |

Full command output tails are stored in `release_verification.json`.