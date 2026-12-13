"""Disabled legacy entry point: application cloud access is OpenRouter-only."""
from __future__ import annotations

def main() -> int:
    print("NVIDIA direct access is disabled. Use scripts/smoke_openrouter.py instead.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
