"""Download publicly licensed local OCR weights into models/orus/ for offline inference and fine-tuning."""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ORUS_DIR = PROJECT_ROOT / "models" / "orus"

# Keep Hugging Face cache inside workspace E: drive instead of C:
os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / ".cache" / "huggingface"))
load_dotenv(PROJECT_ROOT / ".env")


def download_orus_and_indra(target_dir: Path = ORUS_DIR, include_ckpt: bool = True) -> dict[str, object]:
    from huggingface_hub import HfApi, hf_hub_download

    target_dir.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN") or None
    api = HfApi(token=token)

    v1_repo = "orus-research/Orus-OCR-V1.0"
    v0_repo = "mhabrar/Orus-OCR-V0"
    active_repo = v1_repo
    v1_error = None

    try:
        orus_files = api.list_repo_files(v1_repo)
    except Exception as exc:
        v1_error = (
            f"{type(exc).__name__}: unable to access {v1_repo}; "
            "configure HF_TOKEN if access has been granted"
        )
        active_repo = v0_repo
        orus_files = api.list_repo_files(v0_repo)

    wanted = [
        "orus_rec.onnx",
        "orus_lm.npz",
        "orus_lex.txt.gz",
        "orus_pic.onnx",
        "orus_hand.onnx",
        "orus_hand.json",
        "v2_teff.onnx",
        "v2_teff.json",
        "det.onnx",
        "LICENSE",
        "README.md",
    ]
    if include_ckpt and "orus_rec.pt" in orus_files:
        wanted.append("orus_rec.pt")

    downloaded_orus: list[str] = []
    for fname in wanted:
        if fname in orus_files:
            cached_path = Path(hf_hub_download(repo_id=active_repo, filename=fname, token=token))
            dest = target_dir / Path(fname).name
            shutil.copy2(cached_path, dest)
            downloaded_orus.append(dest.name)

    # Alias v2_teff.{onnx,json} -> orus_hand.{onnx,json} when using V0 artifacts
    if (target_dir / "v2_teff.onnx").exists() and not (target_dir / "orus_hand.onnx").exists():
        shutil.copy2(target_dir / "v2_teff.onnx", target_dir / "orus_hand.onnx")
    if (target_dir / "v2_teff.json").exists() and not (target_dir / "orus_hand.json").exists():
        shutil.copy2(target_dir / "v2_teff.json", target_dir / "orus_hand.json")

    indra_repo = "datalab-to/indra-ocr"
    indra_files = api.list_repo_files(indra_repo)
    wanted_indra = ["det.onnx", "meta.json", "rec_hw.onnx", "lm.npz", "LICENSE"]
    downloaded_indra: list[str] = []
    for fname in wanted_indra:
        if fname in indra_files:
            cached_path = Path(hf_hub_download(repo_id=indra_repo, filename=fname, token=token))
            dest = target_dir / (f"indra_{Path(fname).name}" if fname == "LICENSE" else Path(fname).name)
            shutil.copy2(cached_path, dest)
            downloaded_indra.append(dest.name)

    # Also seed indra_ocr's default model_dir cache if needed
    try:
        from indra_ocr import model_dir

        indra_default = Path(model_dir(None))
        indra_default.mkdir(parents=True, exist_ok=True)
        for fname in ("det.onnx", "meta.json"):
            src = target_dir / fname
            dst = indra_default / fname
            if src.exists() and not dst.exists():
                shutil.copy2(src, dst)
    except Exception:
        pass

    manifest = {
        "requested_v1_repo": v1_repo,
        "v1_access_error": v1_error,
        "active_orus_repo": active_repo,
        "active_orus_version": "Orus-OCR-1.0-alpha" if active_repo == v1_repo else "Orus-OCR-0.1-alpha",
        "orus_repo_files": orus_files,
        "downloaded_orus": downloaded_orus,
        "indra_repo": indra_repo,
        "downloaded_indra": downloaded_indra,
        "target_dir": str(target_dir),
    }
    (target_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-pt", action="store_true", help="Skip downloading PyTorch fine-tuning checkpoint orus_rec.pt")
    args = ap.parse_args()
    info = download_orus_and_indra(include_ckpt=not args.no_pt)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
