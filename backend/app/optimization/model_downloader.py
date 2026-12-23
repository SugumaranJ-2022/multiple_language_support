from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

from app.core.config import settings
from app.engines.whisper_cpp_engine import WHISPER_CPP_CATALOG

HF_WHISPER_CPP_BASE = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main"


def download_whisper_cpp_model(model_key: str, force: bool = False) -> Path:
    """Download a single quantized multilingual whisper.cpp GGML model on demand."""
    if model_key not in WHISPER_CPP_CATALOG:
        raise ValueError(f"Unsupported whisper.cpp model key '{model_key}'. Choose from: {list(WHISPER_CPP_CATALOG)}")

    meta = WHISPER_CPP_CATALOG[model_key]
    dest = settings.model_cache_path / meta["subdir"] / meta["filename"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1024 * 1024 and not force:
        return dest

    url = f"{HF_WHISPER_CPP_BASE}/{meta['filename']}"
    tmp = dest.with_suffix(".tmp")
    urllib.request.urlretrieve(url, str(tmp))
    tmp.replace(dest)
    return dest


def download_profile_models(profile: str) -> list[Path]:
    """Download only the model(s) required for the selected performance profile."""
    profile_map = {
        "ultra_lite": "tiny-q5_1",
        "lite": "base-q5_1",
        "balanced": "small-q5_1",
    }
    if profile in profile_map:
        return [download_whisper_cpp_model(profile_map[profile])]
    if profile == "high_accuracy":
        from faster_whisper import download_model

        path = Path(download_model("small", output_dir=str(settings.model_cache_path / "whisper-small-int8")))
        return [path]
    raise ValueError(f"Unknown profile '{profile}'. Expected ultra_lite, lite, balanced, or high_accuracy.")


def main() -> None:
    parser = argparse.ArgumentParser(description="On-demand model installer for LinguaVoice AI profiles.")
    parser.add_argument(
        "--profile",
        choices=["ultra_lite", "lite", "balanced", "high_accuracy"],
        help="Install models for a specific performance profile",
    )
    parser.add_argument(
        "--ggml",
        choices=list(WHISPER_CPP_CATALOG.keys()),
        help="Install a specific whisper.cpp GGML model",
    )
    args = parser.parse_args()

    if args.ggml:
        p = download_whisper_cpp_model(args.ggml)
        print(f"Installed {args.ggml} at {p} ({p.stat().st_size / (1024*1024):.2f} MB)")
    elif args.profile:
        paths = download_profile_models(args.profile)
        for p in paths:
            print(f"Installed profile '{args.profile}' asset at {p}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
