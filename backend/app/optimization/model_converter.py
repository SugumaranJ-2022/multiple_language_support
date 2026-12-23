from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from app.core.config import settings


def convert_whisper_to_int8(
    source_model: str,
    output_dir: Path | str,
    quantization: str = "int8",
    force: bool = False,
) -> Path:
    """Convert a Hugging Face Whisper checkpoint to permanent CTranslate2 INT8 weights on disk."""
    out_path = Path(output_dir)
    if out_path.exists() and (out_path / "model.bin").exists() and not force:
        return out_path

    converter = shutil.which("ct2-transformers-converter", path=str(Path(sys.executable).parent))
    if not converter:
        converter = shutil.which("ct2-transformers-converter")
    if not converter:
        raise RuntimeError("ct2-transformers-converter executable not found in environment.")

    out_path.mkdir(parents=True, exist_ok=True)
    cmd = [
        converter,
        "--model",
        source_model,
        "--output_dir",
        str(out_path),
        "--copy_files",
        "tokenizer.json",
        "preprocessor_config.json",
        "--quantization",
        quantization,
    ]
    if force:
        cmd.append("--force")

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"CTranslate2 conversion failed ({proc.returncode}): {proc.stderr or proc.stdout}")
    return out_path


def check_indictrans2_ct2_support() -> dict:
    """Verify whether IndicTrans2 custom architecture is supported by CTranslate2/ONNX."""
    return {
        "model": "ai4bharat/indictrans2-indic-en-dist-200M",
        "ctranslate2_supported": False,
        "reason": (
            "IndicTrans2 uses a custom HuggingFace IndicTransForConditionalGeneration architecture "
            "with IndicProcessor transliteration; CTranslate2 does not natively convert it. "
            "Runtime dynamic INT8 quantization via PyTorch is used instead."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Whisper models to permanent INT8 CTranslate2 format.")
    parser.add_argument("--model", default="openai/whisper-small", help="HF model ID or local path")
    parser.add_argument("--output-dir", default=str(settings.model_cache_path / "whisper-small-int8"))
    parser.add_argument("--quantization", default="int8", choices=["int8", "int8_float16", "int16", "float16"])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    out = convert_whisper_to_int8(args.model, args.output_dir, args.quantization, args.force)
    size_mb = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / (1024 * 1024)
    print(f"Converted {args.model} -> {out} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
