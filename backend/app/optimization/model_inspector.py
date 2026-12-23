from __future__ import annotations

from pathlib import Path
from app.core.config import settings


def _dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / (1024.0 * 1024.0), 2)


def inspect_installed_models() -> dict:
    """Report actual on-disk model sizes, duplicate caches, and active vs total storage."""
    root_models = settings.model_cache_path
    repo_root = Path(__file__).resolve().parents[3]
    backend_models = repo_root / "backend" / "models"

    entries: list[dict] = []
    duplicate_savings_mb = 0.0

    if root_models.exists():
        for d in sorted(root_models.iterdir()):
            if not d.is_dir() or d.name.startswith("."):
                continue
            size_mb = _dir_size_mb(d)
            fmt = "ggml" if "q5" in d.name or "q4" in d.name or "q8" in d.name else (
                "ctranslate2-int8" if d.name.endswith("-int8") else (
                    "ctranslate2" if "faster-whisper" in d.name else "transformers"
                )
            )
            entries.append({
                "name": d.name,
                "location": str(d),
                "format": fmt,
                "size_mb": size_mb,
            })

            # Detect internal duplicate weights (both safetensors and pytorch_model.bin)
            st_files = list(d.rglob("*.safetensors"))
            pt_files = list(d.rglob("pytorch_model.bin"))
            if st_files and pt_files:
                duplicate_savings_mb += sum(p.stat().st_size for p in pt_files) / (1024.0 * 1024.0)

    backend_models_mb = _dir_size_mb(backend_models) if backend_models.exists() and backend_models != root_models else 0.0
    duplicate_savings_mb += backend_models_mb

    return {
        "model_cache_dir": str(root_models),
        "installed_models": entries,
        "total_models_dir_mb": _dir_size_mb(root_models),
        "backend_duplicate_dir_mb": round(backend_models_mb, 2),
        "estimated_removable_duplicate_mb": round(duplicate_savings_mb, 2),
    }


def verify_model_integrity() -> dict:
    """Verify core offline INT8 weights and tokenizers exist and are non-empty."""
    root = settings.model_cache_path
    checks = {
        "whisper-small-int8": (root / "whisper-small-int8" / "model.bin", root / "whisper-small-int8" / "tokenizer.json"),
        "whisper-base-int8": (root / "whisper-base-int8" / "model.bin", root / "whisper-base-int8" / "tokenizer.json"),
        "whisper-tiny-int8": (root / "whisper-tiny-int8" / "model.bin", root / "whisper-tiny-int8" / "tokenizer.json"),
        "nllb-200-int8": (root / "nllb-200-int8" / "model.bin", root / "nllb-200-int8" / "tokenizer.json"),
    }
    report = {}
    all_ok = True
    for name, (weight_path, tok_path) in checks.items():
        weight_ok = weight_path.exists() and weight_path.is_file() and weight_path.stat().st_size > 1024 * 1024
        tok_ok = tok_path.exists() and tok_path.is_file() and tok_path.stat().st_size > 100 * 1024
        ok = weight_ok and tok_ok
        size_mb = round(weight_path.stat().st_size / (1024.0 * 1024.0), 2) if weight_ok else 0.0
        report[name] = {
            "ok": ok,
            "weight_ok": weight_ok,
            "tokenizer_ok": tok_ok,
            "size_mb": size_mb,
            "path": str(weight_path),
            "tokenizer_path": str(tok_path),
        }
        if not ok:
            all_ok = False
    return {"all_ok": all_ok, "models": report}
