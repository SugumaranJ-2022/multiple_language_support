from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path
from typing import Iterable

ALLOWED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".webm", ".ogg", ".flac", ".aac"}
ALLOWED_AUDIO_MIME_PREFIXES = (
    "audio/",
    "video/webm",
    "application/ogg",
    "application/octet-stream",
)


def sanitize_filename(filename: str | None) -> str:
    """Sanitize a user-provided filename to prevent path traversal or unsafe characters."""
    if not filename:
        return "audio_upload.wav"
    base = Path(filename).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base).strip("._")
    if not cleaned:
        return "audio_upload.wav"
    return cleaned[:120]


def validate_audio_extension(filename: str) -> str:
    """Validate and return the normalized lowercase audio file extension."""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_AUDIO_EXTENSIONS:
        supported = ", ".join(sorted(ALLOWED_AUDIO_EXTENSIONS))
        raise ValueError(f"Unsupported audio format '{ext or 'unknown'}'. Supported formats: {supported}.")
    return ext


def validate_content_type(content_type: str | None) -> None:
    """Validate uploaded MIME content type when provided."""
    if not content_type:
        return
    normalized = content_type.split(";")[0].strip().lower()
    if not any(normalized.startswith(prefix) for prefix in ALLOWED_AUDIO_MIME_PREFIXES):
        raise ValueError(f"Unsupported media type '{normalized}'.")


def create_safe_temp_file(suffix: str = ".wav") -> Path:
    """Create a secure temporary file in the OS temp directory."""
    fd, tmp_path = tempfile.mkstemp(prefix="linguavoice_", suffix=suffix)
    os.close(fd)
    return Path(tmp_path)


def cleanup_temp_files(paths: Iterable[Path | str | None]) -> None:
    """Best-effort removal of temporary files, ignoring missing files."""
    for p in paths:
        if not p:
            continue
        try:
            Path(p).unlink(missing_ok=True)
        except OSError:
            pass
