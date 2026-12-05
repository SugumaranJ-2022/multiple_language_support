from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Literal

from docx import Document
from reportlab.lib.pagesizes import letter
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

from app.schemas.api_schemas import HistorySessionResponse

ExportFormat = Literal["txt", "json", "srt", "vtt", "pdf", "docx"]
ExportScope = Literal["english", "source", "both"]

_PDF_UNICODE_FONT_REGISTERED: str | None = None


def _get_pdf_font_name() -> str:
    """Register a system Unicode font supporting Tamil, Telugu, Malayalam, Devanagari, and Latin."""
    global _PDF_UNICODE_FONT_REGISTERED
    if _PDF_UNICODE_FONT_REGISTERED is not None:
        return _PDF_UNICODE_FONT_REGISTERED

    candidates = [
        ("NirmalaUI", Path("C:/Windows/Fonts/Nirmala.ttf")),
        ("NirmalaUIS", Path("C:/Windows/Fonts/NirmalaS.ttf")),
        ("DejaVuSans", Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")),
        ("FreeSans", Path("/usr/share/fonts/truetype/freefont/FreeSans.ttf")),
    ]
    for font_name, font_path in candidates:
        if font_path.exists():
            try:
                pdfmetrics.registerFont(TTFont(font_name, str(font_path)))
                _PDF_UNICODE_FONT_REGISTERED = font_name
                return font_name
            except Exception:
                continue

    _PDF_UNICODE_FONT_REGISTERED = "Helvetica"
    return "Helvetica"


def _format_timestamp_srt(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    hrs, rem = divmod(ms_total, 3600000)
    mins, rem = divmod(rem, 60000)
    secs, ms = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def _format_timestamp_vtt(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    hrs, rem = divmod(ms_total, 3600000)
    mins, rem = divmod(rem, 60000)
    secs, ms = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d}.{ms:03d}"


def export_session(
    session: HistorySessionResponse,
    fmt: ExportFormat,
    scope: ExportScope = "english",
) -> tuple[bytes, str, str]:
    """Export a translation session to the requested format and scope: returns (bytes, media_type, extension)."""
    active_source = (
        session.edited_source_text
        if session.edited_source_text is not None and session.edited_source_text.strip() != ""
        else session.original_source_text
    )
    active_english = (
        session.edited_english_text
        if session.edited_english_text is not None and session.edited_english_text.strip() != ""
        else session.original_english_text
    )

    if scope == "source":
        combined_text = active_source
    elif scope == "both":
        combined_text = (
            f"=== Live Transcription (Original Language) ===\n{active_source}\n\n"
            f"=== English Translation ===\n{active_english}"
        )
    else:
        combined_text = active_english

    if fmt == "txt":
        return combined_text.encode("utf-8"), "text/plain; charset=utf-8", "txt"

    if fmt == "json":
        payload = {
            "id": session.id,
            "title": session.title,
            "scope": scope,
            "output_language": "en",
            "detected_languages": session.detected_languages,
            "original_transcription": active_source if scope in ("source", "both") else None,
            "english_translation": active_english if scope in ("english", "both") else None,
            "model_name": session.model_name,
            "model_device": session.model_device,
            "audio_duration_seconds": session.audio_duration_seconds,
            "created_at": session.created_at.isoformat(),
            "segments": [s.model_dump() for s in session.segments],
        }
        return json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8"), "application/json", "json"

    if fmt == "srt":
        lines: list[str] = []
        for idx, seg in enumerate(session.segments, start=1):
            lines.append(str(idx))
            lines.append(f"{_format_timestamp_srt(seg.start_time)} --> {_format_timestamp_srt(seg.end_time)}")
            if scope == "source":
                lines.append(seg.original_text or seg.english_text)
            elif scope == "both" and seg.original_text:
                lines.append(f"{seg.original_text}\n{seg.english_text}")
            else:
                lines.append(seg.english_text)
            lines.append("")
        if not lines:
            lines = ["1", "00:00:00,000 --> 00:00:05,000", combined_text, ""]
        return "\n".join(lines).encode("utf-8"), "application/x-subrip", "srt"

    if fmt == "vtt":
        lines = ["WEBVTT", ""]
        for seg in session.segments:
            lines.append(f"{_format_timestamp_vtt(seg.start_time)} --> {_format_timestamp_vtt(seg.end_time)}")
            if scope == "source":
                lines.append(seg.original_text or seg.english_text)
            elif scope == "both" and seg.original_text:
                lines.append(f"{seg.original_text}\n{seg.english_text}")
            else:
                lines.append(seg.english_text)
            lines.append("")
        if len(lines) == 2:
            lines.extend(["00:00:00.000 --> 00:00:05.000", combined_text, ""])
        return "\n".join(lines).encode("utf-8"), "text/vtt; charset=utf-8", "vtt"

    if fmt == "docx":
        doc = Document()
        doc.add_heading(session.title, level=1)
        doc.add_paragraph(
            f"Model: {session.model_name} ({session.model_device}) | "
            f"Detected Languages: {', '.join(session.detected_languages) or 'auto'}"
        )
        if scope in ("source", "both") and active_source:
            doc.add_heading("Live Transcription (Original Language)", level=2)
            doc.add_paragraph(active_source)
        if scope in ("english", "both") and active_english:
            doc.add_heading("English Translation", level=2)
            doc.add_paragraph(active_english)
        buf = io.BytesIO()
        doc.save(buf)
        return (
            buf.getvalue(),
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "docx",
        )

    if fmt == "pdf":
        buf = io.BytesIO()
        c = canvas.Canvas(buf, pagesize=letter)
        _width, height = letter
        font_name = _get_pdf_font_name()
        y = height - 50
        c.setFont(font_name, 14)
        c.drawString(50, y, session.title[:80])
        y -= 24
        c.setFont(font_name, 10)
        c.drawString(
            50,
            y,
            f"Model: {session.model_name} | Languages: {', '.join(session.detected_languages) or 'auto'} | Scope: {scope}",
        )
        y -= 28
        c.setFont(font_name, 11)
        for paragraph in combined_text.splitlines() or [combined_text]:
            words = paragraph.split()
            if not words:
                y -= 10
                continue
            line = ""
            for w in words:
                candidate = f"{line} {w}".strip()
                if len(candidate) > 80:
                    c.drawString(50, y, line)
                    y -= 16
                    line = w
                    if y < 60:
                        c.showPage()
                        c.setFont(font_name, 11)
                        y = height - 50
                else:
                    line = candidate
            if line:
                c.drawString(50, y, line)
                y -= 18
                if y < 60:
                    c.showPage()
                    c.setFont(font_name, 11)
                    y = height - 50
        c.save()
        return buf.getvalue(), "application/pdf", "pdf"

    raise ValueError(f"Unsupported export format: {fmt}")
