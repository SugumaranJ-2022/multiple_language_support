from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import Response
from sqlalchemy.orm import Session

from app.core.security import sanitize_filename
from app.database.session import get_db
from app.repositories import translation_repo
from app.schemas.api_schemas import (
    HistoryCreateRequest,
    HistoryListResponse,
    HistorySessionResponse,
    HistoryUpdateRequest,
)
from app.services.export_service import ExportFormat, ExportScope, export_session

router = APIRouter(prefix="/api", tags=["history"])


@router.get("/history", response_model=HistoryListResponse)
async def list_history(
    search: str | None = Query(default=None),
    language: str | None = Query(default=None),
    model: str | None = Query(default=None),
    date_from: datetime | None = Query(default=None),
    date_to: datetime | None = Query(default=None),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> HistoryListResponse:
    items, total = translation_repo.list_sessions(
        db=db,
        search=search,
        language=language,
        model=model,
        date_from=date_from,
        date_to=date_to,
        limit=limit,
        offset=offset,
    )
    return HistoryListResponse(items=items, total=total, limit=limit, offset=offset)


@router.post("/history", response_model=HistorySessionResponse, status_code=201)
async def save_history(
    payload: HistoryCreateRequest,
    db: Session = Depends(get_db),
) -> HistorySessionResponse:
    return translation_repo.create_session(db, payload)


@router.get("/history/{session_id}", response_model=HistorySessionResponse)
async def get_history_session(session_id: str, db: Session = Depends(get_db)) -> HistorySessionResponse:
    session = translation_repo.get_session(db, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Translation session not found.")
    return session


@router.patch("/history/{session_id}", response_model=HistorySessionResponse)
async def update_history_session(
    session_id: str,
    payload: HistoryUpdateRequest,
    db: Session = Depends(get_db),
) -> HistorySessionResponse:
    updated = translation_repo.update_session(db, session_id, payload)
    if not updated:
        raise HTTPException(status_code=404, detail="Translation session not found.")
    return updated


@router.delete("/history/{session_id}")
async def delete_history_session(session_id: str, db: Session = Depends(get_db)) -> dict:
    deleted = translation_repo.delete_session(db, session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Translation session not found.")
    return {"deleted": True, "id": session_id}


@router.delete("/history")
async def clear_history(
    confirm: bool = Query(default=False),
    db: Session = Depends(get_db),
) -> dict:
    if not confirm:
        raise HTTPException(
            status_code=400,
            detail="Confirmation required. Pass '?confirm=true' to clear all translation history.",
        )
    count = translation_repo.clear_all_sessions(db)
    return {"cleared": True, "deleted_count": count}


@router.get("/export/{session_id}")
async def export_history_session(
    session_id: str,
    format: ExportFormat = Query(default="txt"),
    scope: ExportScope = Query(default="english"),
    db: Session = Depends(get_db),
) -> Response:
    session = translation_repo.get_session(db, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Translation session not found.")

    content, media_type, ext = export_session(session, format, scope=scope)
    safe_title = sanitize_filename(session.title).rsplit(".", 1)[0]
    filename = f"{safe_title}.{ext}"
    return Response(
        content=content,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
