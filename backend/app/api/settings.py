from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.database.session import get_db
from app.repositories import settings_repo
from app.schemas.api_schemas import SettingsSchema

router = APIRouter(prefix="/api", tags=["settings"])


@router.get("/settings", response_model=SettingsSchema)
async def get_settings(db: Session = Depends(get_db)) -> SettingsSchema:
    return settings_repo.get_settings(db)


@router.put("/settings", response_model=SettingsSchema)
async def update_settings(payload: SettingsSchema, db: Session = Depends(get_db)) -> SettingsSchema:
    return settings_repo.update_settings(db, payload)
