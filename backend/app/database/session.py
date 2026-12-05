from __future__ import annotations

from pathlib import Path
from typing import Generator

from sqlalchemy import create_engine, event
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import settings


def _ensure_sqlite_dir(db_url: str) -> None:
    if db_url.startswith("sqlite:///"):
        raw_path = db_url.replace("sqlite:///", "", 1)
        if raw_path != ":memory:":
            Path(raw_path).parent.mkdir(parents=True, exist_ok=True)


_ensure_sqlite_dir(settings.DATABASE_URL)

connect_args = {"check_same_thread": False} if settings.DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(settings.DATABASE_URL, connect_args=connect_args, future=True)

if settings.DATABASE_URL.startswith("sqlite"):
    @event.listens_for(engine, "connect")
    def _set_sqlite_pragma(dbapi_connection, _connection_record) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON;")
        cursor.close()

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)


class Base(DeclarativeBase):
    pass


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    from sqlalchemy import inspect, text
    from app.models import db_models  # noqa: F401

    Base.metadata.create_all(bind=engine)

    if settings.DATABASE_URL.startswith("sqlite"):
        inspector = inspect(engine)
        table_names = set(inspector.get_table_names())
        table_migrations: dict[str, dict[str, str]] = {
            "application_settings": {
                "model_preset": "VARCHAR(32) NOT NULL DEFAULT 'balanced'",
                "mic_sensitivity": "FLOAT NOT NULL DEFAULT 1.0",
                "echo_cancellation": "BOOLEAN NOT NULL DEFAULT 1",
                "vad_threshold": "FLOAT NOT NULL DEFAULT 0.45",
                "silence_duration_ms": "INTEGER NOT NULL DEFAULT 900",
                "enable_fallback_translation": "BOOLEAN NOT NULL DEFAULT 1",
            },
            "translation_sessions": {
                "original_source_text": "TEXT NOT NULL DEFAULT ''",
                "edited_source_text": "TEXT",
            },
            "translation_segments": {
                "original_text": "TEXT NOT NULL DEFAULT ''",
            },
        }
        with engine.begin() as conn:
            for tbl, cols in table_migrations.items():
                if tbl in table_names:
                    existing_cols = {c["name"] for c in inspector.get_columns(tbl)}
                    for col, ddl in cols.items():
                        if col not in existing_cols:
                            conn.execute(text(f"ALTER TABLE {tbl} ADD COLUMN {col} {ddl}"))
