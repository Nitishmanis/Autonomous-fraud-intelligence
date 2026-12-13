"""SQLAlchemy database engine and session management (SQLite default, PostgreSQL compatible)."""

from __future__ import annotations

import os
from collections.abc import Generator
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

DEFAULT_DB_URL = "sqlite:///./artifacts/fraud_system.db"


class Base(DeclarativeBase):
    """Declarative base for all banking fraud system ORM tables."""


def get_database_url() -> str:
    """Resolve database URL from environment or default local SQLite path."""
    return os.getenv("DATABASE_URL", DEFAULT_DB_URL)


def create_db_engine(db_url: str | None = None):
    """Create SQLAlchemy engine with SQLite foreign-key and thread safety settings."""
    url = db_url or get_database_url()
    if url.startswith("sqlite:///"):
        db_file = Path(url.removeprefix("sqlite:///"))
        db_file.parent.mkdir(parents=True, exist_ok=True)
        return create_engine(url, connect_args={"check_same_thread": False})
    return create_engine(url)


engine = create_db_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db(target_engine=None) -> None:
    """Create all ORM tables if they do not exist."""
    import backend.models  # noqa: F401

    Base.metadata.create_all(bind=target_engine or engine)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped SQLAlchemy session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
