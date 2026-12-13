"""Persistent SQLite checkpointing for LangGraph workflow recovery."""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver

logger = logging.getLogger(__name__)


def create_sqlite_checkpointer(
    db_path: str | Path = "artifacts/langgraph_checkpoints.db",
) -> BaseCheckpointSaver:
    """Create a persistent SQLite LangGraph checkpointer with safe MemorySaver fallback."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver

        conn = sqlite3.connect(str(path), check_same_thread=False)
        saver = SqliteSaver(conn)
        saver.setup()
        return saver
    except Exception as exc:  # pragma: no cover
        logger.warning("SqliteSaver unavailable (%s); falling back to MemorySaver.", exc)
        return MemorySaver()
