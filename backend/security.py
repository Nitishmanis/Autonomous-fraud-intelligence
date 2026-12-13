"""API key authentication helper for sensitive backend operations."""

from __future__ import annotations

import os

from fastapi import Header, HTTPException, status


def require_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> str:
    """Enforce API key validation when API_SECRET_KEY is configured in environment."""
    expected = os.getenv("API_SECRET_KEY", "").strip()
    if not expected:
        return "local-dev"
    if not x_api_key or x_api_key != expected:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key for sensitive operation.",
        )
    return "authorized-operator"
