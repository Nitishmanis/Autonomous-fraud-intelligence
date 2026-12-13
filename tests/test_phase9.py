"""Smoke tests for Phase 9 Streamlit dashboard structure and helpers."""

from __future__ import annotations

import ast
from pathlib import Path


def test_streamlit_dashboard_syntax_and_all_10_sections() -> None:
    app_path = Path("frontend/app.py")
    source = app_path.read_text(encoding="utf-8")
    ast.parse(source)

    for section_title in (
        "1. Banking Risk Overview",
        "2. Live Transaction Monitor",
        "3. Account & Beneficiary Intelligence",
        "4. Relationship Graph",
        "5. Model Monitoring & Drift",
        "6. Autonomous Agent Control Centre",
        "7. Research & Experiments",
        "8. Model Governance",
        "9. Evaluation Dashboard",
        "10. Simulation Playground",
    ):
        assert section_title in source
