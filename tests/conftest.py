"""Shared pytest fixtures for unit and integration tests."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

# Ensure tests never accidentally require live API keys
os.environ.setdefault("GROQ_API_KEY", "test-groq-key")
os.environ.setdefault("LLAMA_CLOUD_API_KEY", "test-llama-key")
os.environ.setdefault("JWT_SECRET_KEY", "test-jwt-secret-key-for-testing-only")


@pytest.fixture()
def tmp_text_file(tmp_path: Path) -> Path:
    """Create a temporary sample policy markdown file."""
    doc = tmp_path / "travel_policy.md"
    doc.write_text(
        "# Travel Reimbursement Policy\n\n"
        "Employees traveling on company business may claim up to $75 per day for meals.\n"
        "Domestic hotel lodging is capped at $220 per night excluding taxes.\n"
        "International flights over 6 hours qualify for premium economy with VP approval.\n",
        encoding="utf-8",
    )
    return doc
