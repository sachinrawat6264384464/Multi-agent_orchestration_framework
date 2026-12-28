"""Shared pytest fixtures for AgentFlow tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from agentflow.config import clear_settings_cache

if TYPE_CHECKING:
    from collections.abc import Iterator


@pytest.fixture(autouse=True)
def _reset_settings_cache() -> Iterator[None]:
    """Ensure every test starts with a clean settings cache."""
    clear_settings_cache()
    yield
    clear_settings_cache()
