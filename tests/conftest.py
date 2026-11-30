from __future__ import annotations

from typing import Any, Callable

import pytest

from lead_scoring.agent import cache
from lead_scoring.config import ScoringConfig, load
from lead_scoring.models import Fact, Signup


@pytest.fixture(autouse=True)
def empty_cache(tmp_path, monkeypatch) -> None:
    """Give every test its own empty agent cache, so tests never read or write the real one."""
    monkeypatch.setattr(cache, "CACHE_DIR", tmp_path / "cache")


@pytest.fixture
def cfg() -> ScoringConfig:
    """The real config/scoring.yaml, so tests check the shipped placeholders."""
    return load()


@pytest.fixture
def make_signup() -> Callable[..., Signup]:
    """Build a valid signup (work email, decision role) and override any field you need."""

    def _make(**overrides: Any) -> Signup:
        fields: dict[str, Any] = {
            "id": "test_lead",
            "email": "alex@acme-billing.com",
            "role": "Operations",
            "who_its_for": "My company",
            "use_cases": ["Healthcare portals"],
            "planned_runs_per_week": "100 to 1,000 a week",
            "num_websites": "6-20",
            "current_workflow": "manual_team",
        }
        fields.update(overrides)
        return Signup.model_validate(fields)

    return _make


@pytest.fixture
def make_fact() -> Callable[..., Fact]:
    """Build a fact that's confident enough to count, unless a test asks for lower confidence."""

    def _make(name: str, value: Any, confidence: float = 0.9) -> Fact:
        return Fact(name=name, value=value, evidence="test evidence", source="test", confidence=confidence)

    return _make
