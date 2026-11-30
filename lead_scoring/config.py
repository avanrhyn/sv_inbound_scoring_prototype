"""Load config/scoring.yaml into a typed object.

Every number used for scoring lives in that file, so the rules can be retuned without
touching code. Loading fails loudly on unknown keys or missing scores, so a typo can
never silently change how a lead is scored.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, get_args

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from lead_scoring.models import (
    Role,
    RunsBucket,
    Score,
    UseCase,
    UseCaseSegment,
    WebsitesBucket,
    WhoFor,
    WhyNowStage,
    Workflow,
)

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "scoring.yaml"

# A map entry is a score, null (unknown), or "skip" (a positive-only signal that is absent).
MapScore = Score | None | Literal["skip"]

# Threshold lists are [min_inclusive, score] pairs, e.g. [[0, 0], [100, 1], [500, 2]].
Threshold = tuple[float, Score]

# Which industry list a company falls in. "other" = an industry was found, but it's on no list.
IndustryTier = Literal["top", "adjacent", "other", "poor_fit"]


class ConfigError(Exception):
    """Raised when the scoring config can't be read or doesn't have the expected shape."""


class StrictModel(BaseModel):
    """Base for every config section: unknown keys are an error, not silently ignored."""

    model_config = ConfigDict(extra="forbid")


class KnockoutConfig(StrictModel):
    who_its_for: list[WhoFor]


class Minimums(StrictModel):
    fit: float = Field(ge=0, le=3)
    need: float = Field(ge=0, le=3)
    readiness: float = Field(ge=0, le=3)


class StrategicLogoConfig(StrictModel):
    enabled: bool
    min_employees: int = Field(ge=1)


class ChampionScores(StrictModel):
    work_email_decision_role: Score
    work_email_other_role: Score
    personal_email_decision_role_with_employer: Score
    personal_email_decision_role: Score
    personal_email_other_role_with_employer: Score
    personal_email_other_role: Score


class Industries(StrictModel):
    top: list[str]
    adjacent: list[str]
    poor_fit: list[str]


class ReadinessMaps(StrictModel):
    demo_requested: dict[bool, MapScore]
    webinar_signup: dict[bool, MapScore]
    why_now_stage: dict[WhyNowStage, MapScore]
    first_run_within_2d: dict[bool, MapScore]
    saved_credentials: dict[bool, MapScore]
    run_volume_trend: dict[Literal["rising", "flat", "falling"], MapScore]


class AgentConfig(StrictModel):
    model: str
    max_tool_calls: int = Field(ge=1)
    max_llm_turns: int = Field(ge=1)
    max_skyvern_tasks: int = Field(ge=0)
    timeout_seconds: float = Field(gt=0)
    llm_timeout_seconds: float = Field(gt=0)
    skyvern_task_timeout_seconds: float = Field(gt=0)
    skyvern_poll_seconds: float = Field(gt=0)
    skyvern_max_steps: int = Field(ge=1)
    prompt_version: str


class ScoringConfig(StrictModel):
    version: str
    knockout: KnockoutConfig
    personal_email_domains: list[str]
    decision_roles: list[Role]
    champion_scores: ChampionScores
    fact_confidence_min: float = Field(ge=0, le=1)
    minimums: Minimums
    strategic_logo: StrategicLogoConfig
    form_use_case_to_segment: dict[UseCase, UseCaseSegment]
    segment_scores: dict[UseCaseSegment, Score | None]
    industries: Industries
    industry_scores: dict[IndustryTier, Score]
    runs_scores: dict[RunsBucket, Score | None]
    websites_scores: dict[WebsitesBucket, Score]
    websites_estimate_thresholds: list[Threshold]
    workflow_scores: dict[Workflow, Score]
    spend_thresholds_usd: list[Threshold]
    readiness: ReadinessMaps
    agent: AgentConfig

    @model_validator(mode="after")
    def check_every_value_has_a_score(self) -> ScoringConfig:
        """Every possible answer needs an entry, so nothing can fall through unscored."""
        # Every form checkbox except "Something else" must map to a segment.
        checkboxes = [use_case for use_case in get_args(UseCase) if use_case != "Something else"]
        require_all_keys(self.form_use_case_to_segment, checkboxes, "form_use_case_to_segment")

        # Every enum value must have a score (null is allowed, a missing key is not).
        require_all_keys(self.segment_scores, list(get_args(UseCaseSegment)), "segment_scores")
        require_all_keys(self.industry_scores, list(get_args(IndustryTier)), "industry_scores")
        require_all_keys(self.runs_scores, list(get_args(RunsBucket)), "runs_scores")
        require_all_keys(self.websites_scores, list(get_args(WebsitesBucket)), "websites_scores")
        require_all_keys(self.workflow_scores, list(get_args(Workflow)), "workflow_scores")

        # Readiness maps need both true and false, and every category.
        readiness = self.readiness
        require_all_keys(readiness.demo_requested, [True, False], "readiness.demo_requested")
        require_all_keys(readiness.webinar_signup, [True, False], "readiness.webinar_signup")
        require_all_keys(readiness.why_now_stage, list(get_args(WhyNowStage)), "readiness.why_now_stage")
        require_all_keys(readiness.first_run_within_2d, [True, False], "readiness.first_run_within_2d")
        require_all_keys(readiness.saved_credentials, [True, False], "readiness.saved_credentials")
        require_all_keys(readiness.run_volume_trend, ["rising", "flat", "falling"], "readiness.run_volume_trend")
        return self


def require_all_keys(mapping: dict[Any, Any], expected_keys: list[Any], name: str) -> None:
    """Raise if a score map is missing any expected key.

    A missing key would mean some answer has no score, which is a silent bug in the config.
    """
    missing = []
    for key in expected_keys:
        if key not in mapping:
            missing.append(key)
    if missing:
        raise ValueError(f"{name} is missing entries for: {missing}")


def load(path: str | Path = DEFAULT_CONFIG_PATH) -> ScoringConfig:
    """Read and validate a scoring config file.

    Fails with the file path and every problem found, so a bad edit is caught before any scoring runs.
    """
    path = Path(path)
    try:
        raw = yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError) as error:
        raise ConfigError(f"Could not read {path}: {error}") from error

    try:
        return ScoringConfig.model_validate(raw)
    except ValidationError as error:
        raise ConfigError(f"Invalid scoring config in {path}:\n{error}") from error
