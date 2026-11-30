from __future__ import annotations

from pathlib import Path
from typing import Any, get_args

import pytest
import yaml

from lead_scoring.config import DEFAULT_CONFIG_PATH, ConfigError, ScoringConfig, load
from lead_scoring.models import RunsBucket, ScoreResult, Signal, UseCase, WebsitesBucket, Workflow
from lead_scoring.scoring import SKIPPED_NOTE, aggregate, employee_count, score


def write_config(tmp_path: Path, raw: dict[str, Any]) -> Path:
    """Write a config dict to a temp file, so tests can load edited copies of the real config."""
    path = tmp_path / "scoring.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def real_config_dict() -> dict[str, Any]:
    """The shipped config as a plain dict, ready to be edited by a test."""
    return yaml.safe_load(DEFAULT_CONFIG_PATH.read_text())


def get_signal(result: ScoreResult, name: str) -> Signal:
    """Find one signal in a result by name."""
    for signal in result.signals:
        if signal.name == name:
            return signal
    raise KeyError(name)


# --- Config ------------------------------------------------------------------------------------


def test_config_loads(cfg):
    assert cfg.version == "0.1"
    assert cfg.minimums.fit == 1.5
    assert cfg.readiness.demo_requested == {True: 3, False: "skip"}
    assert cfg.runs_scores["Not sure yet"] is None


def test_unknown_key_fails_loudly(tmp_path):
    raw = real_config_dict()
    raw["minimums"]["fitt"] = 2.0
    with pytest.raises(ConfigError, match="fitt"):
        load(write_config(tmp_path, raw))


def test_missing_score_fails_loudly(tmp_path):
    raw = real_config_dict()
    del raw["segment_scores"]["qa_testing"]
    with pytest.raises(ConfigError, match="qa_testing"):
        load(write_config(tmp_path, raw))


# --- Knockout ----------------------------------------------------------------------------------


@pytest.mark.parametrize("who", ["School", "Research"])
def test_school_and_research_are_knocked_out_to_self_serve(cfg, make_signup, who):
    # Asking for a demo would make this an AE lead, so this proves the knockout wins.
    result = score(make_signup(who_its_for=who, demo_requested=True), [], cfg)

    assert result.route == "self_serve"
    assert result.knocked_out
    assert result.knockout_reason == f"who_its_for={who}"
    assert "knocked_out" in result.flags


def test_myself_is_not_knocked_out(cfg, make_signup):
    result = score(make_signup(who_its_for="Myself"), [], cfg)

    assert not result.knocked_out
    assert result.knockout_reason is None


# --- Signal maps -------------------------------------------------------------------------------


@pytest.mark.parametrize("bucket", get_args(RunsBucket))
def test_runs_map_returns_configured_score(cfg, make_signup, bucket):
    result = score(make_signup(planned_runs_per_week=bucket), [], cfg)
    assert get_signal(result, "expected_runs").score == cfg.runs_scores[bucket]


@pytest.mark.parametrize("bucket", get_args(WebsitesBucket))
def test_websites_map_returns_configured_score(cfg, make_signup, bucket):
    result = score(make_signup(num_websites=bucket), [], cfg)
    assert get_signal(result, "num_websites").score == cfg.websites_scores[bucket]


@pytest.mark.parametrize("workflow", get_args(Workflow))
def test_workflow_map_returns_configured_score(cfg, make_signup, workflow):
    result = score(make_signup(current_workflow=workflow), [], cfg)
    assert get_signal(result, "current_workflow").score == cfg.workflow_scores[workflow]


def test_not_sure_yet_is_unknown(cfg, make_signup):
    result = score(make_signup(planned_runs_per_week="Not sure yet"), [], cfg)

    assert get_signal(result, "expected_runs").score is None
    assert "expected_runs" in result.missing


def test_industry_tiers_match_ignoring_case(cfg, make_signup, make_fact):
    cases = [
        (cfg.industries.top[0].upper(), "top"),
        (cfg.industries.adjacent[0], "adjacent"),
        (cfg.industries.poor_fit[0], "poor_fit"),
        ("Software Development", "other"),
    ]
    for industry, tier in cases:
        result = score(make_signup(), [make_fact("industry", industry)], cfg)
        assert get_signal(result, "industry_match").score == cfg.industry_scores[tier]


def test_websites_estimate_used_when_form_is_blank(cfg, make_signup, make_fact):
    result = score(make_signup(num_websites=None), [make_fact("websites_estimate", 40)], cfg)
    signal = get_signal(result, "num_websites")

    assert signal.score == cfg.websites_estimate_thresholds[-1][1]
    assert signal.source == "agent"


# --- Unknown is not zero -----------------------------------------------------------------------


def test_positive_only_signal_is_skipped_when_false(cfg, make_signup):
    result = score(make_signup(demo_requested=False), [], cfg)
    demo = get_signal(result, "demo_requested")

    assert demo.score is None
    assert demo.note == SKIPPED_NOTE
    assert "demo_requested" not in result.missing


def test_average_ignores_unknown_signals():
    signals = [
        Signal(name="a", dimension="fit", score=3, source="form"),
        Signal(name="b", dimension="fit", score=None, source="agent"),
        Signal(name="c", dimension="fit", score=1, source="form"),
    ]
    dims, _ = aggregate(signals)
    assert dims["fit"] == 2.0


def test_dimension_with_no_known_signals_is_zero_and_flagged():
    signals = [Signal(name="a", dimension="fit", score=3, source="form")]
    dims, flags = aggregate(signals)

    assert dims["need"] == 0.0
    assert "insufficient_need" in flags


# --- Minimums ----------------------------------------------------------------------------------


def test_missing_one_minimum_routes_to_self_serve_and_says_why(cfg, make_signup):
    # Strong fit and need from the form, but nothing that shows readiness.
    result = score(make_signup(demo_requested=False), [], cfg)

    assert result.route == "self_serve"
    assert result.minimums == {"fit": True, "need": True, "readiness": False}
    assert f"missed readiness: 0.0 < {cfg.minimums.readiness}" in result.top_drivers


# --- Low-info use cases ------------------------------------------------------------------------


@pytest.mark.parametrize("use_cases", [["Something else"], list(get_args(UseCase))])
def test_low_info_use_case_is_unknown_and_flagged(cfg, make_signup, use_cases):
    result = score(make_signup(use_cases=use_cases), [], cfg)

    assert get_signal(result, "use_case_segment").score is None
    assert "low_info_use_case" in result.flags


def test_low_info_use_case_is_scored_from_agent_fact(cfg, make_signup, make_fact):
    facts = [make_fact("use_case_segment", "documents")]
    result = score(make_signup(use_cases=["Something else"]), facts, cfg)
    signal = get_signal(result, "use_case_segment")

    assert signal.score == cfg.segment_scores["documents"]
    assert signal.source == "agent"
    assert "low_info_use_case" not in result.flags


# --- Facts -------------------------------------------------------------------------------------


def test_fact_below_confidence_minimum_is_ignored(cfg, make_signup, make_fact):
    weak_guess = make_fact("industry", "Insurance", confidence=cfg.fact_confidence_min - 0.1)
    result = score(make_signup(), [weak_guess], cfg)

    assert get_signal(result, "industry_match").score is None
    assert result.facts == []


def test_personal_email_founder_is_upgraded_by_employer_fact(cfg, make_signup, make_fact):
    founder = make_signup(email="sam@gmail.com", role="Founder")

    before = get_signal(score(founder, [], cfg), "champion")
    after = get_signal(score(founder, [make_fact("employer", "Acme Supply")], cfg), "champion")

    assert before.score == cfg.champion_scores.personal_email_decision_role
    assert after.score == cfg.champion_scores.personal_email_decision_role_with_employer
    assert after.source == "form+agent"


def test_duplicate_fact_is_flagged_without_changing_the_score(cfg, make_signup, make_fact):
    signup = make_signup()
    without = score(signup, [], cfg)
    with_duplicate = score(signup, [make_fact("duplicate_of", "lead_9")], cfg)

    assert "possible_duplicate:lead_9" in with_duplicate.flags
    assert with_duplicate.total == without.total


# --- Invariants --------------------------------------------------------------------------------


def test_same_input_gives_same_output(cfg, make_signup, make_fact):
    signup = make_signup(demo_requested=True)
    facts = [make_fact("industry", "Insurance"), make_fact("spend_same_industry_usd", 900)]

    assert score(signup, facts, cfg).model_dump() == score(signup, facts, cfg).model_dump()


# --- Strategic logo switch ---------------------------------------------------------------------


def strategic_logo_on(cfg: ScoringConfig) -> ScoringConfig:
    """A copy of the config with the strategic-logo switch turned on."""
    switch = cfg.strategic_logo.model_copy(update={"enabled": True})
    return cfg.model_copy(update={"strategic_logo": switch})


@pytest.mark.parametrize(
    "text, expected",
    [
        ("10,000+", 10000),
        ("5,001-10,000", 5001),
        ("over 12,000 employees", 12000),
        ("about 200", 200),
        ("a growing team", None),
    ],
)
def test_employee_count_takes_the_first_number(make_fact, text, expected):
    assert employee_count({"employee_range": make_fact("employee_range", text)}) == expected


def test_strategic_logo_is_off_by_default(cfg, make_signup, make_fact):
    # make_signup() has strong fit and need but no readiness, so it misses one minimum.
    result = score(make_signup(), [make_fact("employee_range", "10,000+")], cfg)

    assert result.route == "self_serve"
    assert "strategic_logo" not in result.flags


def test_strategic_logo_lifts_a_big_self_serve_lead_to_ae(cfg, make_signup, make_fact):
    signup = make_signup()
    facts = [make_fact("employee_range", "10,000+")]
    switch_off = score(signup, facts, cfg)
    switch_on = score(signup, facts, strategic_logo_on(cfg))

    assert switch_on.route == "ae"
    assert "strategic_logo" in switch_on.flags
    # Still shows the miss, and the scores don't move.
    assert switch_on.minimums == switch_off.minimums
    assert switch_on.minimums["readiness"] is False
    assert (switch_on.fit, switch_on.need, switch_on.readiness, switch_on.total) == (
        switch_off.fit, switch_off.need, switch_off.readiness, switch_off.total,
    )


def test_strategic_logo_needs_enough_employees(cfg, make_signup, make_fact):
    result = score(make_signup(), [make_fact("employee_range", "1,000")], strategic_logo_on(cfg))

    assert result.route == "self_serve"
    assert "strategic_logo" not in result.flags


def test_strategic_logo_needs_a_usable_employee_fact(cfg, make_signup, make_fact):
    weak_guess = make_fact("employee_range", "10,000+", confidence=cfg.fact_confidence_min - 0.1)
    for facts in [[], [weak_guess]]:
        result = score(make_signup(), facts, strategic_logo_on(cfg))
        assert result.route == "self_serve"
        assert "strategic_logo" not in result.flags


def test_strategic_logo_never_lifts_a_knocked_out_lead(cfg, make_signup, make_fact):
    student = make_signup(who_its_for="School")
    result = score(student, [make_fact("employee_range", "50,000+")], strategic_logo_on(cfg))

    assert result.route == "self_serve"
    assert result.knocked_out
    assert "strategic_logo" not in result.flags


def test_strategic_logo_leaves_ae_leads_alone(cfg, make_signup, make_fact):
    already_ae = make_signup(demo_requested=True)
    result = score(already_ae, [make_fact("employee_range", "10,000+")], strategic_logo_on(cfg))

    assert result.route == "ae"
    assert "strategic_logo" not in result.flags


def test_raising_need_minimum_changes_route_without_new_facts(cfg, make_signup):
    # An AE lead with the shipped config: need is 2.33 against a minimum of 1.5.
    signup = make_signup(demo_requested=True)
    assert score(signup, [], cfg).route == "ae"

    stricter_minimums = cfg.minimums.model_copy(update={"need": 2.5})
    stricter_cfg = cfg.model_copy(update={"minimums": stricter_minimums})
    assert score(signup, [], stricter_cfg).route == "self_serve"
