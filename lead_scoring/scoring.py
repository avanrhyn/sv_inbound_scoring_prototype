"""Scoring: turn a signup and the agent's facts into scores and a route.

Everything here is a pure function: no I/O, no LLM, no network, no clock, no randomness.
The same signup, facts and config always give the same result, so any score can be
reproduced and explained. Every number comes from config/scoring.yaml.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any, get_args

from lead_scoring.config import IndustryTier, MapScore, ScoringConfig, Threshold
from lead_scoring.models import Dimension, Fact, FactName, Route, ScoreResult, Signal, SignalSource, Signup, UseCase

DIMENSIONS: list[Dimension] = ["fit", "need", "readiness"]

# Note on positive-only signals that are absent (e.g. no demo requested).
# Having them helps; not having them doesn't count against the lead.
SKIPPED_NOTE = "skipped: positive-only and false"

# How many signals to show as the reasons behind a score.
TOP_DRIVER_COUNT = 3

UsableFacts = dict[FactName, Fact]


# --- Knockout ----------------------------------------------------------------------------------


def knockout(signup: Signup, cfg: ScoringConfig) -> str | None:
    """Return why a lead is knocked out, or None if it isn't.

    Students and researchers go straight to self-serve, so we don't spend agent money on them.
    """
    if signup.who_its_for in cfg.knockout.who_its_for:
        return f"who_its_for={signup.who_its_for}"
    return None


# --- Facts -------------------------------------------------------------------------------------


def usable_facts(facts: list[Fact], cfg: ScoringConfig) -> UsableFacts:
    """Keep only facts confident enough to score, one per name (the last one wins).

    A low-confidence guess must never count as evidence, so it's treated as unknown.
    """
    usable: UsableFacts = {}
    for fact in facts:
        if fact.confidence >= cfg.fact_confidence_min:
            usable[fact.name] = fact
    return usable


def fact_value(facts: UsableFacts, name: FactName) -> Any:
    """The value of a usable fact, or None if the agent didn't find it."""
    fact = facts.get(name)
    if fact is None:
        return None
    return fact.value


def as_number(value: Any) -> float | None:
    """A numeric fact value as a float, or None if it isn't a number.

    Counts and dollar amounts come from tools; anything non-numeric is treated as unknown.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


# --- Helpers for the signal rules --------------------------------------------------------------


def make_signal(
    name: str,
    dimension: Dimension,
    source: SignalSource,
    score_map: Mapping[Any, MapScore],
    value: Any,
) -> Signal:
    """Turn a raw value into a scored signal through a config map.

    One place handles all three outcomes: a score, unknown (None), or skipped (positive-only and absent).
    """
    # Nothing to map: the signal is unknown.
    if value is None:
        return Signal(name=name, dimension=dimension, score=None, source=source)

    mapped = score_map.get(value)

    # Positive-only signal that's absent: leave it out of the average and don't call it missing.
    if mapped == "skip":
        return Signal(
            name=name, dimension=dimension, score=None, source=source, raw_value=str(value), note=SKIPPED_NOTE
        )

    return Signal(name=name, dimension=dimension, score=mapped, source=source, raw_value=str(value))


def threshold_score(value: float, thresholds: list[Threshold]) -> int | None:
    """Score a number against [min_inclusive, score] pairs: the last pair whose minimum is met wins.

    Used for counts and dollar amounts, which don't fit a fixed map.
    """
    result = None
    for minimum, score_for_minimum in thresholds:
        if value >= minimum:
            result = score_for_minimum
    return result


def is_personal_email(signup: Signup, cfg: ScoringConfig) -> bool:
    """True for gmail.com and similar.

    A personal email tells us nothing about the company, so the agent has to find it.
    """
    return signup.email_domain in cfg.personal_email_domains


def is_low_info_use_case(signup: Signup, cfg: ScoringConfig) -> bool:
    """True when the checkboxes say nothing useful: only "Something else", or every box ticked.

    In that case the agent classifies the free-text answer instead.
    """
    every_box_ticked = set(signup.use_cases) == set(get_args(UseCase))

    # "Something else" has no segment, so a form with only that has no usable box.
    has_a_mapped_box = False
    for use_case in signup.use_cases:
        if use_case in cfg.form_use_case_to_segment:
            has_a_mapped_box = True

    return every_box_ticked or not has_a_mapped_box


def industry_tier(industry: str, cfg: ScoringConfig) -> IndustryTier:
    """Which industry list a company falls in.

    Matching ignores case, so "insurance" still counts as "Insurance".
    """
    name = industry.strip().lower()
    tiers: list[tuple[IndustryTier, list[str]]] = [
        ("top", cfg.industries.top),
        ("adjacent", cfg.industries.adjacent),
        ("poor_fit", cfg.industries.poor_fit),
    ]
    for tier, industries in tiers:
        for listed_industry in industries:
            if listed_industry.lower() == name:
                return tier
    return "other"


# --- Fit signals -------------------------------------------------------------------------------


def use_case_segment_signal(signup: Signup, facts: UsableFacts, cfg: ScoringConfig) -> Signal:
    """How well the use case fits Skyvern, from the checkboxes or the agent's classification.

    This is the main fit signal: documents and portals fit well, scraping and QA testing rarely do.
    """
    # Low-info form: rely on the agent's reading of the free-text answer.
    if is_low_info_use_case(signup, cfg):
        segment = fact_value(facts, "use_case_segment")
        return make_signal("use_case_segment", "fit", "agent", cfg.segment_scores, segment)

    # Otherwise take the best-fitting box they ticked.
    best_segment = None
    for use_case in signup.use_cases:
        segment = cfg.form_use_case_to_segment.get(use_case)
        if segment is None:
            continue  # "Something else" has no segment
        segment_score = cfg.segment_scores[segment]
        if segment_score is None:
            continue
        if best_segment is None or segment_score > cfg.segment_scores[best_segment]:
            best_segment = segment

    return make_signal("use_case_segment", "fit", "form", cfg.segment_scores, best_segment)


def champion_signal(signup: Signup, facts: UsableFacts, cfg: ScoringConfig) -> Signal:
    """Is there a person here who can buy?

    A work email plus a decision-making role is strongest. A founder on Gmail is often the
    whole company, so the agent finding their employer upgrades the score.
    """
    scores = cfg.champion_scores
    has_decision_role = signup.role in cfg.decision_roles

    # Work email: the form alone tells us enough.
    if not is_personal_email(signup, cfg):
        if has_decision_role:
            champion_score = scores.work_email_decision_role
        else:
            champion_score = scores.work_email_other_role
        return Signal(
            name="champion", dimension="fit", score=champion_score, source="form",
            raw_value=f"work email, {signup.role}",
        )

    # Personal email: an employer found by the agent upgrades the score.
    employer = fact_value(facts, "employer")
    if has_decision_role and employer is not None:
        champion_score = scores.personal_email_decision_role_with_employer
    elif has_decision_role:
        champion_score = scores.personal_email_decision_role
    elif employer is not None:
        champion_score = scores.personal_email_other_role_with_employer
    else:
        champion_score = scores.personal_email_other_role

    if employer is None:
        return Signal(
            name="champion", dimension="fit", score=champion_score, source="form",
            raw_value=f"personal email, {signup.role}",
        )
    return Signal(
        name="champion", dimension="fit", score=champion_score, source="form+agent",
        raw_value=f"personal email, {signup.role}, works at {employer}",
    )


def industry_match_signal(facts: UsableFacts, cfg: ScoringConfig) -> Signal:
    """Is the company in an industry where Skyvern already wins?

    The form doesn't ask, so only the agent can fill this.
    """
    industry = fact_value(facts, "industry")
    if industry is None:
        return Signal(name="industry_match", dimension="fit", score=None, source="agent")

    tier = industry_tier(str(industry), cfg)
    return Signal(
        name="industry_match", dimension="fit", score=cfg.industry_scores[tier], source="agent",
        raw_value=f"{industry} ({tier})",
    )


# --- Need signals ------------------------------------------------------------------------------


def expected_runs_signal(signup: Signup, cfg: ScoringConfig) -> Signal:
    """Planned weekly runs. More runs means more need, and more spend."""
    return make_signal("expected_runs", "need", "form", cfg.runs_scores, signup.planned_runs_per_week)


def num_websites_signal(signup: Signup, facts: UsableFacts, cfg: ScoringConfig) -> Signal:
    """How many sites they need to automate.

    Uses the form answer if given, otherwise the agent's estimate from the company's website.
    """
    if signup.num_websites is not None:
        return make_signal("num_websites", "need", "form", cfg.websites_scores, signup.num_websites)

    estimate = as_number(fact_value(facts, "websites_estimate"))
    if estimate is None:
        return Signal(name="num_websites", dimension="need", score=None, source="form")

    return Signal(
        name="num_websites", dimension="need",
        score=threshold_score(estimate, cfg.websites_estimate_thresholds), source="agent",
        raw_value=f"about {estimate:.0f} sites (agent estimate)",
    )


def current_workflow_signal(signup: Signup, cfg: ScoringConfig) -> Signal:
    """How they do it today. A manual team doing the work is the strongest sign of need."""
    return make_signal("current_workflow", "need", "form", cfg.workflow_scores, signup.current_workflow)


def spend_signal(name: str, fact_name: FactName, facts: UsableFacts, cfg: ScoringConfig) -> Signal:
    """What similar customers spend each month, bucketed.

    A proxy for what this lead could be worth, based on customers like them.
    """
    spend = as_number(fact_value(facts, fact_name))
    if spend is None:
        return Signal(name=name, dimension="need", score=None, source="agent")

    return Signal(
        name=name, dimension="need", score=threshold_score(spend, cfg.spend_thresholds_usd), source="agent",
        raw_value=f"${spend:,.0f}/month",
    )


# --- Readiness signals -------------------------------------------------------------------------


def demo_requested_signal(signup: Signup, cfg: ScoringConfig) -> Signal:
    """Asking for a demo is a strong buying signal. Not asking doesn't count against them."""
    return make_signal("demo_requested", "readiness", "form", cfg.readiness.demo_requested, signup.demo_requested)


def webinar_signup_signal(signup: Signup, cfg: ScoringConfig) -> Signal:
    """Signing up for a webinar shows interest. Not signing up doesn't count against them."""
    return make_signal("webinar_signup", "readiness", "form", cfg.readiness.webinar_signup, signup.webinar_signup)


def why_now_stage_signal(facts: UsableFacts, cfg: ScoringConfig) -> Signal:
    """How urgent the project is, from the agent's reading of the "why now" answer."""
    stage = fact_value(facts, "why_now_stage")
    return make_signal("why_now_stage", "readiness", "agent", cfg.readiness.why_now_stage, stage)


def first_run_within_2d_signal(facts: UsableFacts, cfg: ScoringConfig) -> Signal:
    """Getting a run working within two days shows they're actively building."""
    first_run = fact_value(facts, "first_run_within_2d")
    return make_signal("first_run_within_2d", "readiness", "usage", cfg.readiness.first_run_within_2d, first_run)


def saved_credentials_signal(facts: UsableFacts, cfg: ScoringConfig) -> Signal:
    """Saving login credentials means they plan to automate real accounts."""
    saved = fact_value(facts, "saved_credentials")
    return make_signal("saved_credentials", "readiness", "usage", cfg.readiness.saved_credentials, saved)


def run_volume_trend_signal(facts: UsableFacts, cfg: ScoringConfig) -> Signal:
    """Whether their weekly runs are growing. Rising usage is the clearest buying signal."""
    trend = fact_value(facts, "run_volume_trend")
    return make_signal("run_volume_trend", "readiness", "usage", cfg.readiness.run_volume_trend, trend)


# --- All signals -------------------------------------------------------------------------------


def all_signals(signup: Signup, usable: UsableFacts, cfg: ScoringConfig) -> list[Signal]:
    """Every signal for a lead, from the form plus the usable facts (already confidence-filtered).

    The order is fixed (fit, need, readiness), so results are identical run to run and
    ties in top_drivers are predictable.
    """
    return [
        # Fit. Headcount is left out on purpose: a small team in a big company can have tiny volume.
        use_case_segment_signal(signup, usable, cfg),
        champion_signal(signup, usable, cfg),
        industry_match_signal(usable, cfg),
        # Need
        expected_runs_signal(signup, cfg),
        num_websites_signal(signup, usable, cfg),
        current_workflow_signal(signup, cfg),
        spend_signal("spend_same_industry", "spend_same_industry_usd", usable, cfg),
        spend_signal("spend_same_use_case", "spend_same_use_case_usd", usable, cfg),
        # Readiness
        demo_requested_signal(signup, cfg),
        webinar_signup_signal(signup, cfg),
        why_now_stage_signal(usable, cfg),
        first_run_within_2d_signal(usable, cfg),
        saved_credentials_signal(usable, cfg),
        run_volume_trend_signal(usable, cfg),
    ]


def form_signals(signup: Signup, cfg: ScoringConfig) -> list[Signal]:
    """Signals from the form alone, before any enrichment.

    Their gaps become the agent's to-do list.
    """
    return all_signals(signup, {}, cfg)


# Usage signals come from our own product events (the fact store), never from the agent.
USAGE_SIGNALS = ["first_run_within_2d", "saved_credentials", "run_volume_trend"]


def missing_signals(signals: list[Signal]) -> list[str]:
    """Names of signals that are still unknown: the questions an AE should ask.

    Skipped positive-only signals aren't missing: "no demo requested" is an answer, not a blank.
    """
    names = []
    for signal in signals:
        if signal.score is None and signal.note != SKIPPED_NOTE:
            names.append(signal.name)
    return names


def gaps(signals: list[Signal]) -> list[str]:
    """The unknown signals the agent is told to fill, so it works on the gaps only.

    Usage signals are left out: they come from our own product events, never from the agent.
    """
    names = []
    for name in missing_signals(signals):
        if name not in USAGE_SIGNALS:
            names.append(name)
    return names


def find_signal(signals: list[Signal], name: str) -> Signal:
    """Look up one signal by name."""
    for signal in signals:
        if signal.name == name:
            return signal
    raise KeyError(name)


# --- Aggregate, route, explain -----------------------------------------------------------------


def aggregate(signals: list[Signal]) -> tuple[dict[Dimension, float], list[str]]:
    """Average the known signals in each dimension.

    Unknown signals are left out, not counted as 0, so a blank field doesn't punish a lead.
    A dimension with nothing known scores 0 and is flagged, so a lead with no data can't pass a minimum.
    """
    dims: dict[Dimension, float] = {}
    flags: list[str] = []

    for dimension in DIMENSIONS:
        known_scores = []
        for signal in signals:
            if signal.dimension == dimension and signal.score is not None:
                known_scores.append(signal.score)

        if known_scores:
            dims[dimension] = round(sum(known_scores) / len(known_scores), 2)
        else:
            dims[dimension] = 0.0
            flags.append(f"insufficient_{dimension}")

    return dims, flags


def minimum_for(dimension: Dimension, cfg: ScoringConfig) -> float:
    """The configured minimum for one dimension, e.g. cfg.minimums.fit for "fit"."""
    return getattr(cfg.minimums, dimension)


def route(dims: dict[Dimension, float], cfg: ScoringConfig) -> tuple[Route, dict[str, bool]]:
    """Send a lead to an AE only if it clears every minimum; otherwise self-serve.

    Minimums stop one strong dimension from hiding a missing one (e.g. great fit but no need).
    """
    minimums: dict[str, bool] = {}
    for dimension in DIMENSIONS:
        minimums[dimension] = dims[dimension] >= minimum_for(dimension, cfg)

    if all(minimums.values()):
        return "ae", minimums
    return "self_serve", minimums


def signal_score(signal: Signal) -> int:
    """Sort key for known signals: their score."""
    # Only known signals are sorted; "or 0" just tells the type checker the score isn't None.
    return signal.score or 0


def top_drivers(
    signals: list[Signal],
    dims: dict[Dimension, float],
    minimums: dict[str, bool],
    route_name: str,
    cfg: ScoringConfig,
) -> list[str]:
    """The strongest signals behind the score, plus any minimum that was missed.

    This is what an AE (or a reviewer) reads to see why a lead landed where it did.
    """
    known_signals = []
    for signal in signals:
        if signal.score is not None:
            known_signals.append(signal)

    # Highest score first. Python's sort is stable, so ties keep the fixed signal order
    # (fit before need before readiness).
    strongest = sorted(known_signals, key=signal_score, reverse=True)[:TOP_DRIVER_COUNT]

    drivers = []
    for signal in strongest:
        drivers.append(f"{signal.name}={signal.score} ({signal.source})")

    # For self-serve leads, say exactly which minimum held them back.
    if route_name == "self_serve":
        for dimension in DIMENSIONS:
            if not minimums[dimension]:
                drivers.append(f"missed {dimension}: {dims[dimension]} < {minimum_for(dimension, cfg)}")

    return drivers


def employee_count(facts: UsableFacts) -> int | None:
    """Best-effort employee count from the employee_range fact.

    Takes the FIRST number in the text, so ranges use their lower bound
    (conservative): "10,000+" -> 10000, "5,001-10,000" -> 5001,
    "over 12,000 employees" -> 12000, "about 200" -> 200. No number -> None.
    """
    value = fact_value(facts, "employee_range")
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value

    # The first run of digits, allowing thousands separators like "10,000".
    match = re.search(r"\d[\d,]*", str(value))
    if match is None:
        return None
    return int(match.group().replace(",", ""))


def is_strategic_logo(route_name: str, knocked_out: bool, employees: int | None, cfg: ScoringConfig) -> bool:
    """True when the land-and-expand exception lifts this lead from self-serve to an AE.

    It's a separate, explicit rule rather than a headcount score, so it never changes fit, need or readiness.
    """
    if not cfg.strategic_logo.enabled:
        return False

    # Only lifts a self-serve lead, and never one the knockout rule sent there.
    if knocked_out or route_name != "self_serve":
        return False

    return employees is not None and employees >= cfg.strategic_logo.min_employees


def lead_flags(
    signup: Signup,
    signals: list[Signal],
    facts: UsableFacts,
    dimension_flags: list[str],
    knockout_reason: str | None,
    cfg: ScoringConfig,
) -> list[str]:
    """Things a human should notice about a lead that the scores alone don't show."""
    flags = []

    if knockout_reason is not None:
        flags.append("knocked_out")

    # The checkboxes said nothing useful and nothing filled the gap.
    if is_low_info_use_case(signup, cfg) and find_signal(signals, "use_case_segment").score is None:
        flags.append("low_info_use_case")

    flags.extend(dimension_flags)

    # A possible duplicate is for a human to check. It doesn't change the score.
    duplicate = facts.get("duplicate_of")
    if duplicate is not None:
        flags.append(f"possible_duplicate:{duplicate.value}")

    return flags


# --- Score -------------------------------------------------------------------------------------


def score(signup: Signup, facts: list[Fact], cfg: ScoringConfig) -> ScoreResult:
    """Score one lead from its form answers and the agent's facts, and pick its route.

    Takes facts as an argument and never calls the agent, so it can rerun for free whenever
    the config changes. The pipeline adds the trace, enrichment status and brief afterwards.
    """
    knockout_reason = knockout(signup, cfg)
    usable = usable_facts(facts, cfg)
    signals = all_signals(signup, usable, cfg)
    dims, dimension_flags = aggregate(signals)
    route_name, minimums = route(dims, cfg)

    # Knocked-out leads still get scores (it's free, and keeps every result the same shape),
    # but they always go to self-serve.
    if knockout_reason is not None:
        route_name = "self_serve"

    drivers = top_drivers(signals, dims, minimums, route_name, cfg)
    flags = lead_flags(signup, signals, usable, dimension_flags, knockout_reason, cfg)

    # Strategic logo: optional land-and-expand exception (see config). It only lifts a self-serve
    # lead to AE. Scores and minimums stay as they are, and the "missed ..." driver stays, so the
    # AE can see this is an exception rather than a strong fit.
    employees = employee_count(usable)
    if is_strategic_logo(route_name, knockout_reason is not None, employees, cfg):
        route_name = "ae"
        flags.append("strategic_logo")
        drivers.append(f"strategic_logo: {employees:,} employees >= {cfg.strategic_logo.min_employees:,}")

    return ScoreResult(
        signup_id=signup.id,
        route=route_name,
        knocked_out=knockout_reason is not None,
        knockout_reason=knockout_reason,
        fit=dims["fit"],
        need=dims["need"],
        readiness=dims["readiness"],
        total=round(dims["fit"] + dims["need"] + dims["readiness"], 2),
        minimums=minimums,
        signals=signals,
        facts=list(usable.values()),
        top_drivers=drivers,
        missing=missing_signals(signals),
        flags=flags,
        enrichment="none",
    )
