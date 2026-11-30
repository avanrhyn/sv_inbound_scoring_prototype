"""AE brief: a short template filled in after scoring, only for leads routed to an AE.

It only reads the finished result, so it has no way to change the score or the route.
There's no LLM here on purpose: a template can't invent claims, and it's free and instant.
"""

from __future__ import annotations

from lead_scoring.models import Fact, ScoreResult, Signup

MAX_QUESTIONS = 3
MAX_EVIDENCE_LINKS = 3

# A plain question an AE can ask for each signal that's still unknown.
QUESTIONS = {
    "use_case_segment": "What exactly do they want to automate?",
    "industry_match": "What industry are they in?",
    "expected_runs": "How many runs a week do they expect?",
    "num_websites": "How many websites need automating?",
    "current_workflow": "How do they do this today?",
    "spend_same_industry": "What budget do they have in mind?",
    "spend_same_use_case": "What budget do they have in mind?",
    "why_now_stage": "Why now? Is there a deadline?",
    "first_run_within_2d": "Have they got a first run working?",
    "saved_credentials": "Will they automate logged-in portals?",
    "run_volume_trend": "Is their usage growing?",
}


def render(result: ScoreResult, signup: Signup) -> str:
    """Turn a scored lead into at most 5 lines an AE can read in 20 seconds.

    Who they are, why they scored high, what they want, what to ask, and where the evidence is.
    """
    facts = facts_by_name(result.facts)

    why = "; ".join(result.top_drivers)
    # A strategic-logo lead is an exception, not a strong fit: say so first, and say what it missed.
    if "strategic_logo" in result.flags:
        why = f"Strategic logo (land and expand) — missed {', '.join(missed_minimums(result))}. {why}"

    lines = [
        f"{company_label(signup, facts)} · {title_label(signup, facts)} · total {result.total}/9 "
        f"(fit {result.fit}, need {result.need}, readiness {result.readiness})",
        f"Why: {why}",
        f"Use case: {use_case_label(signup)}",
    ]

    # Only add the last two lines when there's something to say.
    questions = questions_for(result.missing)
    if questions:
        lines.append(f"Ask about: {' '.join(questions)}")

    links = evidence_links(result.facts)
    if links:
        lines.append(f"Evidence: {', '.join(links)}")

    return "\n".join(lines)


def missed_minimums(result: ScoreResult) -> list[str]:
    """The dimensions that didn't clear their minimum, e.g. ["need"]."""
    missed = []
    for dimension, cleared in result.minimums.items():
        if not cleared:
            missed.append(dimension)
    return missed


def facts_by_name(facts: list[Fact]) -> dict[str, Fact]:
    """Index facts by name so the template can look them up."""
    indexed = {}
    for fact in facts:
        indexed[fact.name] = fact
    return indexed


def company_label(signup: Signup, facts: dict[str, Fact]) -> str:
    """The best name we have for their company: what the agent found, then the form, then the email domain."""
    for fact_name in ["company_name", "employer"]:
        if fact_name in facts and facts[fact_name].value:
            return str(facts[fact_name].value)
    if signup.company_name:
        return signup.company_name
    return signup.email_domain


def title_label(signup: Signup, facts: dict[str, Fact]) -> str:
    """Their job title if the agent found one, otherwise the role they picked on the form."""
    if "title" in facts and facts["title"].value:
        return str(facts["title"].value)
    return signup.role


def use_case_label(signup: Signup) -> str:
    """What they want to automate, in their own words if they gave any."""
    if signup.use_case_text:
        return signup.use_case_text
    return ", ".join(signup.use_cases)


def questions_for(missing: list[str]) -> list[str]:
    """Plain questions for the unknown signals, without repeats."""
    questions: list[str] = []
    for signal_name in missing:
        question = QUESTIONS.get(signal_name)
        if question is not None and question not in questions:
            questions.append(question)
    return questions[:MAX_QUESTIONS]


def evidence_links(facts: list[Fact]) -> list[str]:
    """Source URLs behind the facts, so the AE can check them."""
    links: list[str] = []
    for fact in facts:
        if fact.source_url and fact.source_url not in links:
            links.append(fact.source_url)
    return links[:MAX_EVIDENCE_LINKS]
