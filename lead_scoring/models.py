"""Data models for the lead scoring prototype.

Data moves one way: Signup -> Facts -> Signals -> ScoreResult.
The agent only ever produces Facts. Signals, scores and the route are computed by code.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

# --- Form enums: exact strings from the real signup form ---------------------------------------

UseCase = Literal[
    "Apply to jobs", "Download documents", "Fill out web forms", "Healthcare portals",
    "Interact with government forms", "Onboard or offboard employees", "Something else",
]
RunsBucket = Literal[
    "Fewer than 10 a week", "10 to 100 a week", "100 to 1,000 a week",
    "More than 1,000 a week", "Not sure yet",
]
WhoFor = Literal["Myself", "My company", "My team", "My customers", "Research", "School"]
Role = Literal[
    "Founder", "Executive", "Engineer or developer", "IT or automation", "Operations",
    "Product manager", "Sales or marketing", "Something else",
]

# Assumed form fields: the deck relies on them, but the real form may not have them yet.
WebsitesBucket = Literal["1", "2-5", "6-20", "20+"]
Workflow = Literal["manual_team", "scripts_or_rpa", "other_tool", "nothing_yet"]

# --- Agent-side enums: the only categories the agent is allowed to report ----------------------

UseCaseSegment = Literal[
    "documents", "healthcare_portals", "government_forms", "web_forms", "hr_onboarding",
    "job_applications", "scraping", "qa_testing", "carrier_quotes", "unclear",
]
WhyNowStage = Literal["deadline", "evaluating", "exploring", "curious", "unclear"]
FactName = Literal[
    "employer", "title", "company_name", "website", "industry", "employee_range",
    "websites_estimate", "company_description", "use_case_segment", "why_now_stage",
    "spend_same_industry_usd", "spend_same_use_case_usd",
    "first_run_within_2d", "saved_credentials", "run_volume_trend", "duplicate_of",
]

Dimension = Literal["fit", "need", "readiness"]
Route = Literal["ae", "self_serve"]
SignalSource = Literal["form", "agent", "form+agent", "usage"]
EnrichmentStatus = Literal["cached", "live", "partial", "failed"]
TraceKind = Literal["usage", "replay", "llm", "tool_call", "tool_result", "facts", "budget", "error", "cache"]

# A signal score: 0 negative, 1 weak, 2 moderate, 3 strong.
Score = Annotated[int, Field(ge=0, le=3)]


class Signup(BaseModel):
    """One signup: the form answers we get when someone creates an account."""

    # Unknown keys are an error, so a typo in the demo leads can't be silently ignored.
    model_config = ConfigDict(extra="forbid")

    id: str  # "lead_1" ... "lead_5"
    email: str
    full_name: str | None = None
    company_name: str | None = None
    role: Role
    who_its_for: WhoFor
    use_cases: list[UseCase]
    use_case_text: str | None = None
    planned_runs_per_week: RunsBucket
    heard_about_us_from: str | None = None
    num_websites: WebsitesBucket | None = None
    current_workflow: Workflow | None = None
    demo_requested: bool = False
    webinar_signup: bool = False
    why_now_text: str | None = None
    # Product usage is not on the signup. It comes from our own fact store, never from the agent.

    @property
    def email_domain(self) -> str:
        """The part of the email after "@", lowercased.

        Used to tell work emails from personal ones, and as the company domain for work emails.
        """
        return self.email.split("@")[-1].lower()


class Fact(BaseModel):
    """One thing the agent learned about a lead, with the evidence behind it.

    Facts never contain scores. Code turns them into scores later, using the config.
    """

    model_config = ConfigDict(extra="forbid")

    name: FactName
    value: str | int | float | bool | None
    evidence: str  # what was seen, or why
    source: str  # tool name, e.g. "browse_company_site", or "agent" for submitted facts
    source_url: str | None = None
    confidence: float = Field(ge=0, le=1)
    mock: bool = False  # True if a mock tool produced it, so it's never mistaken for real data


def clamp_confidence(value: float) -> float:
    """Keep a confidence the model reported inside 0 to 1, whatever it said."""
    return min(max(float(value), 0.0), 1.0)


class Signal(BaseModel):
    """One scored input to a dimension, after the config has mapped it to 0-3."""

    name: str
    dimension: Dimension
    score: Score | None  # None = unknown or skipped; left out of the average
    source: SignalSource
    raw_value: str | None = None  # the value that was mapped, for the explanation
    note: str | None = None  # e.g. "skipped: positive-only and false"


class TraceEvent(BaseModel):
    """One step of the agent run, streamed live by --trace and kept for the code review."""

    kind: TraceKind
    tool: str | None = None
    summary: str
    mock: bool = False
    ms: int | None = None
    data: dict[str, Any] | None = None  # tool args or a truncated result


# Called with each trace event as it happens, so --trace can print the run live.
OnEvent = Callable[[TraceEvent], None]


class ToolOutput(BaseModel):
    """What a tool returns: what the model gets to see, plus facts the runner records directly.

    Lookup tools put their facts here, so the agent can't misreport what a lookup returned.
    """

    content: dict[str, Any]  # what the LLM sees (small and JSON-serialisable)
    facts: list[Fact] = []


class AgentVerdict(BaseModel):
    """Claude's own routing call for a lead, made without seeing the rules' answer.

    Shadow only: recorded and shown next to the rules' route, never used to route.
    """

    route: Route
    confidence: float = Field(ge=0, le=1)
    reasoning: str  # max 2 sentences
    key_factors: list[str]  # max 3 short phrases


class EnrichmentResult(BaseModel):
    """What the agent hands back: facts plus the trace of how it got them. Also what the cache stores."""

    facts: list[Fact]
    trace: list[TraceEvent]
    status: EnrichmentStatus
    site_unavailable: bool = False  # the company's website couldn't be read (timeout, blocked, bad domain)
    # Added by the pipeline after scoring (the agent loop never sets it), and cached with the facts
    # so reruns don't call the LLM again.
    agent_verdict: AgentVerdict | None = None


class ScoreResult(BaseModel):
    """The final answer for one lead: scores, route, and everything needed to explain them."""

    signup_id: str
    route: Route  # knocked-out leads go to self_serve too
    knocked_out: bool = False  # True = sent straight to self-serve by the knockout rule
    knockout_reason: str | None = None  # e.g. "who_its_for=School"
    fit: float  # 0-3, 2 decimals
    need: float
    readiness: float
    total: float  # 0-9, 2 decimals; the AE queue sort key
    minimums: dict[str, bool]  # {"fit": True, "need": False, "readiness": True}
    signals: list[Signal]
    facts: list[Fact]
    top_drivers: list[str]  # e.g. "use_case_segment=3 (agent)"
    missing: list[str]  # signal names still unknown
    flags: list[str]
    enrichment: Literal["none", "cached", "live", "partial", "failed", "replay"]
    ae_brief: str | None = None
    trace: list[TraceEvent] = []
    # Shadow verdict: Claude's own call, shown next to `route` for comparison. It never changes `route`.
    agent_verdict: AgentVerdict | None = None
    verdict_agrees: bool | None = None  # agent_verdict.route == route; None if there's no verdict
