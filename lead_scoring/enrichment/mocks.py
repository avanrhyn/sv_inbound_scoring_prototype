"""Mock lookups for the demo. Each one reads data/fixtures.json and returns what the real source would.

Every function says what it does in the demo (DEMO) and what would replace it (PRODUCTION).
Every fact a mock produces is marked mock=True, so fixture data is never presented as real.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from lead_scoring.models import Fact, FactName, Signup, ToolOutput

FIXTURES_PATH = Path(__file__).resolve().parents[2] / "data" / "fixtures.json"

# A table lookup is exact, so its facts are fully confident.
LOOKUP_CONFIDENCE = 1.0


def load_fixtures() -> dict[str, Any]:
    """Read the fixtures file that every mock reads from."""
    return json.loads(FIXTURES_PATH.read_text())


def mock_fact(
    name: FactName,
    value: Any,
    evidence: str,
    tool: str,
    confidence: float = LOOKUP_CONFIDENCE,
) -> Fact:
    """A fact from a mock tool. Always labelled mock=True."""
    return Fact(name=name, value=value, evidence=evidence, source=tool, confidence=confidence, mock=True)


def resolve_person(fixtures: dict[str, Any], email: str, full_name: str | None) -> ToolOutput:
    """Find the person behind a personal email: employer, title and company website.

    DEMO: Looks the email up in data/fixtures.json["people"]. The people are fictional.
    PRODUCTION: A person-enrichment vendor (Apollo, People Data Labs or similar).
          Not LinkedIn scraping: its terms prohibit automated access.
    """
    person = fixtures["people"].get(email.lower())
    if person is None:
        return ToolOutput(content={"status": "not_found"})

    content: dict[str, Any] = {"status": "found"}
    facts = []
    for field in ["employer", "title", "website"]:
        if person.get(field):
            content[field] = person[field]
            facts.append(mock_fact(field, person[field], f"person lookup for {email}", "resolve_person", person["confidence"]))

    return ToolOutput(content=content, facts=facts)


def find_company_website(fixtures: dict[str, Any], name_or_domain: str) -> ToolOutput:
    """Turn a company name, or a bare domain, into the company's website.

    DEMO: A domain like "acme.com" becomes https://acme.com; a name is looked up in
          data/fixtures.json["companies"].
    PRODUCTION: A company-enrichment vendor's name-to-domain lookup, or a Skyvern search task.
    """
    text = name_or_domain.strip().lower()
    if looks_like_domain(text):
        website = f"https://{text}"
    else:
        website = fixtures["companies"].get(text)

    if website is None:
        return ToolOutput(content={"status": "not_found"})

    fact = mock_fact("website", website, f"company lookup for {name_or_domain!r}", "find_company_website")
    return ToolOutput(content={"status": "found", "website": website}, facts=[fact])


def browse_company_site(fixtures: dict[str, Any], url: str) -> ToolOutput:
    """Stand-in for a live Skyvern visit, used with --mock-skyvern and in tests.

    DEMO: Returns data/fixtures.json["skyvern"][domain]: real output from a live Skyvern run where
          we have one (feesers.com), otherwise seeded by hand from the public website.
          An unknown domain is "unavailable".
    PRODUCTION: Not used. The live Skyvern task in enrichment/skyvern.py runs instead.
    """
    page = fixtures["skyvern"].get(domain_of(url))
    if page is None:
        return ToolOutput(content={"status": "unavailable", "reason": "no fixture"})
    return ToolOutput(content=dict(page))


def get_benchmarks(fixtures: dict[str, Any], industry: str | None, segment: str | None) -> ToolOutput:
    """Average monthly spend of customers similar to this lead.

    DEMO: Reads a hand-written table from data/fixtures.json["benchmarks"].
          Numbers are invented for the demo.
    PRODUCTION: Nightly warehouse query — avg monthly spend of paying accounts
          grouped by industry and primary use case, min 5 accounts per group.
    """
    content: dict[str, Any] = {"status": "ok"}
    facts = []

    if industry:
        spend = lookup_ignoring_case(fixtures["benchmarks"]["by_industry"], industry)
        if spend is not None:
            content["avg_monthly_spend_same_industry_usd"] = spend
            facts.append(mock_fact("spend_same_industry_usd", spend, f"average spend of {industry} customers", "get_benchmarks"))

    if segment:
        spend = lookup_ignoring_case(fixtures["benchmarks"]["by_segment"], segment)
        if spend is not None:
            content["avg_monthly_spend_same_use_case_usd"] = spend
            facts.append(mock_fact("spend_same_use_case_usd", spend, f"average spend of {segment} customers", "get_benchmarks"))

    if not facts:
        content["status"] = "no_benchmark"
    return ToolOutput(content=content, facts=facts)


def load_usage_facts(signup_id: str) -> list[Fact]:
    """The lead's product usage facts: first run, saved credentials, weekly run trend.

    DEMO: reads usage from data/fixtures.json, standing in for the fact store.
    PRODUCTION: a product-event handler writes each usage event to the fact store as it happens;
          every new usage fact triggers a rescore (scoring only, no agent). Nothing here is
          fetched by the agent.
    """
    usage = load_fixtures()["usage"].get(signup_id, {})

    facts = []
    for field in ["first_run_within_2d", "saved_credentials", "run_volume_trend"]:
        value = usage.get(field)
        # null means "not known yet", which isn't a fact.
        if value is not None:
            facts.append(mock_fact(field, value, usage_evidence(field, value), "product_events"))
    return facts


def usage_evidence(field: str, value: Any) -> str:
    """A plain-English line for one usage event, e.g. "product event: first run succeeded within 2 days"."""
    if field == "first_run_within_2d":
        if value:
            return "product event: first run succeeded within 2 days"
        return "product event: no successful run within 2 days"
    if field == "saved_credentials":
        if value:
            return "product event: login credentials saved"
        return "product event: no login credentials saved"
    return f"product event: weekly run volume is {value}"


def find_similar_signups(fixtures: dict[str, Any], signup: Signup, personal_email_domains: list[str]) -> ToolOutput:
    """Recent signups that look like the same person or team: same work domain, or identical answers.

    DEMO: Compares the lead against data/fixtures.json["recent_signups"].
    PRODUCTION: A CRM query on contacts created in the last 7 days.
    """
    for recent in fixtures["recent_signups"]:
        reason = duplicate_reason(signup, recent, personal_email_domains)
        if reason is not None:
            fact = mock_fact("duplicate_of", recent["id"], reason, "find_similar_signups")
            content = {"status": "match", "duplicate_of": recent["id"], "reason": reason}
            return ToolOutput(content=content, facts=[fact])

    return ToolOutput(content={"status": "no_match"})


# --- Helpers -----------------------------------------------------------------------------------


def duplicate_reason(signup: Signup, recent: dict[str, Any], personal_email_domains: list[str]) -> str | None:
    """Why a recent signup looks like a duplicate of this one, or None if it doesn't."""
    recent_domain = recent["email"].split("@")[-1].lower()

    # Gmail and the like are shared by millions of people, so a matching personal domain means nothing.
    if recent_domain == signup.email_domain and recent_domain not in personal_email_domains:
        return f"same email domain as {recent['id']} ({recent_domain})"

    same_answers = (
        sorted(recent["use_cases"]) == sorted(signup.use_cases)
        and recent["role"] == signup.role
        and recent["planned_runs_per_week"] == signup.planned_runs_per_week
    )
    if same_answers:
        return f"same form answers as {recent['id']}"
    return None


def looks_like_domain(text: str) -> bool:
    """True for "acme.com", false for "Acme Corp"."""
    return "." in text and " " not in text


def domain_of(url: str) -> str:
    """The bare domain of a URL: "https://www.feesers.com/about" → "feesers.com"."""
    if "://" not in url:
        url = "https://" + url
    host = urlparse(url).netloc.lower()
    if host.startswith("www."):
        host = host[len("www."):]
    return host


def lookup_ignoring_case(table: dict[str, Any], key: str) -> Any:
    """Look up a key in a table, ignoring upper and lower case. None if it isn't there."""
    for table_key, value in table.items():
        if table_key.lower() == key.strip().lower():
            return value
    return None
