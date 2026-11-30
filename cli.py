"""Command-line interface: score the demo leads and show the queue, or explain one lead.

    python cli.py run data/demo_leads.json [--no-agent | --compare] [--replay] [--refresh] [--mock-skyvern] [--config PATH]
    python cli.py one lead_2 [--trace] [--replay] [--refresh] [--mock-skyvern] [--leads PATH] [--config PATH]

--replay shows a recorded agent run from examples/replay/: no API keys and no live calls.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Annotated, NoReturn

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from lead_scoring.config import DEFAULT_CONFIG_PATH, ConfigError, ScoringConfig, load
from lead_scoring.models import AgentVerdict, ScoreResult, Signup, TraceEvent
from lead_scoring.pipeline import score_signup
from lead_scoring.scoring import DIMENSIONS, minimum_for

app = typer.Typer(add_completion=False, no_args_is_help=True)
console = Console()

PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_PATH = PROJECT_DIR / "out" / "results.json"
DEFAULT_LEADS_PATH = PROJECT_DIR / "data" / "demo_leads.json"

# Shown next to every mocked step. Escaped so Rich prints the brackets instead of reading a style.
MOCK_LABEL = escape("[mock]")
FACT_STORE_LABEL = escape("[mock: fact store]")

NoAgentOption = Annotated[bool, typer.Option("--no-agent", help="Score from the form only. Needs no API keys.")]
RefreshOption = Annotated[bool, typer.Option("--refresh", help="Ignore cached agent results.")]
MockSkyvernOption = Annotated[bool, typer.Option("--mock-skyvern", help="Use fixture data instead of live Skyvern.")]
ConfigOption = Annotated[Path, typer.Option("--config", help="Scoring config file to use.")]
ReplayOption = Annotated[
    bool, typer.Option("--replay", help="Use a recorded agent run from examples/replay/. No API keys, no live calls.")
]


@app.callback()
def main() -> None:
    """Skyvern inbound lead scoring prototype."""
    # Read ANTHROPIC_API_KEY and SKYVERN_API_KEY from .env, if there is one.
    load_dotenv()


@app.command()
def run(
    leads: Annotated[Path, typer.Argument(help="JSON file with a list of signups.")],
    no_agent: NoAgentOption = False,
    compare: Annotated[
        bool, typer.Option("--compare", help="Score each lead twice, form only and with the agent, side by side.")
    ] = False,
    refresh: RefreshOption = False,
    mock_skyvern: MockSkyvernOption = False,
    config: ConfigOption = DEFAULT_CONFIG_PATH,
    replay: ReplayOption = False,
) -> None:
    """Score every lead and print the queue: AE leads first, highest total first."""
    cfg = load_config_or_exit(config)
    if compare and no_agent:
        exit_with_error("--compare already includes a form-only pass, so drop --no-agent.")
    if replay and no_agent:
        exit_with_error("--replay shows a recorded agent run, so drop --no-agent.")
    use_agent = not no_agent

    # Replay never makes live calls, so it needs no keys.
    if not replay:
        check_api_keys(use_agent, mock_skyvern)
    signups = load_leads(leads)

    if compare:
        console.print(compare_table(compare_leads(signups, cfg, refresh, mock_skyvern, replay)))
        return

    results = []
    for signup in signups:
        # A live agent run takes minutes, so show which lead we're on.
        with console.status(f"Scoring {signup.id}..."):
            result = score_signup(
                signup, cfg, use_agent=use_agent, refresh=refresh, mock_skyvern=mock_skyvern, replay=replay
            )
        results.append(result)

    results = sorted(results, key=queue_order)
    console.print(results_table(results))
    summary = agreement_summary(results)
    if summary is not None:
        console.print(summary)
    save_results(results)


def compare_leads(
    signups: list[Signup], cfg: ScoringConfig, refresh: bool, mock_skyvern: bool, replay: bool
) -> list[tuple[ScoreResult, ScoreResult]]:
    """Score each lead twice, form only and with the agent, to show exactly what the agent adds."""
    pairs = []
    for signup in signups:
        form_only = score_signup(signup, cfg, use_agent=False)
        with console.status(f"Enriching {signup.id}..."):
            with_agent = score_signup(signup, cfg, refresh=refresh, mock_skyvern=mock_skyvern, replay=replay)
        pairs.append((form_only, with_agent))
    return pairs


@app.command()
def one(
    lead_id: Annotated[str, typer.Argument(help="The lead to score, e.g. lead_2.")],
    leads: Annotated[Path, typer.Option("--leads", help="JSON file with a list of signups.")] = DEFAULT_LEADS_PATH,
    trace: Annotated[bool, typer.Option("--trace", help="Show the agent's steps as they happen.")] = False,
    refresh: RefreshOption = False,
    mock_skyvern: MockSkyvernOption = False,
    config: ConfigOption = DEFAULT_CONFIG_PATH,
    replay: ReplayOption = False,
) -> None:
    """Score one lead and explain it: the agent's steps, every signal, the route and the AE brief."""
    cfg = load_config_or_exit(config)

    # Replay never makes live calls, so it needs no keys.
    if not replay:
        check_api_keys(use_agent=True, mock_skyvern=mock_skyvern)
    signup = find_lead(load_leads(leads), lead_id)

    # With --trace, each agent step is printed the moment it happens (or, with --replay, as recorded).
    on_event = print_trace_event if trace else None
    result = score_signup(
        signup, cfg, refresh=refresh, mock_skyvern=mock_skyvern, on_event=on_event, replay=replay
    )
    print_breakdown(result, cfg)


# --- Loading and checks ------------------------------------------------------------------------


def load_config_or_exit(path: Path) -> ScoringConfig:
    """Load the scoring config, or stop with a readable error if it's invalid."""
    try:
        return load(path)
    except ConfigError as error:
        exit_with_error(str(error))


def load_leads(path: Path) -> list[Signup]:
    """Read a JSON list of signups. Each one is validated, so a typo in a lead fails loudly."""
    rows = json.loads(path.read_text())
    signups = []
    for row in rows:
        signups.append(Signup.model_validate(row))
    return signups


def find_lead(signups: list[Signup], lead_id: str) -> Signup:
    """Pick one lead by id, or stop with the list of ids that do exist."""
    lead_ids = []
    for signup in signups:
        if signup.id == lead_id:
            return signup
        lead_ids.append(signup.id)
    exit_with_error(f"No lead called {lead_id!r}. Leads in the file: {', '.join(lead_ids)}")


def check_api_keys(use_agent: bool, mock_skyvern: bool) -> None:
    """Stop early with a clear message if a live call would fail for lack of a key.

    --no-agent needs no keys, so the form-only demo always works offline.
    """
    if not use_agent:
        return
    if not os.environ.get("ANTHROPIC_API_KEY"):
        exit_with_error("ANTHROPIC_API_KEY is not set. Add it to .env, or run with --no-agent.")
    if not mock_skyvern and not os.environ.get("SKYVERN_API_KEY"):
        exit_with_error("SKYVERN_API_KEY is not set. Add it to .env, or run with --mock-skyvern.")


def exit_with_error(message: str) -> NoReturn:
    """Print an error in red and exit with status 1."""
    console.print(f"[red]Error:[/red] {message}")
    raise typer.Exit(code=1)


# --- Output ------------------------------------------------------------------------------------


def queue_order(result: ScoreResult) -> tuple[int, float, str]:
    """Sort key for the queue: AE leads, then self-serve, then knocked out; highest total first in each.

    Ties fall back to the lead id, so the order never changes between runs.
    """
    if result.route == "ae":
        lane = 0
    elif result.knocked_out:
        lane = 2
    else:
        lane = 1
    return (lane, -result.total, result.signup_id)


def route_label(result: ScoreResult) -> str:
    """The route as coloured text: AE in green, self-serve in yellow, knocked out marked as such."""
    if result.knocked_out:
        return "self_serve (knocked out)"
    # The land-and-expand exception: an AE lead that missed a minimum, so label it clearly.
    if "strategic_logo" in result.flags:
        return "[green]ae (strategic logo)[/green]"
    if result.route == "ae":
        return "[green]ae[/green]"
    return "[yellow]self_serve[/yellow]"


def results_table(results: list[ScoreResult]) -> Table:
    """The lead queue as a Rich table, one row per lead."""
    table = Table(title="Lead queue")
    table.add_column("Lead")
    table.add_column("Fit", justify="right")
    table.add_column("Need", justify="right")
    table.add_column("Ready", justify="right")
    table.add_column("Total", justify="right")
    table.add_column("Route")
    table.add_column("Top driver")
    table.add_column("Flags")
    table.add_column("Enrichment")
    table.add_column("Agent verdict")
    table.add_column("Agree")

    for result in results:
        top_driver = result.top_drivers[0] if result.top_drivers else ""

        # Knocked-out leads are dimmed: still in the self-serve lane, but not worth a look.
        # Leads where Claude's own call disagrees with the rules are highlighted.
        row_style = None
        if result.knocked_out:
            row_style = "dim"
        elif result.verdict_agrees is False:  # None means there's no verdict to compare
            row_style = "bold yellow"

        table.add_row(
            result.signup_id,
            f"{result.fit:.2f}",
            f"{result.need:.2f}",
            f"{result.readiness:.2f}",
            f"{result.total:.2f}",
            route_label(result),
            top_driver,
            ", ".join(result.flags),
            result.enrichment,
            verdict_label(result),
            agree_label(result),
            style=row_style,
        )
    return table


def verdict_label(result: ScoreResult) -> str:
    """Claude's own call and its confidence, e.g. "ae (0.8)", or "–" if there's no verdict."""
    if result.agent_verdict is None:
        return "–"
    return f"{result.agent_verdict.route} ({result.agent_verdict.confidence:.1f})"


def agree_label(result: ScoreResult) -> str:
    """✓ if Claude's call matches the rules' route, ✗ if not, – if there's no verdict."""
    if result.verdict_agrees is None:
        return "–"
    if result.verdict_agrees:
        return "[green]✓[/green]"
    return "[red]✗[/red]"


def agreement_summary(results: list[ScoreResult]) -> str | None:
    """One line counting how often Claude's call matched the rules, or None if there were no verdicts."""
    leads_with_verdict = 0
    leads_agreeing = 0
    for result in results:
        if result.verdict_agrees is None:
            continue
        leads_with_verdict += 1
        if result.verdict_agrees:
            leads_agreeing += 1

    if leads_with_verdict == 0:
        return None
    return f"Rules and agent agree on {leads_agreeing} of {leads_with_verdict} leads."


def compare_table(pairs: list[tuple[ScoreResult, ScoreResult]]) -> Table:
    """Form-only and with-agent results side by side. Rows where the route changed are highlighted."""
    table = Table(title="Form only vs with agent")
    table.add_column("Lead")
    table.add_column("Form-only total", justify="right")
    table.add_column("Form-only route")
    table.add_column("With agent total", justify="right")
    table.add_column("With agent route")
    table.add_column("Changed")
    table.add_column("Agent run")
    table.add_column("Agent verdict")

    for form_only, with_agent in pairs:
        route_changed = form_only.route != with_agent.route
        table.add_row(
            form_only.signup_id,
            f"{form_only.total:.2f}",
            route_label(form_only),
            f"{with_agent.total:.2f}",
            route_label(with_agent),
            "[bold]route changed[/bold]" if route_changed else "",
            agent_run_label(form_only, with_agent),
            verdict_label(with_agent),
            style="bold" if route_changed else None,
        )
    return table


def agent_run_label(form_only: ScoreResult, with_agent: ScoreResult) -> str:
    """How the agent run went, plus any flags it raised (e.g. site_unavailable, possible_duplicate)."""
    new_flags = []
    for flag in with_agent.flags:
        if flag not in form_only.flags:
            new_flags.append(flag)

    label = with_agent.enrichment
    if with_agent.knocked_out:
        label = "none (knocked out, agent not called)"
    if new_flags:
        label = f"{label}: {', '.join(new_flags)}"
    return escape(label)


def save_results(results: list[ScoreResult]) -> None:
    """Write every result to out/results.json, so the full detail is there to inspect."""
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for result in results:
        rows.append(result.model_dump(mode="json"))
    RESULTS_PATH.write_text(json.dumps(rows, indent=2))
    console.print(f"Saved {len(results)} results to {RESULTS_PATH}")


# --- Explaining one lead -----------------------------------------------------------------------


def print_trace_event(event: TraceEvent) -> None:
    """Print one agent step as it happens: → for a tool call, ← for what came back."""
    # Tool output can contain [brackets], which Rich would otherwise read as styling.
    summary = escape(event.summary)
    mock = f"  [dim]{MOCK_LABEL}[/dim]" if event.mock else ""
    timing = f" [dim]({event.ms} ms)[/dim]" if event.ms is not None else ""

    if event.kind == "usage":
        # Usage comes from our own fact store before the agent starts; the agent never fetches it.
        label = f"  [dim]{FACT_STORE_LABEL}[/dim]" if event.mock else ""
        console.print(f"[dim]· {summary}[/dim]{label}")
    elif event.kind == "replay":
        # Header for --replay: everything after it was recorded earlier, not run now.
        console.print(f"[bold]{summary}[/bold]")
    elif event.kind == "tool_call":
        console.print(f"  → {summary}{mock}")
    elif event.kind == "tool_result":
        console.print(f"  ← {summary}{timing}{mock}")
        # Skyvern records every browser session; the link is the best thing to show live.
        if event.data and event.data.get("recording_url"):
            console.print(f"    [cyan]recording: {event.data['recording_url']}[/cyan]")
    elif event.kind == "llm":
        console.print(f"[dim]· {summary}{timing}[/dim]")
    elif event.kind == "facts":
        console.print(f"  [green]✓ {summary}[/green]")
    elif event.kind == "cache":
        console.print(f"[dim]· {summary}, so no new agent calls[/dim]")
    else:
        # Budget limits and errors: the run carries on or ends safely, but they should stand out.
        console.print(f"  [yellow]! {summary}[/yellow]")


def print_breakdown(result: ScoreResult, cfg: ScoringConfig) -> None:
    """Explain a result: every signal, each dimension against its minimum, the route and the brief."""
    console.print()
    console.print(signals_table(result))

    # Each dimension against its minimum: one miss is enough to send a lead to self-serve.
    dimension_scores = {"fit": result.fit, "need": result.need, "readiness": result.readiness}
    for dimension in DIMENSIONS:
        mark = "[green]✓[/green]" if result.minimums[dimension] else "[red]✗[/red]"
        minimum = minimum_for(dimension, cfg)
        console.print(f"  {dimension:<10} {dimension_scores[dimension]:.2f}  (minimum {minimum})  {mark}")
    console.print(f"  {'total':<10} {result.total:.2f} / 9")

    console.print()
    console.print(f"Route: {route_label(result)}")
    if result.knockout_reason:
        console.print(f"Knockout: {result.knockout_reason}")
    console.print(f"Enrichment: {result.enrichment}")
    if result.flags:
        console.print(f"Flags: {escape(', '.join(result.flags))}")

    if result.ae_brief:
        console.print(Panel(escape(result.ae_brief), title="AE brief"))

    if result.agent_verdict is not None:
        console.print(verdict_panel(result, result.agent_verdict))


def verdict_panel(result: ScoreResult, verdict: AgentVerdict) -> Panel:
    """Claude's own routing call, next to the rules' route. Shadow only: it played no part in routing."""
    if result.verdict_agrees:
        agreement = "[green]Agrees with the rules[/green]"
    else:
        agreement = f"[yellow]Disagrees with rules: rules say {result.route}, agent says {verdict.route}[/yellow]"

    lines = [
        f"Route: {verdict.route}    Confidence: {verdict.confidence:.2f}",
        f"Reasoning: {escape(verdict.reasoning)}",
        f"Key factors: {escape('; '.join(verdict.key_factors))}",
        agreement,
    ]
    return Panel("\n".join(lines), title="Shadow verdict (not used for routing)")


def signals_table(result: ScoreResult) -> Table:
    """Every signal with its score, where it came from, and the value behind it."""
    table = Table(title=f"Signals for {result.signup_id}")
    table.add_column("Signal")
    table.add_column("Dim")
    table.add_column("Score", justify="right")
    table.add_column("Source")
    table.add_column("Value")

    for signal in result.signals:
        score_text = "–" if signal.score is None else str(signal.score)
        value = signal.raw_value or ""
        if signal.note:
            value = f"{value} ({signal.note})"
        table.add_row(signal.name, signal.dimension, score_text, signal.source, escape(value))
    return table


if __name__ == "__main__":
    app()
