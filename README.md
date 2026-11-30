# Agentic lead scoring: agents gather evidence, code decides

> A working prototype of an inbound lead scoring model, built as a case study for Skyvern (AI browser automation). An AI agent researches each signup using Skyvern to read the company's website; deterministic, config-driven code turns that evidence into scores and a route.

![tests](https://github.com/avanrhyn/sv_inbound_scoring_prototype/actions/workflows/tests.yml/badge.svg)

## The rule

**The agent gathers evidence; code decides.** An AI agent researches each inbound signup, using
Skyvern to read the company's website. It returns facts with evidence and a confidence score, and
nothing else: it never scores a lead and never picks a route. Scoring, minimums and routing are
plain functions driven by `config/scoring.yaml`, so every result can be reproduced, explained and
retuned without rerunning the agent.

```
Signup → knockout → enrichment agent (facts) + usage (fact store) → signals (config) → score → minimums → route → shadow verdict (shown, never routes) → AE brief
```

If the agent fails in any way, the lead is scored on the form alone and flagged. It is never dropped.

## Architecture

![Prototype pipeline](pipeline.png)
![Production architecture](production.png)

## Quickstart

Python 3.11+.

```bash
python -m venv venv && source venv/bin/activate
pip install -e ".[dev]"
pytest -q                   # offline, no keys needed
```

**No API keys?** Replay a recorded run:

```bash
python cli.py run data/demo_leads.json --replay       # full agent results from a recorded run, no keys needed
python cli.py one lead_2 --trace --replay             # the hidden-gem lead, step by step
```

**With keys** (live Claude and Skyvern):

```bash
cp .env.example .env        # add ANTHROPIC_API_KEY and SKYVERN_API_KEY
python cli.py run data/demo_leads.json --no-agent
```

## Demo

```bash
python cli.py run data/demo_leads.json --no-agent    # 1. Form only: lead_2 lands in self-serve
python cli.py run data/demo_leads.json --compare     # 2. What the agent adds: lead_2 moves to AE; shadow verdict alongside
python cli.py one lead_2 --trace --refresh           # 3. Live: Gmail → resolve_person [mock] → Skyvern → facts → AE
python cli.py run data/demo_leads.json               # 4. Set strategic_logo.enabled: true first: lead_3 moves to AE
                                                     #    instantly, scores unchanged, no new agent calls
python cli.py one lead_3 --trace                     # 5. Now the rules (via the exception) and Claude's shadow verdict
                                                     #    disagree on lead_3, and the panel shows why
                                                     #    (set strategic_logo.enabled back to false afterwards)
```

Add `--mock-skyvern` to replay Skyvern from `data/fixtures.json` (offline, and instant). A live
Skyvern read takes about 3 minutes, so run the agent on every lead before a demo to warm the cache.

The five demo leads each test one design decision:

| Lead | Profile | What it shows |
|---|---|---|
| lead_1 | Healthcare revenue-cycle company, work email, demo requested | Clear AE lead; the agent adds evidence even when the form is enough |
| lead_2 | Gmail, "pull invoices from ~40 supplier portals" | The hidden gem: self-serve on the form alone, AE once the agent finds the company |
| lead_3 | Enterprise engineer, UI regression testing, under 10 runs a week | Big logo, weak use case: self-serve by the rules; the strategic logo switch can route it to an AE. A colleague from the same company signed up last week (flagged) |
| lead_4 | Student | Knocked out first, so the agent is never called |
| lead_5 | Work email on a domain that doesn't resolve | Fails safe: still routed, with `site_unavailable` visible |

> Contacts are fictional. The companies are real so that Skyvern has a real website to read; nothing in this repo contacts anyone.

## Results

From the recorded run (`python cli.py run data/demo_leads.json --compare --replay`):

| Lead | Form only | With agent | Shadow verdict |
|---|---|---|---|
| lead_1 Healthcare RCM | AE, 8.33 | AE, 8.40 | AE (0.90) |
| lead_2 Gmail, ~40 supplier portals | Self-serve, 6.50 | **AE, 7.25** | AE (0.82) |
| lead_3 Enterprise, UI testing | Self-serve, 4.50 | Self-serve, 3.33 | Self-serve (0.72) |
| lead_4 Student | Self-serve (knocked out) | Same, agent not called | – |
| lead_5 Unresolvable domain | AE, 7.50 | AE, 7.17, `site_unavailable` | AE (0.80) |

**What the agent changed.** It found the hidden gem: lead_2 signed up with a Gmail address and a vague use case, so the form alone sent it to self-serve. The agent resolved the person, read the company's site with Skyvern, and classified the use case as invoice retrieval, which moved it to an AE. It also caught a false positive: lead_3 looked like a strong fit on the form alone (fit 3.0, because the vague use case was skipped), and once the agent classified it as QA testing, fit dropped to 1.33.

**Where rules and Claude disagree.** By default they agree on all four enriched leads. Turn on the strategic logo switch and they split on lead_3: the rules send it to an AE as a land-and-expand exception, while Claude's shadow verdict still says self-serve:

> "The demo request and Atlassian's strategic value are real, but this is a tool comparison from one engineer with no successful run yet, so it doesn't justify scarce AE time."

That's the point of running both: the disagreement is the conversation to have, and outcomes would settle it.

**Latency.** The form-only score is instant. Enrichment took about 4–5 minutes per lead in the recorded run, almost all of it the Skyvern read (3.5–4.7 minutes). lead_5 failed fast (about 9 seconds) because its site doesn't resolve. That's why production writes the form-only score first and rescores after enrichment.

## Design decisions

How the design evolved, and why: see [DECISIONS.md](DECISIONS.md).

| Decision | Why | Rejected alternative |
|---|---|---|
| The agent returns facts, never scores | Changing a weight re-ranks every lead instantly, and every score is reproducible | The agent scores signals directly |
| `score` and `route` are not agent tools | The agent can't keep adjusting inputs until it gets the outcome it "wants" | The agent orchestrates and decides when to score |
| The agent is told which signals are missing | It works on the gaps only, so every call has a purpose and the run costs less | Open-ended "research this lead" |
| Lookup tools record their facts directly; the agent only submits facts read off web pages | The agent can't misreport what a lookup returned | The agent submits every fact |
| Bounded agent: tool calls, LLM turns, wall clock and Skyvern tasks all capped in config | Cost and latency per lead are known up front | An unbounded loop |
| Fail safe: any agent failure means a form-only score, flagged | A lead is never dropped or delayed because enrichment broke | Retry until it works |
| Unknown is not zero | A blank field is left out of the average and listed as a question for the AE | Treat blanks as 0 |
| Low-confidence facts are treated as unknown | A guess never counts as evidence | Trust the model's output as-is |
| Mock the lookups; Skyvern and the LLM run live | Every mock returns the real source's shape and is labelled `[mock]`, so swapping in a vendor changes one function | Build every integration, or mock everything |
| Usage is first-party data, written to the fact store as it happens | Rescoring is free; the agent only runs for enrichment | The agent fetches usage on every run |
| Cache agent results by lead and prompt version, not config | Config changes are free; prompt changes invalidate stale facts | Call Skyvern on every run |
| Headcount isn't scored; it's an optional routing exception | A small team in a big company can have tiny volume, but landing one can be worth it, so it's a switch to backtest, not a weight | Company size as a fit signal |
| A library plus a CLI | `score_signup()` is the interface; HTTP is just a transport | A FastAPI service |
| A shadow verdict from Claude, shown but never used to route | Measure agent judgment against the rules before trusting it with routing | Let the agent route |

## Usage

Product usage (first successful run, saved credentials, weekly run trend) is our own first-party
data, so the agent never fetches it. Usage facts are written to the fact store as product events
happen, and every run reads them fresh. A new usage fact therefore rescores the lead in
milliseconds without calling the agent, so a self-serve lead can cross a minimum and move to an AE.
In the demo, `data/fixtures.json` stands in for the fact store.

## Strategic logo switch

An optional land-and-expand rule in `config/scoring.yaml` (`strategic_logo`). When it's on, a lead
from a very large company (at least `min_employees`, read from the employee count on its website)
goes to an AE even if it missed a minimum, because landing a first team inside a big organisation
can be worth it on its own. The route shows as `ae (strategic logo)`, and the output still says
which minimum was missed.

It's a separate rule, not a headcount score. Adding headcount to Fit wouldn't move a lead whose
Need fails, and it would blur what the scores mean. The argument is "worth an exception", not
"fits better", so the rule leaves fit, need, readiness and total untouched and only overrides the
route. It's **off by default** and should be backtested before it's turned on.

## Shadow verdict

After scoring, Claude makes its own independent routing call for each lead (`ae` or `self_serve`,
with a confidence, a short reason and key factors). It appears next to the rules' route in `run`,
`run --compare` and `one`, but **it never changes the route**: the rules still decide.

The verdict sees the signup and the agent's facts, but not the scores, minimums or route. If it
saw the rules' answer it would tend to agree, and the comparison would tell us nothing.

In production, both verdicts would be logged for every lead and compared against what actually
happened (call booked, pilot, contract) and against the backtest. If the agent's calls turn out
better, promote it: first for borderline leads near a minimum, then more widely. Five demo leads
prove nothing about which approach is better; they only show that the comparison works.

## Adding a new signal

Example: "Is the company hiring RPA engineers?"
1. A tool: Skyvern reads the careers page (or an MCP server) and returns what it found.
2. A fact name: `hiring_rpa_engineers`.
3. One line in `config/scoring.yaml` mapping it to a score.

No change to the scoring code. New evidence sources are cheap to add; what a fact is worth stays explicit and testable.

## What I'd do next

**What a sample of real signups showed.** It couldn't drive the prototype (no email domain, company
name or free text), but it showed where the gaps are:

- Most signups had unknown company size and industry, so Fit and Need can't be scored without enrichment.
- A large share gave a vague use case ("Something else" only, or every option ticked), so the main Fit signal is often empty.
- A run of identical rows (same answers, same week): a bot, one person signing up repeatedly, or a team onboarding. Hence the duplicate check.
- Most signups, including most of the ones that later converted, said the product was "for myself", so "Myself" can't be a knockout.

**Next steps.**

- Resolve personal emails through a person-enrichment vendor (the `resolve_person` mock shows the shape).
- Add an optional company website field to the signup form: the cheapest enrichment there is.
- Wire product events into the fact store, so each usage event triggers a rescore automatically (the scoring side already works; see Usage).
- Backtest on day-one data (fields as recorded at signup, not filled in later), and set the minimums and weights from it.
- Measure cost per enriched lead (one Skyvern task plus LLM tokens) and decide whether to run the agent on every lead or only near a minimum.

## Production path (not built)

The same `score_signup()` runs in production; only the caller and the storage change.

1. HubSpot form submission → webhook → a queue. A Skyvern read takes minutes, so the work runs async.
2. A worker calls `score_signup()`: it writes a form-only score straight away, then rescores after enrichment.
3. Results go to HubSpot contact properties: fit, need, readiness, total, route, flags, brief.
4. A HubSpot workflow assigns AE leads round-robin by capacity.
5. Product events (first run, saved credentials, volume) trigger a rescore.
6. Every fact is stored in a shared fact store (one row per fact, with evidence and fetched_at). Company facts are keyed by domain, so colleagues share them. The local cache stands in for this.
7. Monitoring: cost per lead, enrichment failure rate, agent latency, route mix, AE acceptance rate.

## Code tour

Start at `lead_scoring/pipeline.py` (`score_signup()`), the whole flow in one function. Then:
- `scoring.py`: the deterministic core (knockout, facts → signals, minimums, route). Pure functions, most of the tests.
- `agent/runner.py`: the bounded agent loop (limits, grace rule, fallback). `agent/tools.py` lists what it can call.
- `enrichment/mocks.py`: every mock, each with a DEMO / PRODUCTION docstring.
- `verdict.py`: the shadow verdict.

## Limitations

- Weights, minimums and benchmark spend figures are placeholders, not tuned on real data.
- Several inputs assume form fields the real signup form may not have (number of websites, current workflow, why now).
- Lookups (person, company, benchmarks, CRM, usage) are mocked; only Skyvern and Claude run live.
- Five demo leads show the system works, not that the scores are accurate. That needs a backtest on day-one data.

## Licence

MIT. See [LICENSE](LICENSE).
