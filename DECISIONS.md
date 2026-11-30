# How the design evolved

The README shows where this ended up. This file shows how it got there: what each part started as, what changed, and why. Most of the interesting decisions were changes of mind.

## 1. From an API endpoint to a library and a CLI
**Started:** a small service with one endpoint: send a signup, get a score back.
**Changed to:** a Python library with one function, `score_signup()`, and a CLI around it.
**Why:** enrichment takes minutes, so an endpoint means async jobs, polling and retries — real work that proves nothing in a prototype. The function is the actual interface; HTTP is a transport added in production. The README's production path shows where the webhook plugs in.

## 2. Agent as the whole system vs. agent as evidence-gatherer
**Started:** a fully deterministic, rules-only scorer.
**The challenge:** make the agent the core loop instead. Agents give more nuance, and new signals are just new tools. The counter-argument was that splitting work into narrow slices for an agent is an anti-pattern.
**Changed to:** the agent gathers evidence; code decides. Plus a **shadow verdict**: Claude makes its own independent routing call for every lead, shown next to the rules' route but never used to route.
**Why:** both sides had a point. Rules are auditable, backtestable and cheap to tune; agent judgment may capture things rules miss. Rather than settle it by opinion, run both and measure against outcomes. If the agent wins, promote it, starting with borderline leads.

## 3. The agent returns facts, never scores
**Why:** if the agent produced scores, changing a weight would mean rerunning it, and results wouldn't be reproducible. Facts (with evidence and confidence) are stored once; config turns them into scores instantly. `score` and `route` are deliberately not agent tools, so the agent can't adjust inputs until it gets the answer it "wants".

## 4. Headcount: left out, then made a switch
**Started:** company size deliberately excluded. A small team inside a big company can have tiny volume.
**The pushback:** big companies are hard to get into, so landing even a small team can be worth an AE's time (land and expand).
**Changed to:** headcount still isn't scored, but there's an optional **strategic logo** rule in config. When it's on, a very large company goes to an AE even if it missed a minimum, flagged so the AE knows it's an exception.
**Why:** adding headcount to Fit wouldn't move a lead whose Need fails, and it would blur what the scores mean. The real argument is "worth an exception", not "fits better". It's off by default: backtest it, then decide.

## 5. "Myself" stopped being a knockout
**Started:** knock out anyone using the product for themselves, for school or for research.
**Changed to:** knock out only School and Research.
**Why:** a sample of real signups showed most signups, including most of the ones that converted, chose "Myself". A founder automating "for myself" is often the whole company. Knocked-out leads aren't dropped either: they go straight to self-serve, just without an agent call.

## 6. Usage moved out of the agent
**Started:** a `get_product_usage` tool the agent called.
**Changed to:** usage facts are written to the fact store as product events happen; every run reads them fresh.
**Why:** usage is first-party data: there's nothing to research. Rescoring is a pure function over stored facts, so it's free. What must never rerun on a usage event is the agent. This is how a self-serve lead crosses a minimum and moves up to an AE.

## 7. The cache became the fact store
**Considered:** dropping the cache as overkill for a prototype.
**Kept, simplified:** one file per lead.
**Why:** it's what makes "change the config, re-rank instantly, no agent calls" possible, and it's a stand-in for the production fact store, which also serves auditing and backtesting.

## 8. Scope cuts
- **Synthetic leads instead of the sample CSV.** The sample had no email domain, company or free text, so the agent had nothing to research. It was used to find the gaps instead.
- **No LinkedIn scraping.** Personal emails are resolved by a `resolve_person` tool, mocked here and backed by a person-enrichment vendor in production.
- **Mock the lookups; run Skyvern and Claude live.** The two live calls are the ones the design is about. Every mock returns the real source's shape, is labelled `[mock]` in the trace, and has a `DEMO:` / `PRODUCTION:` docstring.
- **Template AE brief** instead of an LLM-written one: it can't invent anything, and it doesn't test the scoring design.

## 9. Bounding the agent
**Started:** a tool-call limit only.
**Problem:** after the budget ran out, extra tool calls got a "submit now" reply that didn't count as a call, so a model that ignored it could loop until the timeout.
**Changed to:** three limits (tool calls, LLM turns, wall clock), plus a grace rule: once the budget is spent, the agent gets one turn to submit its facts; anything else ends the run as partial. Any failure falls back to a form-only score, flagged. A lead is never dropped.
