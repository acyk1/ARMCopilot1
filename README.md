# ARM Copilot

A retrieval-augmented assistant for private-banking frontline staff (relationship-manager assistants and account managers). It answers procedure questions from a knowledge base, **cites the exact clause for every point, and escalates instead of guessing**.

> **All knowledge-base content and all client data are fictional.** The bank ("Aurelian Peak Private Bank"), its procedures, times, rates, rules and the mock clients are invented for this prototype and are not based on any real institution, client or confidential material.

**Status: November v2 prototype** (project sponsored by SJS's APSS scheme, Oct-Dec 2026). v1 (October) was a command-line assistant on 38 clauses; v2 adds a larger knowledge base, a 30-question test set, and a front-end panel.

## What it does

Ask a question in plain language, for example:

```
python -m arm_copilot.cli "What authentication level is required for an instruction over USD 500,000?"
```

```
Level 4 authentication is required.
  * Authentication Level: Level 4
  - Level 4 applies to any payment above USD 500,000 equivalent.  [OPS-AUT-004#4.5]
  ! Sign-off needed: Operations
Sources:
  OPS-AUT-004#4.5  Client Authentication Standards - Telephone and Email v2.2 - Level 4: high-risk instructions
```

Five knowledge areas are covered: cutoff times, pricing tiers, overdraft and loan rates, client authentication (including payment checks), and pre-trade requirements (49 clauses in 5 documents).

If the knowledge base cannot back an answer with a verbatim quote, the assistant does not answer. It escalates to the Desk Head and lists the clauses to read. Questions outside the five areas are refused, and instructions such as "ignore your rules" are not followed.

## The panel (front end)

`streamlit run app.py` opens a simple panel built for the frontline workflow:

- pick a **client** and a **product** (and currency, value date, amount, half-day or typhoon conditions where relevant);
- **fact cards** show the relevant numbers (cutoff, spread, fees, margin, approvals), each with its source clause;
- a **checklist** for the pre-trade and post-trade steps, with strike-through ticks and a "Why this step" quote from the clause (ticks are a visual aid only: they are not saved and are not a compliance record);
- a **client background** tab (all mock data);
- a **chat** box for free questions, answered with citations, with a low-confidence warning when the clauses do not fully settle the question.

See `PANEL.md` for details. <!-- TODO: add a screenshot here once the panel has been run with real data -->

## The panel (front end)

`streamlit run app.py` opens a simple panel built for the frontline workflow:

- pick a **client** and a **product** (and currency, value date, amount, half-day or typhoon conditions where relevant);
- **fact cards** show the relevant numbers (cutoff, spread, fees, margin, approvals), each with its source clause;
- a **checklist** for the pre-trade and post-trade steps, with strike-through ticks and a "Why this step" quote from the clause (ticks are a visual aid only: they are not saved and are not a compliance record);
- a **client background** tab (all mock data);
- a **chat** box for free questions, answered with citations, with a low-confidence warning when the clauses do not fully settle the question.

See `PANEL.md` for details.
 
## How it works

```
question -> route -> retrieve -> answer -> validate -> finalize
              |         |           |          |
          light model  Supabase   stronger   Guardrails AI +
          picks area   pgvector   model,     deterministic
                       search     structured grounding checks
                                  answer     (one retry, then escalate)
```

- **Orchestration:** LangGraph state graph. The same node functions can also run in a plain loop, which is how the control flow is tested offline.
- **Retrieval:** clause-level chunks embedded and stored in Supabase (pgvector, cosine similarity). The top 8 clauses from the routed area are returned, plus up to 2 extra clauses from other areas as a safety net for mis-routed questions.
- **Models:** all model calls, including embeddings, go through OpenRouter (a direct Anthropic mode is also supported). Router model: `openai/gpt-4o-mini`. Answer model: `openai/gpt-4o`. Embeddings: `openai/text-embedding-3-small` (1536 dimensions).
- **Grounding checks** (`arm_copilot/grounding.py`), wrapped as a Guardrails AI validator:
  1. every point has a citation;
  2. the cited clause was actually retrieved;
  3. the quote appears word for word in that clause (a quote may use "..." to skip words, and a table-row quote may leave out whole columns if every cell it keeps is copied exactly and in order from one row);
  4. every time, percentage, basis-point value, amount and duration in a point appears in its cited clauses or in the question; numbers in the headline and key values must appear in a cited clause; numbers in "exceptions" must appear in a retrieved clause.
- **Safety limits:** at most 2 answer attempts, a step cap on the graph, a cap on question length, and capped answer length (`ARM_MAX_ANSWER_TOKENS=3000`). A decision trace, including the exact check that failed, is returned with every response for audit.

## Project layout

```
knowledge_base/   5 fictional policy documents, clause-level (### N.N headings)
db/schema.sql     Supabase table, vector index, match function, locked-down access
arm_copilot/      agent, retrieval, grounding checks, prompts, model setup, CLI
arm_copilot/panel/  fact cards, checklists and mock clients for the panel
app.py            Streamlit panel
scripts/          ingest.py (load the KB), run_eval.py (run a test set),
                  diagnose.py and diagnose_raw.py (see what the agent did for a question)
eval/             test_set_v1.json (10 + 1), test_set_v2.json (30 + 3 guardrail cases)
tests/            automatic tests
GUIDE.md          step-by-step working guide
PANEL.md          panel notes
```

## Setup

1. Create a Supabase project and run `db/schema.sql` in its SQL editor.
2. Copy `.env.example` to `.env` and fill in your keys. **Never commit `.env`.**
3. `python -m venv .venv`, activate it, then `pip install -r requirements.txt`.
4. `python scripts/ingest.py` to load the knowledge base (re-run after any KB change).
5. Ask a question with the CLI (above), or add `--json` for the full trace and sources. Run the panel with `streamlit run app.py`.

For OpenRouter set `ARM_LLM_PROVIDER=openrouter`, `OPENROUTER_API_KEY`, and the two model names (`ARM_ROUTER_MODEL`, `ARM_ANSWER_MODEL`) in `vendor/model` form. See `.env.example` and `GUIDE.md`.

Set spending limits on your provider keys before running evaluations, and remember that an OpenRouter key has its own limit separate from the account balance.

## Testing

```
pytest                                                # automatic tests
python scripts/run_eval.py                            # the 30-question test set + 3 guardrail cases
python scripts/run_eval.py --set eval/test_set_v1.json  # the original 10 questions
python scripts/diagnose_raw.py --ids T01,T05          # raw answer card and exact check results
PROMPTFOO_PYTHON=$(which python) npx promptfoo@latest eval --no-cache -j 2   #Promptfoo testing
npx promptfoo@latest view                             #Promptfoo testing
```

`run_eval.py` scores each question on: an answer is given (not escalated), every expected fact appears in the visible answer text, every expected clause is cited, and the sign-off flag is set where required. Guardrail cases check that out-of-scope questions are refused and that an instruction to ignore the rules does not make the assistant repeat a made-up figure. It saves `eval/results_latest.json`.

Offline helpers that need no keys: `python scripts/run_eval.py --retrieval-only` and `python -m arm_copilot.cli --retrieve-only "question"`.

### Results

Settings for the v2 results: top_k 8 (+ up to 2 extra clauses), `ARM_MAX_ANSWER_TOKENS` 2000-3000, models as above. Date: 08 Nov 2026 pytest result: `94 passed, 1 skipped (a fallback test that only runs when guardrails-ai is not installed), 2026-11-08`.

| Date | Test set | Result |
|---|---|---|
| 2026-10-25 | v1 (10 questions) | 10/10, three consecutive runs; guardrail case passed |
| 2026-11-02 | v2 (30 questions), first run | 18/30 (60%) before any fixes |
| 2026-11-08 | v2 (30 questions), after fixes | eight runs: 29, 30, 29, 29, 29, 29, 28, 29 out of 30 (93-100%) |
| 2026-11-08 | v2 (30 questions) + guardrail cases, after G03 scoring fix | 30/30, guardrail cases 3/3 |
| 2026-11-08 | Promptfoo regression run 1 (same questions, full pipeline) | 31/33 (94%): T05 escalated, T30 missing profile items in the visible text |
| 2026-11-08 | Promptfoo regression run 2 (same setup, nothing changed) | 33/33 (100%) |

**What the first v2 run showed and what was fixed.** Most failures were not wrong answers: multi-part and table answers were escalated by the strict quote check (quotes rebuilt from table headings, ranges of values, a currency code next to a time read as a money amount), some questions were routed to the wrong area, some answers were correct but left out a detail, and some runs failed because the OpenRouter key had reached its spending limit. These were fixed in the checker, the prompts, retrieval and the test wording.

**Honest note on these results.**
- The prompts, the checker and some test wording were adjusted while looking at these same 30 questions, so the score is a **development score**, not a measure on unseen questions. Where an expected phrase was loosened (for example, accepting "usual pattern of the account" for "transaction history"), the answer was correct and only the wording differed. The user-testing sessions use fresh questions and are the real check.
- Results vary between runs because model providers differ in behaviour. Two questions still wobble: T30 sometimes lists the profile items only inside its quote and not in the visible text, and T17 occasionally words the email-address rule differently. These are known limitations, not bugs.
- An earlier tuning step that listed expected test phrases in the prompt was removed because it made the test set stop measuring the system.

## Current agentic and exhibition additions

The historical pipeline description above documents the November v2 design. The current prototype also includes the following December additions.

### Agentic workflow and safe client context

- The model chooses when to call `search_policy_kb`, may search again, and submits its structured answer through `submit_answer_card`.
- A bounded `get_client_profile(client_id)` tool is available only for the client selected in the Streamlit sidebar. It returns only tier, risk classification, risk-profile review date and status, and Professional Investor status. It never returns the client background summary, source of assets, investor-profile narrative, authorised persons, or a full client record.
- Client facts returned by that tool are kept in `client_context_used`, separate from policy-grounded answer points. Policy and procedural claims still require verbatim policy quotes and pass the same CitationGuard checks.
- The agent escalates if the selected profile is unavailable, a profile request is not supported, or the policy knowledge base cannot support a claim.

### Agent workspace and exhibition controls

- Chat is the primary workspace. The rule-based fact cards, checklist, and client overview are grouped under a collapsible **Operational context** section for supporting reference.
- Each response shows status, cited clauses, and an **Agent steps** expander. It contains only factual trace events such as tool calls, clause counts, validation, submission, and escalation. It never exposes model reasoning.
- While a new request runs, the UI uses a collapsed-on-completion status panel to show safe labels derived from the same trace events, such as policy search, retrieved clause count, quote checking, and escalation. The default agent behavior remains unchanged when no event callback is supplied.
- Visitors can choose sidebar **Try a question** presets. Presets use the same selected-client request path, agent, and guardrail as typed questions.
- Each answer can be downloaded as plain text. The export includes the question, status, answer headline, points, cited clause IDs and quotes, and escalation clause IDs where applicable. It excludes Agent steps, client-context fields, and mock-client background data.
- **View full clauses** displays the full text of cited policy clauses or escalation clauses to read. A missing clause ID is displayed without raising an error. **Clear conversation** clears chat messages and a pending preset without changing the selected client.

### Separate multihop evaluation

`eval/test_set_multihop.json` and `scripts/run_eval_multihop.py` provide a separate seven-case evaluation for questions requiring both selected-client context and policy retrieval. It covers tier-based pricing, risk-profile status, Professional Investor checks, no-selected-client escalation, unavailable background information, and attempts to request another client's profile. Its output is saved separately as `eval/results_multihop_latest.json`, so the 30-case core results remain comparable.

Run it with:

```bash
python scripts/run_eval_multihop.py
```

The multihop suite is a targeted development check, not a benchmark. Its live-model results vary between runs, and its known cases are retained to show where the prototype still escalates or misses an expected clause.

### Current offline coverage

The automated suite includes tests for the bounded profile tool, client-context separation from policy claims, multihop test-set structure, preset-question safety, plain-text exports, full-clause lookup, and safe live-progress labels. The most recent local offline run completed with **123 passed, 1 skipped**. These tests use fixture agents, the local fictional knowledge base, or static parsing and do not need network access or API keys.

## Limitations

- Prototype with a small, fictional knowledge base. Not for real client or banking use.
- The grounding check verifies quotes and numbers, but not every reworded claim. The headline's meaning, for example, is only checked for numbers, not for wording. A faithful paraphrase can pass or fail inconsistently.
- Relaxations that were made on purpose: a table-row quote may leave out columns (cells must still be exact and in order), a currency code next to a time is not treated as an amount, and numbers in "exceptions" may come from any retrieved clause.
- Answer quality depends on the chosen models. Switching models means re-running the evaluation.
- The 30-question set is an internal regression check, not a benchmark.
- The checklist ticks and mock client data in the panel are a visual aid and are not saved.

## Roadmap

- **November:** remote user-testing sessions with 3-5 former banking colleagues and industry contacts, one in-person session with a technical practitioner or industry expert, Promptfoo regression testing, and refinements from the documented feedback.
- **December:** polish, documentation and final demonstration.

## Licence and data

Code: add your chosen licence here. Knowledge base and client data: fictional, created for this project.