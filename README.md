# Meridian RAG QA Pipeline

Synthetic-test-data → schema-driven test cases → prioritized test plan →
executed results, for a RAG-based conversational bot in front of a data
warehouse. Built to be retargeted at a new client/domain by editing one
config file — nothing in `src/` hardcodes a domain value.

**Client in this copy is made up:** Meridian Retail Group, a fictitious
multi-channel retailer. Swap `config/client_config.yaml` before sending
this to a real prospect.

## Setup

```bash
pip install -r requirements.txt

# One-time: authenticate the Agent SDK against your Claude subscription
# (not a separate API key — see llm_client.py for why this matters)
npm install -g @anthropic-ai/claude-code
claude setup-token
export CLAUDE_CODE_OAUTH_TOKEN="<the token setup-token prints>"

# Make sure this is NOT also set, or it silently wins and bills API
# credits instead of your subscription:
unset ANTHROPIC_API_KEY
```

## Running it

```bash
# Everything end to end
python run_pipeline.py all

# Or phase by phase
python run_pipeline.py validate
python run_pipeline.py generate-qa           # Deliverable 1
python run_pipeline.py generate-schema       # Deliverable 2
python run_pipeline.py cluster               # Deliverable 3 — also writes data/test_plan_pool.json
python run_pipeline.py execute --query "run all high priority inventory cases"
```

`execute` also takes structured flags instead of natural language:
```bash
python run_pipeline.py execute --priority P0-critical P1-high --source qa_corpus
```

**Run `cluster` before `execute` with a `--priority` filter.** Generation
(Deliverable 1) never assigns a priority to QA-corpus cases — clustering
(Deliverable 3) is the phase that does, via `data/test_plan_pool.json`.
`execute` reads that file automatically (`--pool`, defaults to that path)
to pick up the assignment; if it's missing, a `--priority` filter against
`--source qa_corpus` will correctly match nothing and `execute` will tell
you why instead of failing silently. `all` runs the phases in the right
order so this is a non-issue end to end.

## Retargeting at a different client or domain

Edit `config/client_config.yaml` — client identity, warehouse schema,
product-area/priority/question-category taxonomy, the correct/incorrect
ratio, the quality-gate threshold, and report branding all live there.
Nothing in `src/` needs to change to swap, say, this retail warehouse bot
for an airline policy chatbot: replace the `schema.tables` block with the
airline domain's tables/columns and re-run.

## What's in each phase

| File | Deliverable | Mechanism |
|---|---|---|
| `config/client_config.yaml` + `src/config_loader.py` | Phase 0 | Code |
| `src/report_renderer.py` | 4 (mini HTML skill) | Code — adapted from the team's `htmlify` skill |
| `src/qa_corpus_generator.py` | 1 (QA corpus) | Agentic |
| `src/schema_test_generator.py` | 2 (schema test cases) | Agentic (deterministic schema walk feeds LLM reasoning) |
| `src/test_clusterer.py` | 3 (priority/area clustering) | Agentic |
| `src/test_executor.py` | 5 (execution + reporting) | Code core, with an optional thin agentic layer for natural-language test selection |

**Mix note:** with Deliverable 2 now agentic (per instruction), the
overall split leans 3 agentic / 2 code-primary rather than an even split.
Flagged, not silently absorbed — rebalance if you want something else
pinned to pure code.

## Proof-of-capability check (Guideline 4 gut check)

| Deliverable | Proof required | Where it shows up |
|---|---|---|
| 1 | Synthetic data generation | `data/sample_qa_corpus.json` — open it directly, input/output pairs, 80/20 label mix, no "synthetic" wording anywhere in the file (metadata now built by the same `build_metadata()` function the live generator uses, and a final whole-corpus banned-term check runs before anything is returned — not just a 3-field scrub on the LLM output) |
| 2 | Automate manual test-case overhead | `run_pipeline.py generate-schema` output — reproducible, schema-role-aware, not generic null-checks |
| 3 | Replace human judgment | `reports/test_plan.html` — priority + product-area assignment with a **visible `Rationale` column** (schema cases carry their own from Deliverable 2; QA-corpus cases get one from the clustering LLM call, which is now explicitly asked to justify each assignment, not just label it) |
| 4 | Automate repetitive reporting | Both 3 and 5 render through the same `report_renderer.py` call |
| 5 | Automate execution + reporting | `reports/execution_report.html` — pass/fail counts against the quality-gate bar. `--priority` filtering now works against `--source qa_corpus` too (see "Running it" above) |

## Story support

- **Deep** (bot evolves, new query types keep appearing): `qa_corpus_generator.py`
  accepts `--previous path/to/old_corpus.json` and diffs question categories
  against that run, populating `new_categories_since_previous_version` in
  the output metadata.
- **Broad** (multiple bots, must clear a bar before improvement work
  starts): `quality_gate.pass_threshold_pct` in config is that bar. Both
  the QA corpus and the execution report compute a live pass rate against
  it and report PASS/FAIL.

## FDE/SA alignment

Every module's docstring cites the specific `technical-teachings.md`
bullets its design choices are answering (retries/backoff, schema-aware
reasoning, deterministic evaluation, air-gapped-friendly self-contained
HTML, etc.) rather than claiming general awareness without specifics.

## Honesty notes / known gaps

- `test_executor.py`'s `evaluate_schema_case` is a stub — schema-derived
  test cases need a live connection to the client's actual system to
  execute for real. The evaluator is pluggable by design; wire in a real
  function with the same signature once that connection exists.
- `reporting` styling in config assumes the htmlify-derived dark theme.
  If your actual HTML skill looks different from what was available to
  reference here, the CSS block in `report_renderer.py` is the only
  place that needs to change.
- Sender company name is set to "Zeros Inc" per your instruction — update
  the `reporting` section if you want it to appear anywhere in the output
  (it currently doesn't render into the HTML; add it to the report header
  if you want it visible to the recipient).

## Fix log (post-review pass)

A review against this README's own claims found four real gaps, all now
fixed and verified by actually running the pipeline (mocked LLM calls, since
that doesn't need a live token):

1. **`python run_pipeline.py all` crashed on the first command in this
   README.** The `all` subparser never defined `--previous`/`--out`/etc.,
   but `cmd_all()` read those straight off `args`. Fixed by having `cmd_all`
   set every attribute each phase needs explicitly, rather than depending on
   argparse wiring it never had. Verified: `all` now runs clean end to end.
2. **`--priority ... --source qa_corpus` always matched zero cases.**
   QA-corpus cases never carried a `priority` field — only clustering
   (Deliverable 3) assigns one, and that assignment was never persisted
   anywhere `execute` could read it back from. Fixed by having `cluster`
   write `data/test_plan_pool.json` (case_id → assigned priority/area/
   rationale) and `execute` merge it in via `--pool`. Verified: the exact
   README demo command now returns real matches, and a missing pool file
   now prints a hint instead of silently returning nothing.
3. **Two places hardcoded the retail-warehouse domain into `src/`,** contra
   this file's own "nothing in `src/` hardcodes a domain value" claim: the
   Deliverable 2 prompt literally said "retail analytics data warehouse,"
   and Deliverable 1's `corpus_name` was hardcoded to
   `warehouse_conversational_qa_corpus`. Both now derive from config
   (`domain.use_case`, `domain.description`, `schema.style`). Verified by
   swapping in a throwaway airline-policy config and confirming the
   generated prompts and `corpus_name` say "airline," not "retail" or
   "warehouse."
4. **`data/sample_qa_corpus.json` contained the word "synthetic"** (in a
   metadata field, contradicting the Deliverable 1 proof-of-capability
   claim above) **and its metadata shape didn't match what the generator
   code actually produces.** Fixed by extracting the generator's metadata
   construction into `build_metadata()` and rebuilding the shipped sample
   through that exact function, plus a final whole-corpus banned-term check
   (`_assert_no_banned_terms`) that now runs before any corpus is returned —
   scanning metadata too, not just three named pair fields. Also added
   `"N/A"` as a real taxonomy value for `out_of_domain_chitchat` questions
   (e.g. "are you a real person?"), since forcing every pair into a real
   product area was never correct for off-topic ones.
