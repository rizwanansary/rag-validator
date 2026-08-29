"""
Phase 3 / Deliverable 2 — Agentic schema-based test case generator.

Per your instruction this phase is now agentic, not purely rule-based.
Split into two halves on purpose:

  1. Deterministic schema walk (code): mechanically extracts every
     table/column/role from config — no judgment involved, just
     traversal. This part is 100% reproducible and never touches the LLM.

  2. Agentic reasoning (LLM): for each column, asks the model to reason
     about what test cases actually matter given its role and business
     context (e.g. a money column needs precision/negative-value/refund
     edge cases; a foreign key needs orphan-row/referential-integrity
     cases; a categorical column needs invalid-enum/case-sensitivity
     cases) — the part a fixed rulebook can't fully anticipate.

FDE/SA references (technical-teachings.md):
  - "Recognize common algorithmic patterns and apply them in practical
    coding tasks." — the deterministic walk.
  - "Work effectively with undocumented APIs, inconsistent schemas,
    dirty data, and unfamiliar codebases." — the reasoning step is what
    you'd want an FDE doing by hand against a client's real (messier)
    schema.
  - "Use typed tool contracts and validate tool inputs and outputs."
    (Agent Architecture and Tool Use) — reflected in the validation pass.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from config_loader import Config, load_config
from llm_client import LLMCallError, call_llm_json

REQUIRED_CASE_FIELDS = ["test_id", "table", "column", "test_type", "rationale", "priority_hint"]


def _walk_schema(config: Config) -> list[dict[str, Any]]:
    """Deterministic code: flatten every column into a list of dicts. No judgment here."""
    flattened = []
    for table_name, table_def in config.tables.items():
        for col_name, col_def in table_def.get("columns", {}).items():
            flattened.append(
                {
                    "table": table_name,
                    "table_kind": table_def.get("kind"),
                    "column": col_name,
                    "type": col_def.get("type"),
                    "role": col_def.get("role"),
                    "references": col_def.get("references"),
                    "values": col_def.get("values"),
                }
            )
    return flattened


def _build_prompt(flattened_columns: list[dict[str, Any]], config: Config) -> str:
    priority_levels = config.priority_levels
    columns_json = json.dumps(flattened_columns, indent=2)
    schema_style = config.raw.get("schema", {}).get("style", "the data schema")

    return f"""You are an FDE reasoning about what data-quality test cases matter for
{config.client_name}'s domain — {config.domain_description} — before a
conversational bot ("{config.bot_name}") is trusted to answer questions
against it. The underlying data is a {schema_style}. Below is the flattened
column list (table, column, type, role, foreign-key reference if any,
allowed values if categorical).

COLUMNS:
{columns_json}

For each column, decide whether it warrants one or more test cases based on
its role — not a generic "not null" check for every column, but the specific
thing that would actually break a query against this data or a bot's answer:
  - role=pk: uniqueness / duplicate-key cases
  - role=fk: orphan-row / referential-integrity cases (rows whose FK value
    has no matching parent row)
  - role=money: precision (rounding), negative-value handling, refund/return
    edge cases where amounts should net to zero
  - role=categorical: invalid/out-of-set values, case-sensitivity mismatches
  - role=pii: access-control / masking test cases (this column must never be
    returned in an aggregate-only bot response)
  - role=date: out-of-range or future-dated values, fiscal-quarter boundary
    edge cases
  - role=measure: negative-value sanity checks where negative wouldn't
    make business sense (e.g. quantity_on_hand < 0)

Use your judgment — not every column needs every category above, and some
columns deserve more than one case. Skip columns where no meaningful test
case applies rather than padding the list.

Return a JSON array. Each item must have exactly these fields:
{REQUIRED_CASE_FIELDS}

- test_id: short unique string like "TC-SCH-001"
- priority_hint: one of {priority_levels} — your judgment call on how
  severe a failure of this case would be for the bot's trustworthiness
- rationale: one sentence on why this case matters, in plain business terms

Return ONLY the JSON array. No prose, no markdown fences.
"""


def _validate(cases: list[dict[str, Any]]) -> None:
    if not isinstance(cases, list) or not cases:
        raise ValueError("Model did not return a non-empty JSON array of test cases.")
    seen_ids = set()
    for i, case in enumerate(cases):
        missing = [f for f in REQUIRED_CASE_FIELDS if f not in case]
        if missing:
            raise ValueError(f"Schema test case at index {i} is missing fields: {missing}")
        if case["test_id"] in seen_ids:
            raise ValueError(f"Duplicate test_id: {case['test_id']}")
        seen_ids.add(case["test_id"])


def generate_schema_test_cases(config: Config) -> dict[str, Any]:
    flattened = _walk_schema(config)  # deterministic
    prompt = _build_prompt(flattened, config)  # agentic step below

    try:
        cases = call_llm_json(
            prompt, model=config.schema_test_cfg["model"], max_tokens=8000,
            context=f"Deliverable 2: schema test cases for {len(flattened)} columns",
        )
    except LLMCallError as e:
        raise LLMCallError(f"Schema test case generation failed: {e}") from e

    _validate(cases)

    by_priority: dict[str, int] = {}
    for c in cases:
        by_priority[c["priority_hint"]] = by_priority.get(c["priority_hint"], 0) + 1

    return {
        "metadata": {
            "client_name": config.client_name,
            "columns_considered": len(flattened),
            "total_cases": len(cases),
            "cases_by_priority": by_priority,
            "generation_method": "deterministic schema walk + agentic reasoning per column",
        },
        "schema_test_cases": cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Deliverable 2 schema-based test cases.")
    parser.add_argument("--config", default="config/client_config.yaml")
    parser.add_argument("--out", default="data/schema_test_cases.json")
    args = parser.parse_args()

    config = load_config(args.config)
    result = generate_schema_test_cases(config)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    meta = result["metadata"]
    print(f"Wrote {meta['total_cases']} schema test cases to {out_path}")
    print(f"By priority: {meta['cases_by_priority']}")


if __name__ == "__main__":
    main()
