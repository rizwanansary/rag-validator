"""
Phase 4 / Deliverable 3 — Agentic clustering by priority and product area.

Pools the QA corpus (Deliverable 1) and schema test cases (Deliverable 2),
uses the LLM to assign/confirm priority and product area against the
config's taxonomy where a case doesn't already carry one, groups the
result, and renders the HTML test plan via report_renderer.py.

This is the deliberate "replace human judgment" proof of capability —
the judgment call being replaced is a human triaging a raw test-case
backlog into a prioritized plan by product area.

FDE/SA references (technical-teachings.md):
  - "Translate desired business outcomes into measurable technical
    behaviors and acceptance criteria." (Evaluation and Benchmarking)
  - "Define quality gates that must pass before promotion to later
    environments." (Evaluation and Benchmarking) — the Broad story's
    "bar" a bot must clear.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from config_loader import Config, load_config
from llm_client import LLMCallError, call_llm_json
from report_renderer import StatCard, render_html_report


def _pool_cases(qa_corpus: dict[str, Any], schema_cases: dict[str, Any]) -> list[dict[str, Any]]:
    pool: list[dict[str, Any]] = []

    for pair in qa_corpus.get("qa_pairs", []):
        pool.append(
            {
                "case_id": pair["id"],
                "source": "qa_corpus",
                "summary": pair["user_question"],
                "product_area": pair.get("product_area"),
                "priority": None,  # QA pairs don't carry priority yet — needs agentic assignment
                "status_hint": "pass" if pair["is_correct"] else "fail",
                "rationale": None,  # filled by _assign_missing_labels below
            }
        )

    for case in schema_cases.get("schema_test_cases", []):
        pool.append(
            {
                "case_id": case["test_id"],
                "source": "schema_test_cases",
                "summary": f"{case['table']}.{case['column']}: {case['test_type']}",
                "product_area": None,  # schema cases don't carry product_area — needs assignment
                "priority": case.get("priority_hint"),
                "status_hint": "not_run",
                # Deliverable 2 already produced a rationale for *why the test
                # case exists*. Carry it through rather than dropping it on
                # the floor — it's the visible-judgment proof this phase
                # exists to show.
                "rationale": case.get("rationale"),
            }
        )

    return pool


def _build_assignment_prompt(unassigned: list[dict[str, Any]], config: Config) -> str:
    return f"""You are triaging a backlog of test cases for "{config.bot_name}"
({config.client_name}'s conversational bot) into a prioritized test plan.
Domain: {config.domain_description}

For each case below, assign:
  - product_area: one of {config.product_areas}
  - priority: one of {config.priority_levels}
  - rationale: one plain-business-terms sentence on WHY you assigned that
    priority/area — this is what makes the assignment a visible judgment
    call rather than an opaque label, so don't skip it or make it generic.

Base your call on the case's summary and, for schema-derived cases, which
table/column it touches (customer-facing revenue and governance issues
should generally outrank descriptive/definitional ones).

CASES:
{json.dumps(unassigned, indent=2)}

Return a JSON array of objects with exactly: case_id, product_area, priority, rationale.
Return ONLY the JSON array. No prose, no markdown fences.
"""


def _assign_missing_labels(pool: list[dict[str, Any]], config: Config) -> list[dict[str, Any]]:
    needs_assignment = [
        {"case_id": c["case_id"], "summary": c["summary"]}
        for c in pool
        if c["product_area"] is None or c["priority"] is None
    ]
    if not needs_assignment:
        return pool

    prompt = _build_assignment_prompt(needs_assignment, config)
    try:
        assignments = call_llm_json(
            prompt, model=config.qa_generation_cfg["model"], max_tokens=4000,
            context=f"Deliverable 3: priority/area assignment for {len(needs_assignment)} cases",
        )
    except LLMCallError as e:
        raise LLMCallError(f"Priority/area assignment failed: {e}") from e

    by_id = {a["case_id"]: a for a in assignments}
    for case in pool:
        if case["case_id"] in by_id:
            assigned = by_id[case["case_id"]]
            if case["product_area"] is None:
                case["product_area"] = assigned.get("product_area", "Unassigned")
            if case["priority"] is None:
                case["priority"] = assigned.get("priority", config.priority_levels[-1])
            # Only overwrite rationale if this case didn't already have one
            # (schema cases carry their own from Deliverable 2 — that one's
            # more specific than a generic triage sentence, so it wins).
            if not case.get("rationale"):
                case["rationale"] = assigned.get("rationale")

    return pool


def build_test_plan(config: Config, qa_corpus: dict[str, Any], schema_cases: dict[str, Any]) -> dict[str, Any]:
    pool = _pool_cases(qa_corpus, schema_cases)
    pool = _assign_missing_labels(pool, config)

    by_area: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_priority: dict[str, int] = defaultdict(int)
    for case in pool:
        by_area[case["product_area"]].append(case)
        by_priority[case["priority"]] += 1

    return {
        "metadata": {
            "client_name": config.client_name,
            "total_cases": len(pool),
            "cases_by_priority": dict(by_priority),
            "product_areas_covered": sorted(by_area.keys()),
        },
        "cases_by_product_area": {area: cases for area, cases in by_area.items()},
        # Flat form, kept alongside the grouped view above so downstream
        # phases (Deliverable 5's executor) can look a case up by id without
        # re-deriving the grouping. This is also exactly what gets persisted
        # to data/test_plan_pool.json by write_pool_json().
        "flat_pool": pool,
    }


def write_pool_json(test_plan: dict[str, Any], output_path: str | Path) -> Path:
    """
    Persist the clustered pool (every case with its assigned priority,
    product_area, and rationale) to a data file, not just an HTML report.

    Why this needs to exist: Deliverable 3's LLM call is the only place
    priority/area get assigned to qa_corpus-sourced cases — the corpus
    itself never carries a priority. Without writing that assignment
    somewhere reusable, Deliverable 5 (execute) has no way to filter
    qa_corpus cases by priority; it would have to re-run the assignment
    LLM call itself, or silently match nothing. test_executor.py reads
    this file (via --pool) to pick up the assignment.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": test_plan["metadata"],
        "cases": test_plan["flat_pool"],
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


def render_test_plan_html(test_plan: dict[str, Any], config: Config, output_path: str | Path) -> Path:
    meta = test_plan["metadata"]

    stat_cards = [
        StatCard("Total Test Cases", str(meta["total_cases"])),
        StatCard("Product Areas", str(len(meta["product_areas_covered"]))),
    ]
    for level in config.priority_levels:
        count = meta["cases_by_priority"].get(level, 0)
        tone = "bad" if "critical" in level.lower() or "high" in level.lower() else "neutral"
        stat_cards.append(StatCard(level, str(count), tone=tone))

    # Flatten every case into one row-per-case list — the renderer derives
    # sortable columns, dimension filters (priority/product area/source),
    # search, and the glossary from this automatically.
    rows = []
    for area, cases in test_plan["cases_by_product_area"].items():
        for c in cases:
            rows.append(
                {
                    "case_id": c["case_id"],
                    "source": c["source"],
                    "product_area": area,
                    "priority": c["priority"],
                    "summary": c["summary"],
                    "status": c["status_hint"],
                    # report_renderer classifies a "rationale" key as a
                    # justification field automatically (highlighted cell) —
                    # this is what makes the priority/area assignment a
                    # visible judgment call instead of an opaque label.
                    "rationale": c.get("rationale") or "—",
                }
            )
    rows.sort(key=lambda r: config.priority_levels.index(r["priority"])
              if r["priority"] in config.priority_levels else 999)

    return render_html_report(
        title=f"{config.client_name} — Test Plan",
        subtitle=f"Clustered by priority and product area · {config.bot_name}",
        stat_cards=stat_cards,
        rows=rows,
        status_field="status",
        dimension_filter_fields=["priority", "product_area", "source"],
        footer_notes=[
            "Translate desired business outcomes into measurable technical behaviors and acceptance criteria.",
            "Define quality gates that must pass before promotion to later environments.",
        ],
        output_path=output_path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Cluster test cases into an HTML test plan (Deliverable 3).")
    parser.add_argument("--config", default="config/client_config.yaml")
    parser.add_argument("--qa-corpus", default="data/qa_corpus.json")
    parser.add_argument("--schema-cases", default="data/schema_test_cases.json")
    parser.add_argument("--out", default="reports/test_plan.html")
    parser.add_argument("--pool-out", default="data/test_plan_pool.json",
                         help="Where to persist the assigned priority/area pool for Deliverable 5 to reuse")
    args = parser.parse_args()

    config = load_config(args.config)
    qa_corpus = json.loads(Path(args.qa_corpus).read_text(encoding="utf-8"))
    schema_cases = json.loads(Path(args.schema_cases).read_text(encoding="utf-8"))

    test_plan = build_test_plan(config, qa_corpus, schema_cases)
    out_path = render_test_plan_html(test_plan, config, args.out)
    pool_path = write_pool_json(test_plan, args.pool_out)

    print(f"Test plan: {test_plan['metadata']['total_cases']} cases across "
          f"{len(test_plan['metadata']['product_areas_covered'])} product areas")
    print(f"Written to {out_path}")
    print(f"Assigned pool (for Deliverable 5 --pool) written to {pool_path}")


if __name__ == "__main__":
    main()
