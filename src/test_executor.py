"""
Phase 5 / Deliverable 5 — Execute selected test cases, report outcomes.

Selection can come two ways:
  1. Structured CLI flags (code path): --priority, --product-area, --source
  2. A natural-language instruction (thin agentic path): --query "run all
     high priority inventory cases" gets parsed into the same structured
     filter via one small LLM call.

Execution itself is pluggable per case source:
  - qa_corpus cases: deterministic comparison of system_answer vs
    ground_truth_answer (both already known — no live bot to call yet).
  - schema_test_cases: marked NOT_RUN by default with a clear note, since
    running them for real requires a live connection to the client's
    actual system (warehouse, policy store, whatever the domain's source
    of truth is). A client can wire in a real evaluator function later
    without changing anything else in this module.

FDE/SA references (technical-teachings.md):
  - "Track evaluation results by prompt, model, retriever, tool
    configuration, and software version." (Evaluation and Benchmarking)
  - "Design operations so retries do not duplicate payments, tickets,
    messages, or other side effects." (Performance, Cost, and
    Reliability) — reflected in execution being idempotent/read-only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

from config_loader import Config, load_config
from llm_client import LLMCallError, call_llm_json
from report_renderer import StatCard, render_html_report

Evaluator = Callable[[dict[str, Any]], dict[str, Any]]


def evaluate_qa_pair(pair: dict[str, Any]) -> dict[str, Any]:
    """Deterministic: the pair already carries its own ground truth and label."""
    return {
        "case_id": pair["id"],
        "source": "qa_corpus",
        "status": "pass" if pair["is_correct"] else "fail",
        "detail": pair["ground_truth_answer"] if pair["is_correct"] else
                  f"Expected: {pair['ground_truth_answer']} | Got: {pair['system_answer']} "
                  f"| error_type: {pair.get('error_type')}",
    }


def evaluate_schema_case(case: dict[str, Any]) -> dict[str, Any]:
    """
    Stub evaluator: schema-derived cases require a live connection to the
    client's actual system to execute for real. Wire in a real function
    with this same signature once that connection exists — nothing else
    in this module needs to change.
    """
    return {
        "case_id": case["test_id"],
        "source": "schema_test_cases",
        "status": "not_run",
        "detail": f"{case['table']}.{case['column']} — {case['rationale']} "
                  f"(requires a live connection to the client's system to execute)",
    }


def _parse_nl_selection(query: str, config: Config) -> dict[str, Any]:
    """Agentic path: turn a natural-language instruction into structured filters."""
    prompt = f"""Parse this test-selection instruction into structured filters.

Instruction: "{query}"

Valid priority values: {config.priority_levels}
Valid product areas: {config.product_areas}
Valid sources: ["qa_corpus", "schema_test_cases"]

Return a single JSON object with keys: priority (list or null),
product_area (list or null), source (list or null). Use null for any
dimension the instruction doesn't constrain. Return ONLY the JSON object.
"""
    try:
        return call_llm_json(
            prompt, model=config.qa_generation_cfg["model"], max_tokens=500,
            context="Deliverable 5: parsing natural-language test selection",
        )
    except LLMCallError as e:
        raise LLMCallError(f"Could not parse natural-language selection: {e}") from e


def select_cases(
    pool: list[dict[str, Any]],
    *,
    priority: list[str] | None,
    product_area: list[str] | None,
    source: list[str] | None,
) -> list[dict[str, Any]]:
    selected = pool
    if priority:
        selected = [c for c in selected if c.get("priority") in priority]
    if product_area:
        selected = [c for c in selected if c.get("product_area") in product_area]
    if source:
        selected = [c for c in selected if c.get("source") in source]
    return selected


def _load_pool(
    qa_corpus_path: str, schema_cases_path: str, pool_path: str | None = None
) -> tuple[list[dict[str, Any]], bool]:
    """
    Loads full case objects from the raw corpus/schema-case files (so
    evaluators keep every original field — ground_truth_answer, rationale,
    etc.) and, if a clustering pool file is available, merges in the
    priority/product_area that Deliverable 3's LLM call assigned.

    Why the merge matters: qa_corpus.json never carries a priority — it's
    assigned during clustering (Deliverable 3), not generation (Deliverable
    1). Without this merge, every qa_corpus-sourced case has no priority at
    all, so any --priority filter against source=qa_corpus silently matches
    zero cases. Returns (pool, pool_file_found) so callers can tell the
    difference between "nothing matched" and "priority data was never
    available to match against."
    """
    pool: list[dict[str, Any]] = []
    if Path(qa_corpus_path).exists():
        qa = json.loads(Path(qa_corpus_path).read_text(encoding="utf-8"))
        for pair in qa.get("qa_pairs", []):
            item = dict(pair)
            item["source"] = "qa_corpus"
            pool.append(item)
    if Path(schema_cases_path).exists():
        sc = json.loads(Path(schema_cases_path).read_text(encoding="utf-8"))
        for case in sc.get("schema_test_cases", []):
            item = dict(case)
            item["source"] = "schema_test_cases"
            item["priority"] = item.get("priority_hint")
            pool.append(item)

    pool_found = bool(pool_path and Path(pool_path).exists())
    if pool_found:
        assigned = json.loads(Path(pool_path).read_text(encoding="utf-8"))
        by_id = {c["case_id"]: c for c in assigned.get("cases", [])}
        for item in pool:
            case_id = item.get("id") or item.get("test_id")
            match = by_id.get(case_id)
            if match:
                # The clustered assignment is authoritative — it's the
                # human-facing plan everyone downstream should be executing
                # against, not whatever raw priority_hint generation guessed.
                if match.get("priority") is not None:
                    item["priority"] = match["priority"]
                if match.get("product_area") is not None:
                    item["product_area"] = match["product_area"]

    return pool, pool_found


def execute(
    pool: list[dict[str, Any]],
    evaluators: dict[str, Evaluator],
) -> list[dict[str, Any]]:
    results = []
    for case in pool:
        evaluator = evaluators.get(case["source"])
        if evaluator is None:
            results.append({
                "case_id": case.get("id") or case.get("test_id"),
                "source": case["source"],
                "status": "error",
                "detail": f"No evaluator registered for source '{case['source']}'",
            })
            continue
        results.append(evaluator(case))
    return results


def render_execution_report(results: list[dict[str, Any]], config: Config, output_path: str | Path) -> Path:
    total = len(results)
    passed = sum(1 for r in results if r["status"] == "pass")
    failed = sum(1 for r in results if r["status"] == "fail")
    not_run = sum(1 for r in results if r["status"] == "not_run")
    pass_rate = round(100 * passed / total, 1) if total else 0.0
    gate_result = "PASS" if pass_rate >= config.pass_threshold_pct else "FAIL"

    stat_cards = [
        StatCard("Total Executed", str(total)),
        StatCard("Passed", str(passed), tone="good"),
        StatCard("Failed", str(failed), tone="bad" if failed else "neutral"),
        StatCard("Not Run (needs live env)", str(not_run)),
        StatCard(f"Pass Rate vs {config.pass_threshold_pct}% bar", f"{pass_rate}% — {gate_result}",
                  tone="good" if gate_result == "PASS" else "bad"),
    ]

    rows = [
        {"case_id": r["case_id"], "source": r["source"], "status": r["status"], "detail": r["detail"]}
        for r in results
    ]

    return render_html_report(
        title=f"{config.client_name} — Test Execution Report",
        subtitle=f"{config.bot_name} · quality gate threshold {config.pass_threshold_pct}%",
        stat_cards=stat_cards,
        rows=rows,
        status_field="status",
        dimension_filter_fields=["source", "status"],
        footer_notes=[
            "Track evaluation results by prompt, model, retriever, tool configuration, and software version.",
            "Design operations so retries do not duplicate payments, tickets, messages, or other side effects.",
        ],
        output_path=output_path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute selected test cases (Deliverable 5).")
    parser.add_argument("--config", default="config/client_config.yaml")
    parser.add_argument("--qa-corpus", default="data/qa_corpus.json")
    parser.add_argument("--schema-cases", default="data/schema_test_cases.json")
    parser.add_argument("--pool", default="data/test_plan_pool.json",
                         help="Clustering output (Deliverable 3) — supplies priority/area for qa_corpus cases")
    parser.add_argument("--out", default="reports/execution_report.html")

    parser.add_argument("--priority", nargs="*", default=None, help="Structured filter, e.g. --priority P0-critical P1-high")
    parser.add_argument("--product-area", nargs="*", default=None)
    parser.add_argument("--source", nargs="*", default=None, choices=["qa_corpus", "schema_test_cases"])
    parser.add_argument("--query", default=None, help="Natural-language selection, e.g. 'run all high priority inventory cases'")
    args = parser.parse_args()

    config = load_config(args.config)
    pool, pool_found = _load_pool(args.qa_corpus, args.schema_cases, args.pool)

    if args.query:
        filters = _parse_nl_selection(args.query, config)
        priority, product_area, source = filters.get("priority"), filters.get("product_area"), filters.get("source")
    else:
        priority, product_area, source = args.priority, args.product_area, args.source

    selected = select_cases(pool, priority=priority, product_area=product_area, source=source)
    if not selected:
        print("No test cases matched the given selection.")
        if priority and not pool_found:
            print(
                f"Hint: no pool file found at {args.pool}. qa_corpus cases only get a "
                f"priority once you run `cluster` (Deliverable 3) — it's the step that "
                f"assigns priority, generation doesn't. Run `cluster` first, or filter "
                f"--source schema_test_cases only if you're testing before clustering."
            )
        return

    evaluators = {"qa_corpus": evaluate_qa_pair, "schema_test_cases": evaluate_schema_case}
    results = execute(selected, evaluators)
    out_path = render_execution_report(results, config, args.out)

    passed = sum(1 for r in results if r["status"] == "pass")
    print(f"Executed {len(results)} cases — {passed} passed. Report: {out_path}")


if __name__ == "__main__":
    main()
