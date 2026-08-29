#!/usr/bin/env python3
"""
Single entrypoint for the whole pipeline. To retarget at a new client,
point --config at a different YAML file — nothing else changes.

Examples:
  python run_pipeline.py generate-qa       --config config/client_config.yaml
  python run_pipeline.py generate-schema   --config config/client_config.yaml
  python run_pipeline.py cluster           --config config/client_config.yaml
  python run_pipeline.py execute --query "run all high priority inventory cases"
  python run_pipeline.py all               --config config/client_config.yaml
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from config_loader import load_config, validate_schema_shape  # noqa: E402
import qa_corpus_generator  # noqa: E402
import schema_test_generator  # noqa: E402
import test_clusterer  # noqa: E402
import test_executor  # noqa: E402


def _phase_banner(step: int, total: int, title: str) -> None:
    # Plain print(), not the logger — this always shows regardless of log
    # level, and it's the thing to scan for when `all` looks quiet: which
    # phase is currently running, out of how many.
    print(f"\n{'=' * 60}\n[{step}/{total}] {title}\n{'=' * 60}", flush=True)


def cmd_validate(args):
    config = load_config(args.config)
    warnings = validate_schema_shape(config)
    print(f"Client: {config.client_name}")
    if warnings:
        print("Schema warnings:")
        for w in warnings:
            print(f"  - {w}")
    else:
        print("Schema shape OK.")


def cmd_generate_qa(args):
    config = load_config(args.config)
    corpus = qa_corpus_generator.generate_qa_corpus(config, previous_corpus_path=args.previous)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(__import__("json").dumps(corpus, indent=2), encoding="utf-8")
    print(f"QA corpus written to {out}")


def cmd_generate_schema(args):
    config = load_config(args.config)
    result = schema_test_generator.generate_schema_test_cases(config)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(__import__("json").dumps(result, indent=2), encoding="utf-8")
    print(f"Schema test cases written to {out}")


def cmd_cluster(args):
    import json
    config = load_config(args.config)
    qa_corpus = json.loads(Path(args.qa_corpus).read_text(encoding="utf-8"))
    schema_cases = json.loads(Path(args.schema_cases).read_text(encoding="utf-8"))
    plan = test_clusterer.build_test_plan(config, qa_corpus, schema_cases)
    out = test_clusterer.render_test_plan_html(plan, config, args.out)
    pool_out = test_clusterer.write_pool_json(plan, args.pool_out)
    print(f"Test plan written to {out}")
    print(f"Assigned pool written to {pool_out}")


def cmd_execute(args):
    config = load_config(args.config)
    pool, pool_found = test_executor._load_pool(args.qa_corpus, args.schema_cases, args.pool)
    if args.query:
        filters = test_executor._parse_nl_selection(args.query, config)
        priority, product_area, source = filters.get("priority"), filters.get("product_area"), filters.get("source")
    else:
        priority, product_area, source = args.priority, args.product_area, args.source
    selected = test_executor.select_cases(pool, priority=priority, product_area=product_area, source=source)
    if not selected:
        print("No test cases matched the given selection.")
        if priority and not pool_found:
            print(
                f"Hint: no pool file found at {args.pool}. qa_corpus cases only get a "
                f"priority once you run `cluster` first — generation doesn't assign one."
            )
        return
    evaluators = {"qa_corpus": test_executor.evaluate_qa_pair, "schema_test_cases": test_executor.evaluate_schema_case}
    results = test_executor.execute(selected, evaluators)
    out = test_executor.render_execution_report(results, config, args.out)
    print(f"Executed {len(results)} cases. Report: {out}")


def cmd_all(args):
    """
    Runs every phase end to end. Deliberately does NOT rely on the `all`
    subparser defining every flag the individual phase commands read off
    `args` (it doesn't, and shouldn't have to — a bare `run_pipeline.py all`
    should just work with sane defaults). Instead this sets every attribute
    each cmd_* needs right before calling it, so it's self-contained and
    doesn't silently depend on argparse wiring elsewhere in this file.

    Prints a numbered banner before each phase and a timing summary after —
    with two LLM-backed phases in a row (generate-qa, generate-schema) each
    potentially running for minutes, knowing which phase is CURRENTLY
    running (not just that the process is alive) is the main thing that was
    missing when this looked stuck. See src/llm_client.py for the
    per-request progress logging (heartbeats, SDK retry visibility, token
    usage) underneath each of these.
    """
    run_start = time.monotonic()
    TOTAL_PHASES = 5

    _phase_banner(1, TOTAL_PHASES, "Validate config/schema")
    cmd_validate(args)

    total_pairs = load_config(args.config).qa_generation_cfg["total_pairs"]
    _phase_banner(2, TOTAL_PHASES, f"Deliverable 1 — generate {total_pairs} QA pairs (LLM call, can take minutes for a large count)")
    t0 = time.monotonic()
    args.previous = getattr(args, "previous", None)
    args.out = "data/qa_corpus.json"
    cmd_generate_qa(args)
    print(f"[phase 2/{TOTAL_PHASES} done in {time.monotonic() - t0:.1f}s]")

    _phase_banner(3, TOTAL_PHASES, "Deliverable 2 — generate schema test cases (LLM call)")
    t0 = time.monotonic()
    args.out = "data/schema_test_cases.json"
    cmd_generate_schema(args)
    print(f"[phase 3/{TOTAL_PHASES} done in {time.monotonic() - t0:.1f}s]")

    _phase_banner(4, TOTAL_PHASES, "Deliverable 3 — cluster & triage into test plan (LLM call + rendering)")
    t0 = time.monotonic()
    args.qa_corpus = "data/qa_corpus.json"
    args.schema_cases = "data/schema_test_cases.json"
    args.out = "reports/test_plan.html"
    args.pool_out = "data/test_plan_pool.json"
    cmd_cluster(args)
    print(f"[phase 4/{TOTAL_PHASES} done in {time.monotonic() - t0:.1f}s]")

    _phase_banner(5, TOTAL_PHASES, "Deliverable 5 — execute & report (no LLM call, pure code)")
    t0 = time.monotonic()
    args.query = None
    args.priority = None
    args.product_area = None
    args.source = None
    args.pool = "data/test_plan_pool.json"
    args.out = "reports/execution_report.html"
    cmd_execute(args)
    print(f"[phase 5/{TOTAL_PHASES} done in {time.monotonic() - t0:.1f}s]")

    print(f"\n{'=' * 60}\nAll phases complete in {time.monotonic() - run_start:.1f}s total.\n{'=' * 60}")


def main():
    parser = argparse.ArgumentParser(description="Meridian RAG QA pipeline")
    parser.add_argument("--config", default="config/client_config.yaml")
    sub = parser.add_subparsers(dest="command", required=True)

    p_validate = sub.add_parser("validate", help="Validate config/schema shape")

    p_qa = sub.add_parser("generate-qa", help="Deliverable 1: generate QA corpus")
    p_qa.add_argument("--previous", default=None)
    p_qa.add_argument("--out", default="data/qa_corpus.json")

    p_schema = sub.add_parser("generate-schema", help="Deliverable 2: generate schema test cases")
    p_schema.add_argument("--out", default="data/schema_test_cases.json")

    p_cluster = sub.add_parser("cluster", help="Deliverable 3: cluster into HTML test plan")
    p_cluster.add_argument("--qa-corpus", default="data/qa_corpus.json")
    p_cluster.add_argument("--schema-cases", default="data/schema_test_cases.json")
    p_cluster.add_argument("--out", default="reports/test_plan.html")
    p_cluster.add_argument("--pool-out", default="data/test_plan_pool.json",
                            help="Where to persist assigned priority/area for Deliverable 5 to reuse")

    p_exec = sub.add_parser("execute", help="Deliverable 5: execute selected cases")
    p_exec.add_argument("--qa-corpus", default="data/qa_corpus.json")
    p_exec.add_argument("--schema-cases", default="data/schema_test_cases.json")
    p_exec.add_argument("--pool", default="data/test_plan_pool.json",
                         help="Clustering output (Deliverable 3) — supplies priority/area for qa_corpus cases")
    p_exec.add_argument("--out", default="reports/execution_report.html")
    p_exec.add_argument("--priority", nargs="*", default=None)
    p_exec.add_argument("--product-area", nargs="*", default=None)
    p_exec.add_argument("--source", nargs="*", default=None, choices=["qa_corpus", "schema_test_cases"])
    p_exec.add_argument("--query", default=None)

    p_all = sub.add_parser("all", help="Run every phase end to end")

    args = parser.parse_args()

    dispatch = {
        "validate": cmd_validate,
        "generate-qa": cmd_generate_qa,
        "generate-schema": cmd_generate_schema,
        "cluster": cmd_cluster,
        "execute": cmd_execute,
        "all": cmd_all,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
