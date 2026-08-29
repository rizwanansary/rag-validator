"""
Phase 2 / Deliverable 1 — Agentic QA corpus generator.

Calls the LLM to produce input/output test pairs simulating a RAG bot
answering natural-language questions against the client's domain schema
(from config), covering the full question-category taxonomy,
holding to the configured correct/incorrect ratio, and never using any
of the configured banned terms anywhere in the delivered corpus.

Generation is BATCHED (generation.qa_corpus.batch_size in config, default
20): a large total_pairs count is split into sequential batches rather
than one giant single completion. Why: a single 100+ item completion is
one large point of failure — truncation, JSON drift, or a lost connection
loses the entire generation, not just a slice of it. Batching also gives
real incremental progress (see llm_client.py's per-call logging) instead
of one long silent wait. Batching naively (same prompt N times) would
introduce its own bugs — colliding ids, duplicate scenarios, dangling
follow_up_to references across batches — so _plan_batches() assigns each
batch a non-overlapping id range and an exact-sum correct/incorrect split,
and _build_prompt() feeds forward the categories and questions already
used so later batches stay distinct rather than reinventing the same few
scenarios. The final banned-term/ratio validation still runs once on the
full merged corpus, not per batch, so behavior at the boundary is
unaffected by how many batches it took to get there.

FDE/SA references (technical-teachings.md):
  - "Build representative datasets containing normal cases, edge cases,
    adversarial inputs, and known failure modes." (Evaluation and
    Benchmarking)
  - "Evaluate retrieval independently from generation so poor search
    quality is not mistaken for a model failure." (Retrieval and RAG
    Systems) — reflected in keeping retrieved_context separate from the
    answer fields.
  - "Track evaluation results by prompt, model, retriever, tool
    configuration, and software version." (Evaluation and Benchmarking)
    — reflected in corpus_version / new_categories_since_previous_version.
  - "Reduce unnecessary context, tool calls, retries, and model
    invocations" balanced against "add retries, backoff... and explicit
    failure handling" (Performance, Cost, and Reliability / Programming
    and Integration Fundamentals) — batching trades a few more calls for
    a much smaller blast radius per call.

Deep story support: pass --previous path/to/old_corpus.json (or set
generation.qa_corpus.previous_corpus_path in config) and this module
diffs question categories against that run, so each regeneration shows
what's new as the bot evolves.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from config_loader import Config, load_config
from llm_client import LLMCallError, call_llm_json

REQUIRED_PAIR_FIELDS = [
    "id", "turn_type", "follow_up_to", "category", "product_area",
    "difficulty", "user_question", "retrieved_context", "system_answer",
    "ground_truth_answer", "is_correct", "error_type",
]

# Cap on how many prior questions get echoed into each batch's prompt as
# "already used, don't repeat" context. Unbounded would make later batches'
# prompts grow linearly with total_pairs; this keeps prompt size flat.
MAX_PRIOR_QUESTIONS_SHOWN = 15


def _plan_batches(config: Config) -> list[dict[str, Any]]:
    """
    Splits total_pairs into sequential batches of at most batch_size, with
    a non-overlapping id range per batch and a correct/incorrect split that
    sums EXACTLY to the global target regardless of how evenly total_pairs
    divides by batch_size (largest-remainder-style proportional allocation,
    not independent per-batch rounding, which could drift off the
    configured ratio by a pair or two over several batches).

    batch_size <= 0, missing, or >= total_pairs collapses to a single
    batch — i.e. the original un-batched behavior, unchanged.
    """
    gen_cfg = config.qa_generation_cfg
    total = gen_cfg["total_pairs"]
    ratio = gen_cfg["correct_ratio"]
    batch_size = gen_cfg.get("batch_size") or total
    if batch_size <= 0:
        batch_size = total

    global_correct = round(total * ratio)

    batches: list[dict[str, Any]] = []
    remaining_total = total
    remaining_correct = global_correct
    id_cursor = 1
    while remaining_total > 0:
        pair_count = min(batch_size, remaining_total)
        batch_correct = round(pair_count * remaining_correct / remaining_total)
        batch_incorrect = pair_count - batch_correct

        batches.append({
            "index": len(batches) + 1,
            "pair_count": pair_count,
            "correct_count": batch_correct,
            "incorrect_count": batch_incorrect,
            "id_start": id_cursor,
            "id_end": id_cursor + pair_count - 1,
        })

        id_cursor += pair_count
        remaining_correct -= batch_correct
        remaining_total -= pair_count

    for b in batches:
        b["batch_count"] = len(batches)
    return batches


def _build_prompt(
    config: Config,
    batch: dict[str, Any],
    prior_categories: set[str],
    prior_questions: list[str],
) -> str:
    schema_summary = json.dumps(config.tables, indent=2)
    categories = config.question_categories
    areas = config.product_areas
    correct_ratio = config.qa_generation_cfg["correct_ratio"]
    banned = config.banned_terms
    schema_style = config.raw.get("schema", {}).get("style", "the underlying data schema")

    pair_count = batch["pair_count"]
    correct_count = batch["correct_count"]
    incorrect_count = batch["incorrect_count"]
    id_start, id_end = batch["id_start"], batch["id_end"]
    id_start_str, id_end_str = f"QA-{id_start:03d}", f"QA-{id_end:03d}"

    batching_note = ""
    if batch["batch_count"] > 1:
        uncovered = [c for c in categories if c not in prior_categories]
        recent_questions = prior_questions[-MAX_PRIOR_QUESTIONS_SHOWN:]
        batching_note = f"""
This is batch {batch['index']} of {batch['batch_count']} in one larger corpus
generation — you are NOT generating the whole corpus, only this slice, and
it will be concatenated with the other batches afterward.
- ids in this batch MUST be exactly {id_start_str} through {id_end_str}, in
  order, with no gaps and no reuse of ids from other batches.
- follow_up_to may ONLY reference an id within THIS batch's range
  ({id_start_str}..{id_end_str}) — never an id from another batch, since
  batches are generated independently and can't see each other's output.
- Categories already covered in earlier batches: {sorted(prior_categories) or 'none yet — this is the first batch'}.
  {"Categories not yet covered anywhere in the corpus — prioritize these: " + str(uncovered) if uncovered else "Every category has been covered at least once already; repeats are fine now."}
- Do not reuse the same business scenario, numbers, or phrasing as these
  already-generated questions from earlier batches — vary the specifics:
  {recent_questions if recent_questions else "none yet — this is the first batch"}
"""

    return f"""You are generating a test corpus of input/output pairs for evaluating
a RAG-based conversational bot called "{config.bot_name}" that answers natural-
language questions about the following domain:

{config.domain_description}
Current period: {config.current_period}

DATA SCHEMA ({schema_style}):
{schema_summary}
{batching_note}
Generate exactly {pair_count} question/answer pairs as a JSON array. Each item
must have exactly these fields: {REQUIRED_PAIR_FIELDS}.

Requirements:
- Cover this full set of question categories at least once each where possible:
  {categories}
- Tag each pair with one of these product areas: {areas}. Use "N/A" only for
  out_of_domain_chitchat pairs (questions that aren't about the domain at all,
  e.g. "are you a real person?") — every other category must get a real area.
- Exactly {correct_count} pairs in this batch must have is_correct=true and
  exactly {incorrect_count} must have is_correct=false (this batch's share of
  the corpus-wide {int(correct_ratio*100)}/{int((1-correct_ratio)*100)} split).
  For incorrect pairs, system_answer must differ from ground_truth_answer in a
  realistic way, and error_type must name the failure mode (e.g. stale_data,
  hallucination, incorrect_calculation, unsupported_causal_claim,
  join_fanout_double_counting, unwarranted_assumption). For correct pairs,
  error_type must be null.
- retrieved_context is an array of short strings simulating what a retrieval
  step pulled from the underlying source ({schema_style} references), kept
  separate from the answer itself.
- Include at least {max(1, pair_count // 10)} multi-turn follow_up pair(s)
  referencing an earlier pair's id via follow_up_to (see the id-range
  restriction above if this is a multi-batch run).
- Questions must read as natural things a business user would actually type,
  not templated SQL-speak.
- Do not use any of these words anywhere in the output, including in any
  field: {banned}. If you would naturally use one of these words, rephrase.

Return ONLY the JSON array. No prose, no markdown fences.
"""


def _validate_and_repair(
    pairs: list[dict[str, Any]], config: Config
) -> tuple[list[dict[str, Any]], list[str]]:
    """
    Deterministic validation pass (the "code" half of this phase's mix).
    Returns (pairs, warnings). Raises if structurally unusable.
    """
    warnings: list[str] = []

    if not isinstance(pairs, list):
        raise ValueError("Model did not return a JSON array of QA pairs.")

    for i, pair in enumerate(pairs):
        missing = [f for f in REQUIRED_PAIR_FIELDS if f not in pair]
        if missing:
            raise ValueError(f"QA pair at index {i} is missing fields: {missing}")

    banned = config.banned_terms
    if banned:
        blob = json.dumps(pairs).lower()
        hit = [term for term in banned if term in blob]
        if hit:
            warnings.append(
                f"Banned term(s) {hit} still present after generation; "
                f"stripping/replacing before write."
            )
            # Scrub every string-valued field on every pair, not just three
            # named ones — retrieved_context, category, error_type, etc. can
            # carry the term too, and a narrow field list is how this leaked
            # into a shipped corpus before.
            for pair in pairs:
                for field, value in list(pair.items()):
                    if isinstance(value, str):
                        for term in hit:
                            if term in value.lower():
                                value = re.sub(re.escape(term), "generated", value, flags=re.I)
                        pair[field] = value
                    elif isinstance(value, list):
                        pair[field] = [
                            re.sub(
                                "|".join(re.escape(t) for t in hit), "generated", v, flags=re.I
                            )
                            if isinstance(v, str)
                            else v
                            for v in value
                        ]

    total = len(pairs)
    correct = sum(1 for p in pairs if p.get("is_correct") is True)
    expected_ratio = config.qa_generation_cfg["correct_ratio"]
    observed_ratio = correct / total if total else 0
    if abs(observed_ratio - expected_ratio) > 0.05:
        warnings.append(
            f"Observed correct ratio {observed_ratio:.2f} deviates from configured "
            f"{expected_ratio:.2f} by more than 5 points — review before sending."
        )

    return pairs, warnings


def _diff_categories(pairs: list[dict[str, Any]], previous_path: str | None) -> list[str]:
    """Deep-story mechanism: what question categories are new since the last run."""
    current_categories = {p["category"] for p in pairs}
    if not previous_path or not Path(previous_path).exists():
        return []
    try:
        previous = json.loads(Path(previous_path).read_text(encoding="utf-8"))
        previous_categories = {p["category"] for p in previous.get("qa_pairs", [])}
    except (json.JSONDecodeError, KeyError):
        return []
    return sorted(current_categories - previous_categories)


def generate_qa_corpus(config: Config, previous_corpus_path: str | None = None) -> dict[str, Any]:
    gen_cfg = config.qa_generation_cfg
    batches = _plan_batches(config)

    all_pairs: list[dict[str, Any]] = []
    prior_categories: set[str] = set()
    prior_questions: list[str] = []

    for batch in batches:
        prompt = _build_prompt(config, batch, prior_categories, prior_questions)
        label = (
            f"Deliverable 1: batch {batch['index']}/{batch['batch_count']} — "
            f"{batch['pair_count']} pairs (QA-{batch['id_start']:03d}..QA-{batch['id_end']:03d})"
        )
        try:
            batch_pairs = call_llm_json(
                prompt, model=gen_cfg["model"], max_tokens=8000,
                context=label,
            )
        except LLMCallError as e:
            raise LLMCallError(
                f"QA corpus generation failed on batch {batch['index']}/{batch['batch_count']}: {e}. "
                f"{len(all_pairs)} pairs from earlier batches were generated in memory but nothing "
                f"was written — no partial/fabricated corpus was written."
            ) from e

        if not isinstance(batch_pairs, list):
            raise ValueError(
                f"Batch {batch['index']}/{batch['batch_count']} did not return a JSON array."
            )
        for i, pair in enumerate(batch_pairs):
            missing = [f for f in REQUIRED_PAIR_FIELDS if f not in pair]
            if missing:
                raise ValueError(
                    f"Batch {batch['index']}/{batch['batch_count']}, pair {i}: "
                    f"missing fields {missing}"
                )

        all_pairs.extend(batch_pairs)
        prior_categories.update(p.get("category") for p in batch_pairs if p.get("category"))
        prior_questions.extend(p.get("user_question", "") for p in batch_pairs)

    pairs, warnings = _validate_and_repair(all_pairs, config)

    prev_path = previous_corpus_path or gen_cfg.get("previous_corpus_path")
    new_categories = _diff_categories(pairs, prev_path)

    corpus = {
        "metadata": build_metadata(pairs, warnings, new_categories, config),
        "qa_pairs": pairs,
    }

    _assert_no_banned_terms(corpus, config)
    return corpus


def build_metadata(
    pairs: list[dict[str, Any]],
    warnings: list[str],
    new_categories: list[str],
    config: Config,
) -> dict[str, Any]:
    """
    Builds the metadata block from a set of pairs + config. Factored out of
    generate_qa_corpus() so any shipped/fixture corpus (e.g.
    data/sample_qa_corpus.json) can be built through the exact same code
    path as a live LLM-generated one — the two must never drift apart in
    shape, which is what let a stale hand-written fixture ship before.
    """
    correct = sum(1 for p in pairs if p["is_correct"] is True)
    incorrect = len(pairs) - correct
    pass_rate = round(100 * correct / len(pairs), 1) if pairs else 0.0

    use_case = config.raw.get("domain", {}).get("use_case", "conversational_qa")
    schema_style = config.raw.get("schema", {}).get("style")

    return {
        "corpus_name": f"{use_case}_qa_corpus",
        "corpus_version": config.corpus_version,
        "client_name": config.client_name,
        "description": (
            f"Input/output test pairs simulating \"{config.bot_name}\", a "
            f"RAG-based conversational bot, answering natural-language "
            f"questions in the following domain: {config.domain_description}"
        ),
        "assumed_domain": config.domain_description,
        "assumed_schema_style": schema_style,
        "assumed_tables": sorted(config.tables.keys()),
        "assumed_current_period": config.current_period,
        "total_pairs": len(pairs),
        "label_distribution": {"correct": correct, "incorrect": incorrect},
        "quality_gate": {
            "pass_threshold_pct": config.pass_threshold_pct,
            "observed_pass_rate_pct": pass_rate,
            "gate_result": "PASS" if pass_rate >= config.pass_threshold_pct else "FAIL",
            "gate_purpose": (
                "A new bot/config must clear this bar on its generated test "
                "corpus before it is promoted into ongoing improvement work."
            ),
        },
        "new_categories_since_previous_version": new_categories,
        "generation_warnings": warnings,
    }


def _assert_no_banned_terms(corpus: dict[str, Any], config: Config) -> None:
    """
    Final hard gate over the WHOLE delivered object (metadata included), run
    after everything else is assembled. _validate_and_repair only cleans the
    LLM-generated qa_pairs; this catches anything that survived that pass or
    that code added afterward (e.g. a metadata field), and refuses to return
    a corpus that violates its own banned-terms promise rather than shipping
    it with the violation silently baked in.
    """
    banned = config.banned_terms
    if not banned:
        return
    blob = json.dumps(corpus).lower()
    hit = [term for term in banned if term in blob]
    if hit:
        raise ValueError(
            f"Refusing to return a corpus containing banned term(s) {hit} "
            f"after the repair pass — found in metadata or an unscrubbed "
            f"field. Fix the source (prompt, config, or repair logic) rather "
            f"than shipping this file."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the Deliverable 1 QA corpus.")
    parser.add_argument("--config", default="config/client_config.yaml")
    parser.add_argument("--previous", default=None, help="Path to a prior corpus JSON to diff against")
    parser.add_argument("--out", default="data/qa_corpus.json")
    args = parser.parse_args()

    config = load_config(args.config)
    corpus = generate_qa_corpus(config, previous_corpus_path=args.previous)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(corpus, indent=2), encoding="utf-8")

    meta = corpus["metadata"]
    print(f"Wrote {meta['total_pairs']} pairs to {out_path}")
    print(f"Quality gate: {meta['quality_gate']['gate_result']} "
          f"({meta['quality_gate']['observed_pass_rate_pct']}% vs "
          f"{meta['quality_gate']['pass_threshold_pct']}% threshold)")
    if meta["generation_warnings"]:
        print("Warnings:")
        for w in meta["generation_warnings"]:
            print(f"  - {w}")


if __name__ == "__main__":
    main()
