"""
Shared LLM client — every agentic phase (QA generation, schema test-case
reasoning, clustering, natural-language test selection) calls through here
instead of hitting an SDK directly.

Built on the Claude Agent SDK (`claude_agent_sdk`), authenticated via your
Claude subscription rather than a separate Anthropic API key. As of
June 15, 2026, Pro/Max/Team/Enterprise plans get a monthly Agent SDK
credit covering exactly this usage — see:
https://support.claude.com/en/articles/15036540-use-the-claude-agent-sdk-with-your-claude-plan

Setup (one-time):
  1. npm install -g @anthropic-ai/claude-code
  2. claude setup-token          # opens a browser login, prints a token
  3. export CLAUDE_CODE_OAUTH_TOKEN="<the printed token>"
  4. pip install claude-agent-sdk

IMPORTANT: if ANTHROPIC_API_KEY is also set in your environment, it takes
precedence over CLAUDE_CODE_OAUTH_TOKEN and you will silently be billed
API credits instead of your subscription. This module checks for that
and refuses to run rather than billing the wrong account without telling
you.

FDE/SA references (technical-teachings.md):
  - "Add retries, backoff, idempotency, structured logging, timeouts, and
    explicit failure handling to integration code." (Programming and
    Integration Fundamentals)
  - "Use typed tool contracts and validate tool inputs and outputs."
    (Agent Architecture and Tool Use)
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import time
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger("meridian_pipeline.llm_client")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

DEFAULT_MAX_RETRIES = 3
DEFAULT_BACKOFF_SECONDS = 2.0

# How often to print a "still waiting" heartbeat while a call is in flight
# with no new SDK event. A big single-shot generation (e.g. 100 QA pairs in
# one completion) can legitimately run for minutes with nothing to report —
# without this, that looks indistinguishable from a hang.
HEARTBEAT_SECONDS = 15


class LLMCallError(Exception):
    """Raised after all retries are exhausted or on a non-retryable failure."""


@dataclass
class LLMResponse:
    text: str
    model: str
    attempt_count: int


def _check_auth_mode() -> None:
    """
    Fail loudly rather than silently billing the wrong account. This is the
    one landmine in the subscription-auth flow: ANTHROPIC_API_KEY silently
    outranks CLAUDE_CODE_OAUTH_TOKEN, so a stray exported key from another
    project quietly switches you back to pay-per-token billing.
    """
    has_api_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
    has_oauth_token = bool(os.environ.get("CLAUDE_CODE_OAUTH_TOKEN"))

    if has_api_key:
        raise LLMCallError(
            "ANTHROPIC_API_KEY is set in this environment. It silently overrides "
            "CLAUDE_CODE_OAUTH_TOKEN and will bill your Anthropic API account "
            "instead of your Claude subscription. Run `unset ANTHROPIC_API_KEY` "
            "if you intend to bill against your subscription via the Agent SDK."
        )
    if not has_oauth_token:
        raise LLMCallError(
            "CLAUDE_CODE_OAUTH_TOKEN is not set. Run:\n"
            "  npm install -g @anthropic-ai/claude-code\n"
            "  claude setup-token\n"
            "  export CLAUDE_CODE_OAUTH_TOKEN=\"<printed token>\"\n"
            "before running any generation/clustering/execution phase."
        )


async def _heartbeat(start: float, model: str, context: str) -> None:
    """
    Runs alongside the SDK message loop and prints a "still here" line on a
    fixed interval regardless of whether the SDK has emitted anything.
    Cancelled the moment the real loop finishes (success or error).
    """
    while True:
        await asyncio.sleep(HEARTBEAT_SECONDS)
        elapsed = time.monotonic() - start
        logger.info(
            "[%5.1fs] still waiting on %s (%s) — no response yet, still in flight, not stuck",
            elapsed, model, context,
        )


async def _query_once(prompt: str, *, model: str, system: str | None, context: str = "") -> str:
    try:
        from claude_agent_sdk import (
            AssistantMessage,
            ClaudeAgentOptions,
            ResultMessage,
            SystemMessage,
            TextBlock,
            query,
        )
    except ImportError as e:
        raise LLMCallError(
            "The 'claude_agent_sdk' package is not installed. Run: pip install claude-agent-sdk"
        ) from e

    options = ClaudeAgentOptions(
        model=model,
        system_prompt=system,
        max_turns=1,       # single-shot generation, no tool-use loop needed
        allowed_tools=[],  # these calls are pure text generation, not agentic tool use
    )

    logger.info(
        "Sending request to %s%s — prompt is %d chars (~%d tokens estimated). "
        "A large request (e.g. 100 QA pairs in one completion) can take several "
        "minutes for a single response; this is normal, not a hang.",
        model, f" [{context}]" if context else "", len(prompt), len(prompt) // 4,
    )

    start = time.monotonic()
    heartbeat_task = asyncio.create_task(_heartbeat(start, model, context))

    text_parts: list[str] = []
    message_count = 0
    try:
        async for message in query(prompt=prompt, options=options):
            message_count += 1
            elapsed = time.monotonic() - start

            if isinstance(message, SystemMessage):
                subtype = getattr(message, "subtype", None)
                data = getattr(message, "data", {}) or {}
                if subtype == "init":
                    logger.info("[%5.1fs] session started (session_id=%s)", elapsed, data.get("session_id"))
                elif subtype == "status":
                    logger.info("[%5.1fs] status: %s", elapsed, data.get("status"))
                elif subtype == "api_retry":
                    # This is the single most useful line to see mid-run: it means
                    # the SDK itself hit a retryable error (rate limit, transient
                    # 5xx, etc.) and is retrying internally, BEFORE our own
                    # call_llm() retry loop would ever see a failure.
                    logger.warning(
                        "[%5.1fs] API retry %s/%s — %s (HTTP %s). SDK is retrying "
                        "automatically, no action needed.",
                        elapsed, data.get("attempt"), data.get("max_retries"),
                        data.get("error"), data.get("error_status"),
                    )
                else:
                    logger.info("[%5.1fs] %s", elapsed, subtype or "system event")

            elif isinstance(message, AssistantMessage):
                chunk_chars = 0
                for block in message.content:
                    if isinstance(block, TextBlock):
                        text_parts.append(block.text)
                        chunk_chars += len(block.text)
                logger.info(
                    "[%5.1fs] received response text (%d chars this message, %d chars total so far)",
                    elapsed, chunk_chars, sum(len(t) for t in text_parts),
                )

            elif isinstance(message, ResultMessage):
                usage = getattr(message, "usage", None) or {}
                cost = getattr(message, "total_cost_usd", None)
                logger.info(
                    "[%5.1fs] done — %s, %s input / %s output tokens%s",
                    elapsed,
                    "error" if getattr(message, "is_error", False) else "success",
                    usage.get("input_tokens", "?"),
                    usage.get("output_tokens", "?"),
                    f", ~${cost:.4f}" if isinstance(cost, (int, float)) else "",
                )
    finally:
        heartbeat_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await heartbeat_task

    return "\n".join(text_parts).strip()


def call_llm(
    prompt: str,
    *,
    model: str,
    system: str | None = None,
    max_tokens: int = 4096,  # kept for interface stability; the Agent SDK
                              # governs output via max_turns/max_budget_usd
                              # rather than a raw per-response token cap
    max_retries: int = DEFAULT_MAX_RETRIES,
    backoff_seconds: float = DEFAULT_BACKOFF_SECONDS,
    context: str = "",
) -> LLMResponse:
    """
    Single point of contact with the model, via the Claude Agent SDK.
    Retries with exponential backoff on transient failures; fails loudly
    (no silent fallback) on anything else so a broken run is never
    mistaken for a clean one.

    `context` is a short human-readable label (e.g. "Deliverable 1: generate
    100 QA pairs") threaded through into every log line for this call — with
    `run_pipeline.py all` making several LLM calls back to back, knowing
    WHICH one is currently in flight matters as much as knowing one is.
    """
    _check_auth_mode()
    last_error: Exception | None = None

    for attempt in range(1, max_retries + 1):
        try:
            logger.info(
                "Agent SDK call attempt %s/%s (model=%s)%s",
                attempt, max_retries, model, f" — {context}" if context else "",
            )
            text = asyncio.run(_query_once(prompt, model=model, system=system, context=context))

            if not text:
                raise LLMCallError("Model returned an empty text response.")

            return LLMResponse(text=text, model=model, attempt_count=attempt)

        except LLMCallError:
            raise
        except Exception as e:  # noqa: BLE001 — intentionally broad; classified by retry loop
            last_error = e
            logger.warning(
                "Agent SDK call failed on attempt %s%s: %s",
                attempt, f" ({context})" if context else "", e,
            )
            if attempt < max_retries:
                sleep_for = backoff_seconds * (2 ** (attempt - 1))
                logger.info("Retrying in %.0fs...", sleep_for)
                time.sleep(sleep_for)

    raise LLMCallError(
        f"Agent SDK call failed after {max_retries} attempts. Last error: {last_error}"
    )


def call_llm_json(
    prompt: str,
    *,
    model: str,
    system: str | None = None,
    max_tokens: int = 4096,
    max_retries: int = DEFAULT_MAX_RETRIES,
    context: str = "",
) -> Any:
    """
    Calls the model expecting a single JSON value back, strips markdown
    code fences defensively, and raises a clear error rather than
    returning malformed data if parsing fails.
    """
    response = call_llm(
        prompt, model=model, system=system, max_tokens=max_tokens,
        max_retries=max_retries, context=context,
    )
    cleaned = response.text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:]
    cleaned = cleaned.strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as e:
        raise LLMCallError(
            f"Model response was not valid JSON after cleanup. "
            f"First 300 chars: {cleaned[:300]!r}"
        ) from e
