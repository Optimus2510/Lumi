"""Conservative, local-only reasoning policy for the fixed Qwen model.

The budget is a combined thinking + answer token cap, not a separate
thinking quota. Prompt size is an estimate, not a tokenizer guarantee.
"""
from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass

logger = logging.getLogger(__name__)

_COMPLEX = re.compile(
    r"\b(?:debug|diagnose|troubleshoot|root cause|race condition|deadlock|"
    r"bootloop|boot loop|stack trace|traceback|segmentation fault|"
    r"prove|mathematical proof|derive|integral|differential equation|"
    r"system design|design .*architecture|multi[- ]step plan|"
    r"trade[- ]?offs|think carefully|reason step by step|deep analysis)\b",
    re.I,
)
_ROUTINE_ACTION = re.compile(
    r"^(?:please\s+)?(?:open|launch|close|send|delete|install|download|"
    r"run|execute|set|turn|take a screenshot|search|look up|find)\b", re.I
)


@dataclass(frozen=True)
class ReasoningPlan:
    profile: str
    think: bool
    num_predict: int
    reason: str


def profile() -> str:
    value = os.environ.get("LUMI_REASONING_PROFILE", "adaptive").strip().lower()
    if value not in {"instant", "adaptive", "deep"}:
        logger.warning("Invalid LUMI_REASONING_PROFILE; using instant")
        return "instant"
    return value


def choose(messages: list[dict], tools=(), *, num_ctx: int, max_tokens: int,
           explicit: bool | None = None, structured: bool = False,
           internal_budget: bool = False) -> ReasoningPlan:
    mode = profile()
    fast = max_tokens if max_tokens > 0 else 1024

    def off(reason: str) -> ReasoningPlan:
        return ReasoningPlan(mode, False, fast, reason)

    if mode == "instant" or explicit is False:
        return off("instant or explicit fast mode")
    if structured:
        return off("structured output")
    if any(m.get("images") for m in messages):
        return off("vision request")
    last_user = next((i for i in range(len(messages) - 1, -1, -1)
                      if messages[i].get("role") == "user"), -1)
    if last_user < 0:
        return off("no user request")
    if any(m.get("role") == "tool" or m.get("tool_calls")
           for m in messages[last_user + 1:]):
        return off("tool continuation")
    prompt = messages[last_user].get("content")
    if not isinstance(prompt, str) or not prompt.strip():
        return off("non-text or empty request")
    if _ROUTINE_ACTION.match(prompt.strip()):
        return off("routine action")
    if explicit is not True and mode != "deep" and not _COMPLEX.search(prompt):
        return off("ordinary conversation")
    # Estimate schema and chat overhead as well as the visible user message.
    # Leave a safety margin; do not change the existing context/GPU setting.
    encoded = json.dumps([messages, tools], ensure_ascii=False, default=str)
    estimate = (len(encoded.encode("utf-8")) + 2) // 3 + 12 * len(messages) + 512
    headroom = num_ctx - estimate
    cap = 3072 if mode == "deep" or explicit is True else 2048
    budget = min(cap, headroom, cap if internal_budget else fast)
    if budget < 1024:
        return off("insufficient estimated reasoning budget")
    return ReasoningPlan(mode, True, budget, "explicit or complex request")


def configure(payload: dict, *, explicit: bool | None = None,
              structured: bool = False, internal_budget: bool = False) -> ReasoningPlan:
    options = payload["options"]
    plan = choose(payload["messages"], payload.get("tools", ()),
                  num_ctx=options["num_ctx"], max_tokens=options["num_predict"],
                  explicit=explicit, structured=structured, internal_budget=internal_budget)
    payload["think"] = plan.think
    options["num_predict"] = plan.num_predict
    logger.info("Lumi reasoning: profile=%s think=%s budget=%d reason=%s",
                plan.profile, plan.think, plan.num_predict, plan.reason)
    return plan


def fast_retry(payload: dict, fast_budget: int) -> dict:
    """Same local model, messages and tools; no action has been emitted yet."""
    logger.info("Lumi reasoning: exhausted before visible output; retrying without thinking")
    return {**payload, "think": False,
            "options": {**payload["options"], "num_predict": max(1, fast_budget)}}
