"""Conservative, request-local tool selection for interactive Lumi chat.

This is an optimisation, not an authorisation mechanism. Unknown requests,
follow-ups and later agent rounds keep the existing catalogue.
"""
from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from typing import Any, Sequence

logger = logging.getLogger(__name__)

# Only narrow when the whole prompt matches a single, explicit intent.
_GREETING = re.compile(
    r"(?:hi|hello|hey|good morning|good afternoon|good evening)"
    r"(?:[, ]+lumi)?(?:[,.! ]+how are you(?: today)?)?|how are you(?: today)?|who are you",
    re.I,
)
_RULES = (
    ("search", r"(?:(?:search for|look up) [\w .,'-]{1,120} (?:online|on the web)|find (?:the )?(?:latest|recent) news (?:about|on) [\w .,'-]{1,120})",
     {"web_search"}, set()),
    ("inbox", r"(?:check|show|list|read) (?:my )?(?:unread |latest |recent )?(?:emails|email|inbox|gmail)",
     {"check_email"}, set()),
    ("calendar", r"(?:show|list|check) (?:my )?(?:calendar|appointments|calendar events)(?: for (?:today|tomorrow))?",
     {"calendar_events"}, set()),
    ("reminders", r"(?:show|list|check) (?:my )?(?:upcoming )?(?:reminders|alarms)",
     {"list_reminders"}, set()),
    ("usage", r"(?:show|check|list) (?:my )?(?:app usage|application usage|screen time)(?: (?:today|yesterday))?",
     {"app_usage"}, set()),
    ("clipboard", r"(?:read|show|check) (?:my |the )?clipboard",
     {"read_clipboard"}, set()),
    ("git", r"(?:show |check )?(?:the )?(?:git status|git diff|git log)",
     {"git_status", "git_diff", "git_log"}, set()),
)
# Reject likely compound commands, indirect references and embedded instructions.
_AMBIGUOUS = re.compile(r"\b(?:and|or|then|also|afterwards|before|instead|it|them|that|those|this|previous|again|continue)\b", re.I)


@dataclass(frozen=True)
class Selection:
    tools: tuple[dict, ...]
    mode: str = "full"

    @property
    def requires_tool(self) -> bool:
        return self.mode not in {"full", "conversation"}

    @property
    def names(self) -> frozenset[str]:
        return frozenset(t["function"]["name"] for t in self.tools)


def _value(message: Any, key: str) -> Any:
    return message.get(key) if isinstance(message, dict) else getattr(message, key, None)


def select_tools(messages: Sequence[Any], catalogue: Sequence[dict]) -> Selection:
    """Return a fresh subset without mutating the catalogue or permissions.

    Unknown/custom tool definitions are never filtered out of ambiguous turns.
    Selection is limited to the initial, self-contained user message. An
    explicitly supplied system prompt and all message content remain intact.
    """
    full = Selection(tuple(catalogue))
    if os.environ.get("LUMI_TOOL_SELECTION", "adaptive").strip().lower() != "adaptive":
        return full
    if not catalogue:
        return full
    # A follow-up might rely on arbitrary earlier instructions or a tool result.
    conversation = [m for m in messages if _value(m, "role") != "system"]
    if len(conversation) != 1 or _value(conversation[0], "role") != "user":
        return full
    if any(_value(m, "images") or _value(m, "tool_calls") or _value(m, "tool_call_id") for m in messages):
        return full
    raw = _value(conversation[0], "content")
    if not isinstance(raw, str) or len(raw) > 200 or "\n" in raw or "\r" in raw:
        return full
    text = re.sub(r"^please\s+", "", raw.strip(), flags=re.I).rstrip(".!?").strip()
    # Unexpected tool schema shapes must retain the original behaviour.
    try:
        names = [t["function"]["name"] for t in catalogue]
        if any(not isinstance(n, str) for n in names) or len(names) != len(set(names)):
            return full
    except (KeyError, TypeError):
        return full
    if _GREETING.fullmatch(text):
        selected = Selection((), "conversation")
    elif _AMBIGUOUS.search(text):
        return full
    else:
        selected = full
        for mode, pattern, required, optional in _RULES:
            if re.fullmatch(pattern, text, re.I):
                # All essential definitions must actually be present; never
                # construct capabilities that the caller has not authorised.
                needed = required
                if mode == "git":
                    needed = {"git_" + text.lower().rsplit(" ", 1)[-1]}
                if needed <= set(names):
                    subset = tuple(t for t, n in zip(catalogue, names) if n in needed | optional)
                    selected = Selection(subset, mode)
                break
    if len(selected.tools) >= len(full.tools):
        return full
    if len(selected.tools) < len(full.tools):
        logger.info("Lumi tool selection: %s (%d/%d definitions)", selected.mode, len(selected.tools), len(full.tools))
    return selected


def validate_calls(calls: Sequence[dict], selection: Selection, *, native: bool = False) -> None:
    """Reject an unadvertised call before any execution in a selected round."""
    if selection.mode == "full":
        return
    for call in calls:
        name = call.get("name") if native else call.get("function", {}).get("name")
        if name not in selection.names:
            raise ValueError("Local model requested a tool outside the selected catalogue; no action executed")
