"""Shared deterministic intent classifier for local desktop clients.

Classification does not execute tools or inspect the machine. Uncertain requests
fall through to the existing agent, and HUD actions retain their own dispatch
and confirmation handling. No new permissions are granted to the chat API.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal, Inexact, localcontext
from typing import Any

from openjarvis.server import lumi_live_tools

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Route:
    kind: str
    name: str = ""
    args: dict[str, Any] = field(default_factory=dict)


_CLOCK = re.compile(r"(what('?s| is) the )?time( is it)?( now)?|what time is it( now)?|time kya hai", re.I)
_DATE = re.compile(r"what('?s| is) (the )?(date|day)( today)?|what day is (it|today)|today'?s date", re.I)
# Only bounded, explicit binary arithmetic; no eval, executable expressions,
# arbitrary powers, contextual operands, units or compound instructions.
_NUMBER = r"[+-]?[0-9]{1,12}(?:\.[0-9]{1,12})?"
_ARITHMETIC = re.compile(
    rf"(?:calculate|compute|what is|what's)\s+({_NUMBER})\s*"
    rf"(multiplied by|times|divided by|plus|minus|[+*/×÷-])\s*({_NUMBER})",
    re.I,
)

_FILLER = re.compile(r"^\W*((hey|ok|okay)\s+)?(jarvis\W+)?(please\s+|can you\s+|could you\s+)?|\W*(please|jarvis|sir)?\W*$", re.I)
_N = r"(\d{1,3})\s*(%|percent)?"
_HUD_ACTIONS: list[tuple[re.Pattern[str], Any]] = [
    (re.compile(rf"(set )?(the )?volume (to |at )?{_N}", re.I),
     lambda m: ("media_control", {"action": "set_volume", "level": int(m.group(4))})),
    (re.compile(r"(turn )?(the )?volume (up|down)|(increase|raise) (the )?volume|(decrease|lower|reduce) (the )?volume", re.I),
     lambda m: ("media_control", {"action": "volume_down" if re.search(r"down|decrease|lower|reduce", m.group(0), re.I)
                                  else "volume_up"})),
    (re.compile(r"(un)?mute( the)?( sound| audio| volume)?", re.I), lambda m: ("media_control", {"action": "mute"})),
    (re.compile(r"(pause|play|resume)( the)?( music| song| video| media)?", re.I),
     lambda m: ("media_control", {"action": "play_pause"})),
    (re.compile(r"(next|skip)( the)?( song| track| video)?|play (the )?next( song| track)?", re.I),
     lambda m: ("media_control", {"action": "next"})),
    (re.compile(r"(previous|last)( song| track| video)|play (the )?previous( song| track)?", re.I),
     lambda m: ("media_control", {"action": "previous"})),
    (re.compile(rf"(set )?(the )?(screen )?brightness (to |at )?{_N}", re.I),
     lambda m: ("set_brightness", {"level": int(m.group(5))})),
    (re.compile(r"lock (my |the )?(pc|computer|laptop|screen|system)", re.I), lambda m: ("lock_pc", {})),
    (re.compile(r"(what('?s| is) on|describe|read|look at|check) (my |the )?screen( right now| now)?"
                r"|what am i (looking at|seeing)( right now)?", re.I),
     lambda m: ("read_screen", {"question": "What is on this screen?"})),
    (re.compile(r"(open|launch|start) ([a-z][a-z ]{1,30})", re.I), lambda m: ("open_app", {"name": m.group(2).strip()})),
]


def classify(said: str, *, allow_hud_actions: bool = False) -> Route:
    """Return the most conservative route, without I/O or a model call."""
    if (not isinstance(said, str) or not said.strip()
            or len(said) > 250 or "\n" in said or "\r" in said):
        return Route("agent")
    intent = lumi_live_tools.match_intent(said)
    if intent is not None:
        return Route("live", intent[0], {"arg": intent[1]})
    # Do not strip math operators, percent signs, quotes or other syntax.
    text = re.sub(r"^(?:(?:please|can you|could you)\s+)", "", said.strip(), flags=re.I)
    text = text.rstrip(".!?").strip()
    if _CLOCK.fullmatch(text):
        return Route("clock", "time")
    if _DATE.fullmatch(text):
        return Route("clock", "date")
    m = _ARITHMETIC.fullmatch(text)
    if m:
        return Route("math", "calculate", {"left": m[1], "operator": m[2].lower(), "right": m[3]})
    if allow_hud_actions:
        # Preserve existing HUD command normalisation.
        text = _FILLER.sub("", said.strip())
        if _CLOCK.fullmatch(text):
            return Route("clock", "time")
        if _DATE.fullmatch(text):
            return Route("clock", "date")
        for pattern, action in _HUD_ACTIONS:
            m = pattern.fullmatch(text)
            if m:
                name, args = action(m)
                return Route("hud_tool", name, args)
    return Route("agent")


def _calculate(args: dict[str, Any]) -> str:
    left, right = Decimal(args["left"]), Decimal(args["right"])
    op = {"plus": "+", "minus": "-", "multiplied by": "*", "times": "*",
          "×": "*", "divided by": "/", "÷": "/"}.get(args["operator"], args["operator"])
    if op == "/" and right == 0:
        return "Division by zero is undefined."
    with localcontext() as ctx:
        ctx.prec = 64
        if op == "+":
            value = left + right
        elif op == "-":
            value = left - right
        elif op == "*":
            value = left * right
        elif op == "/":
            value = left / right
        else:
            raise ValueError("Unsupported arithmetic operation")
        # Decimal flags report whether a recurring division was rounded.
        relation = "≈" if ctx.flags[Inexact] else "="
    def fmt(n: Decimal) -> str:
        t = format(n, "f")
        return t.rstrip("0").rstrip(".") if "." in t else t
    return f"{fmt(left)} {op} {fmt(right)} {relation} {fmt(value)}"


def run_readonly(route: Route, said: str) -> str:
    """Shared direct execution. The HTTP caller must enforce its own access checks."""
    logger.info("Lumi routing: %s/%s", route.kind, route.name)
    if route.kind == "live":
        return lumi_live_tools.run_intent((route.name, route.args["arg"]), said)
    if route.kind == "clock":
        now = datetime.now()
        if route.name == "time":
            return f"It's {now:%I:%M %p}.".replace(" 0", " ")
        return f"Today is {now:%A, %d %B %Y}."
    if route.kind == "math":
        return _calculate(route.args)
    raise ValueError("Route is not a direct read-only intent")
