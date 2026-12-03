"""Native Ollama chat adapter for the existing Jarvis tool loop.

Translate tool-call IDs to Ollama tool_name messages and preserve tool results.
No cloud fallback and no retry without tools.
"""
from __future__ import annotations

import json
import uuid
from typing import Any

import httpx

from openjarvis.lumi_local import HOST, MODEL, context_length


def _arguments(value: Any) -> dict:
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, dict):
        raise ValueError("Tool arguments must be a JSON object")
    return value


def native_messages(messages: list[dict]) -> list[dict]:
    names = {}
    result = []
    for original in messages:
        role = original["role"]
        msg = {"role": role, "content": original.get("content") or ""}
        if role == "assistant" and original.get("tool_calls"):
            msg["tool_calls"] = []
            for call in original["tool_calls"]:
                fn = call["function"]
                names[call["id"]] = fn["name"]
                msg["tool_calls"].append({"function": {
                    "name": fn["name"], "arguments": _arguments(fn["arguments"])}})
        if role == "tool":
            msg["tool_name"] = names[original["tool_call_id"]]
        if original.get("images"):
            msg["images"] = original["images"]
        # Merge consecutive leading system instructions into one message.
        if role == "system" and result and result[-1]["role"] == "system":
            result[-1]["content"] += "\n\n" + msg["content"]
        else:
            result.append(msg)
    return result


def _payload(messages, tools, stream):
    body = {"model": MODEL, "messages": native_messages(messages),
            "stream": stream, "think": False,
            "options": {"num_ctx": context_length(), "num_predict": 1024,
                        "temperature": 0.3}}
    if tools:
        body["tools"] = tools
    return body


def _calls(message: dict, allowed: set[str]) -> list[dict]:
    result = []
    for call in message.get("tool_calls") or []:
        fn = call["function"]
        name = fn["name"]
        if name not in allowed:
            raise ValueError(f"Unregistered tool: {name}")
        args = _arguments(fn["arguments"])
        if args and all(isinstance(v, str) and v.strip() in {"/think", "/no_think"} for v in args.values()):
            raise ValueError("Invalid reasoning control token in tool arguments")
        result.append({"id": "call_" + uuid.uuid4().hex, "type": "function",
                       "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}})
    return result


def _allowed(tools):
    return {t["function"]["name"] for t in tools}


def chat(messages, tools=()):
    with httpx.Client(trust_env=False, timeout=httpx.Timeout(300, connect=5)) as client:
        response = client.post(HOST + "/api/chat", json=_payload(messages, tools, False))
        response.raise_for_status()
        data = response.json()
        if data.get("error"):
            raise RuntimeError(data["error"])
        msg = data["message"]
        return {"role": "assistant", "content": msg.get("content") or "",
                "tool_calls": _calls(msg, _allowed(tools)) or None}


def stream(messages, tools=()):
    content, calls = [], []
    done = False
    with httpx.Client(trust_env=False, timeout=httpx.Timeout(300, connect=5)) as client:
        with client.stream("POST", HOST + "/api/chat", json=_payload(messages, tools, True)) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line.strip():
                    continue
                data = json.loads(line)
                if data.get("error"):
                    raise RuntimeError(data["error"])
                msg = data.get("message") or {}
                calls.extend(_calls(msg, _allowed(tools)))
                if msg.get("content"):
                    content.append(msg["content"])
                    yield msg["content"]
                if data.get("done"):
                    done = True
                    if data.get("done_reason") == "length" and calls:
                        raise RuntimeError("Truncated tool call round")
                    break
    if not done:
        raise RuntimeError("Incomplete local Ollama stream")
    return {"role": "assistant", "content": "".join(content), "tool_calls": calls or None}
