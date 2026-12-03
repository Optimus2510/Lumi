"""Focused, network-free regression tests for Lumi's native adapter."""
import json
import unittest
from unittest.mock import patch

import httpx

from openjarvis.lumi_local import HOST, MODEL, require_model
from openjarvis.server import lumi_ollama as adapter

TOOLS = [{"type": "function", "function": {"name": "web_search", "parameters": {"type": "object"}}}]
MESSAGES = [{"role": "user", "content": "Search for Lumi"}]


class LocalAdapterTests(unittest.TestCase):
    def consume(self, generator):
        text = []
        while True:
            try:
                text.append(next(generator))
            except StopIteration as stop:
                return "".join(text), stop.value

    def client_patch(self, handler):
        client = httpx.Client(transport=httpx.MockTransport(handler), trust_env=False)
        return patch.object(adapter.httpx, "Client", return_value=client)

    def test_tool_round_trip(self):
        def handler(request):
            self.assertEqual(str(request.url), HOST + "/api/chat")
            payload = json.loads(request.content)
            self.assertEqual(payload["model"], MODEL)
            self.assertEqual(payload["tools"], TOOLS)
            self.assertFalse(payload["think"])
            return httpx.Response(200, text=json.dumps({"message": {"tool_calls": [
                {"function": {"name": "web_search", "arguments": {"query": "Lumi"}}}
            ]}, "done": True}) + "\n")
        with self.client_patch(handler):
            text, message = self.consume(adapter.stream(MESSAGES, TOOLS))
        self.assertEqual(text, "")
        call = message["tool_calls"][0]
        history = MESSAGES + [message, {"role": "tool", "tool_call_id": call["id"], "content": "search result"}]
        def next_round(request):
            payload = json.loads(request.content)
            self.assertEqual(payload["messages"][-1], {"role": "tool", "tool_name": "web_search", "content": "search result"})
            self.assertEqual(payload["messages"][-2]["tool_calls"][0]["function"]["arguments"], {"query": "Lumi"})
            return httpx.Response(200, text='{"message":{"content":"Found "},"done":false}\n{"message":{"content":"it."},"done":true}\n')
        with self.client_patch(next_round):
            text, message = self.consume(adapter.stream(history, TOOLS))
        self.assertEqual(text, "Found it.")
        self.assertIsNone(message["tool_calls"])

    def test_multiple_calls_keep_their_tool_names(self):
        calls = adapter._calls({"tool_calls": [{"function": {"name": name, "arguments": {}}} for name in ("a", "b")]}, {"a", "b"})
        history = [{"role": "assistant", "tool_calls": calls}, *[{"role": "tool", "tool_call_id": c["id"], "content": str(i)} for i, c in enumerate(calls)]]
        self.assertEqual([m["tool_name"] for m in adapter.native_messages(history)[1:]], ["a", "b"])

    def test_no_fallback_on_http_error(self):
        requests = []
        def handler(request):
            requests.append(str(request.url))
            return httpx.Response(400, json={"error": "failure"})
        with self.client_patch(handler):
            with self.assertRaises(httpx.HTTPStatusError):
                self.consume(adapter.stream(MESSAGES, TOOLS))
        self.assertEqual(requests, [HOST + "/api/chat"])

    def test_incomplete_stream_rejected(self):
        with self.client_patch(lambda _: httpx.Response(200, text='{"message":{"content":"partial"},"done":false}\n')):
            with self.assertRaises(RuntimeError):
                self.consume(adapter.stream(MESSAGES, TOOLS))

    def test_invalid_tool_arguments_rejected(self):
        for name, args in [("unknown", {}), ("web_search", "not json"), ("web_search", []), ("web_search", {"query": "/no_think"})]:
            with self.subTest(name=name, args=args), self.assertRaises(ValueError):
                adapter._calls({"tool_calls": [{"function": {"name": name, "arguments": args}}]}, {"web_search"})

    def test_nonstream_chat_and_model_guard(self):
        with self.client_patch(lambda _: httpx.Response(200, json={"message": {"content": "Hello"}})):
            self.assertEqual(adapter.chat(MESSAGES)["content"], "Hello")
        require_model(MODEL)
        with self.assertRaises(ValueError):
            require_model("cloud-model")


if __name__ == "__main__":
    unittest.main()
