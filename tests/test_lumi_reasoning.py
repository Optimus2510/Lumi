"""Offline policy and native-transport regression tests (no actual inference)."""
import asyncio
import json
import os
import unittest
from unittest.mock import patch

import httpx

from openjarvis.core.types import Message, Role
from openjarvis.engine.ollama import OllamaEngine
from openjarvis.lumi_local import HOST, MODEL
from openjarvis.lumi_reasoning import choose
from openjarvis.server import lumi_ollama as hud

PROMPT = "Diagnose the root cause of an Android bootloop from these logs."
MESSAGES = [{"role": "user", "content": PROMPT}]
TOOLS = [{"type": "function", "function": {"name": "web_search", "parameters": {"type": "object"}}}]
EMPTY = {"message": {"thinking": "private reasoning", "content": ""}, "done": True, "done_reason": "length"}
ANSWER = {"message": {"content": "Verified answer"}, "done": True, "done_reason": "stop"}
CALL = {"message": {"tool_calls": [{"function": {"name": "web_search", "arguments": {"query": "Android"}}}]}, "done": True, "done_reason": "length"}


class ReasoningTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {"LUMI_REASONING_PROFILE": "adaptive", "JARVIS_NUM_CTX": "8192"})
        self.env.start()
        self.addCleanup(self.env.stop)

    def plan(self, text=PROMPT, **kwargs):
        return choose([{"role": "user", "content": text}], **{"num_ctx": 8192, "max_tokens": 4096, **kwargs})

    def test_adaptive_distinguishes_simple_and_complex(self):
        for text in ("Hello", "Explain RAM", "Open Notepad", "Search for Android news", "yes"):
            self.assertFalse(self.plan(text).think)
        self.assertTrue(self.plan().think)
        self.assertEqual(self.plan().num_predict, 2048)

    def test_profiles(self):
        with patch.dict(os.environ, {"LUMI_REASONING_PROFILE": "instant"}):
            self.assertFalse(self.plan(explicit=True).think)
        with patch.dict(os.environ, {"LUMI_REASONING_PROFILE": "deep"}):
            self.assertTrue(self.plan("Explain RAM").think)
            self.assertEqual(self.plan().num_predict, 3072)
            self.assertFalse(self.plan("Open Notepad").think)
        with patch.dict(os.environ, {"LUMI_REASONING_PROFILE": "bad"}):
            self.assertFalse(self.plan().think)

    def test_explicit_and_structured_modes(self):
        self.assertFalse(self.plan(explicit=False).think)
        self.assertFalse(self.plan(explicit=True, structured=True).think)
        self.assertTrue(self.plan("Explain RAM", explicit=True).think)

    def test_context_and_token_caps(self):
        self.assertFalse(self.plan(max_tokens=64).think)
        self.assertEqual(self.plan(max_tokens=64).num_predict, 64)
        self.assertEqual(self.plan(max_tokens=1200).num_predict, 1200)
        self.assertEqual(self.plan(max_tokens=1024, internal_budget=True).num_predict, 2048)
        self.assertFalse(self.plan(PROMPT + "x" * 24000).think)
        self.assertFalse(self.plan(tools=[{"description": "x" * 24000}]).think)

    def test_vision_and_tool_continuations_are_fast(self):
        with patch.dict(os.environ, {"LUMI_REASONING_PROFILE": "deep"}):
            for messages in ([{**MESSAGES[0], "images": ["image"]}], MESSAGES + [{"role": "tool", "content": "result"}]):
                self.assertFalse(choose(messages, num_ctx=8192, max_tokens=4096).think)

    def consume(self, gen):
        result = []
        while True:
            try:
                result.append(next(gen))
            except StopIteration as done:
                return "".join(result), done.value

    def handler(self, replies, requests):
        def handle(request):
            self.assertEqual(str(request.url), HOST + "/api/chat")
            payload = json.loads(request.content)
            self.assertEqual(payload["model"], MODEL)
            requests.append(payload)
            data = replies.pop(0)
            if isinstance(data, httpx.Response):
                return data
            return httpx.Response(200, text=json.dumps(data) + "\n")
        return handle

    def test_hud_retry_preserves_tools_and_hides_thinking(self):
        for streaming in (False, True):
            requests = []
            client = httpx.Client(transport=httpx.MockTransport(self.handler([EMPTY, ANSWER], requests)))
            with patch.object(hud.httpx, "Client", return_value=client):
                if streaming:
                    text, result = self.consume(hud.stream(MESSAGES, TOOLS))
                    self.assertEqual(text, "Verified answer")
                else:
                    result = hud.chat(MESSAGES, TOOLS)
                self.assertEqual(result["content"], "Verified answer")
            self.assertEqual([r["think"] for r in requests], [True, False])
            self.assertEqual([r["tools"] for r in requests], [TOOLS, TOOLS])
            self.assertEqual(requests[0]["options"]["num_predict"], 2048)
            self.assertEqual(requests[1]["options"]["num_predict"], 1024)

    def test_hud_does_not_retry_partial_tool_call(self):
        requests = []
        client = httpx.Client(transport=httpx.MockTransport(self.handler([CALL], requests)))
        with patch.object(hud.httpx, "Client", return_value=client), self.assertRaisesRegex(RuntimeError, "Truncated"):
            self.consume(hud.stream(MESSAGES, TOOLS))
        self.assertEqual(len(requests), 1)

    def test_engine_nonstream_retry(self):
        requests = []
        engine = OllamaEngine()
        engine._client.close()
        engine._client = httpx.Client(base_url=HOST, transport=httpx.MockTransport(self.handler([EMPTY, ANSWER], requests)))
        try:
            result = engine.generate([Message(Role.USER, PROMPT)], model=MODEL, max_tokens=2048, tools=TOOLS)
            self.assertEqual(result["content"], "Verified answer")
            self.assertEqual([r["think"] for r in requests], [True, False])
            self.assertEqual([r["tools"] for r in requests], [TOOLS, TOOLS])
        finally:
            engine.close()

    def test_engine_stream_retries_without_duplicate_visible_text(self):
        async def run(full):
            requests = []
            engine = OllamaEngine()
            engine._async_transport = httpx.MockTransport(self.handler([EMPTY, ANSWER], requests))
            try:
                args = dict(model=MODEL, max_tokens=2048)
                messages = [Message(Role.USER, PROMPT)]
                if full:
                    chunks = [c async for c in engine.stream_full(messages, tools=TOOLS, **args)]
                    self.assertEqual("".join(c.content or "" for c in chunks), "Verified answer")
                    self.assertEqual(chunks[-1].finish_reason, "stop")
                    self.assertEqual([r["tools"] for r in requests], [TOOLS, TOOLS])
                else:
                    self.assertEqual("".join([c async for c in engine.stream(messages, **args)]), "Verified answer")
                self.assertEqual([r["think"] for r in requests], [True, False])
            finally:
                await engine._async_client.aclose()
                engine._client.close()
        for full in (True, False):
            asyncio.run(run(full))

    def test_engine_partial_answer_is_not_retried(self):
        async def run():
            requests = []
            engine = OllamaEngine()
            partial = {**EMPTY, "message": {"content": "Partial answer"}}
            engine._async_transport = httpx.MockTransport(self.handler([partial], requests))
            try:
                chunks = [c async for c in engine.stream_full([Message(Role.USER, PROMPT)], model=MODEL, max_tokens=2048)]
                self.assertEqual(chunks[0].content, "Partial answer")
                self.assertEqual(chunks[-1].finish_reason, "length")
                self.assertEqual(len(requests), 1)
            finally:
                await engine._async_client.aclose()
                engine._client.close()
        asyncio.run(run())

    def test_engine_truncated_tool_call_is_not_emitted(self):
        async def run():
            requests = []
            engine = OllamaEngine()
            engine._async_transport = httpx.MockTransport(self.handler([CALL], requests))
            emitted = []
            try:
                with self.assertRaisesRegex(RuntimeError, "Truncated"):
                    async for chunk in engine.stream_full([Message(Role.USER, PROMPT)], model=MODEL, max_tokens=2048, tools=TOOLS):
                        emitted.append(chunk)
                self.assertFalse(emitted)
                self.assertEqual(len(requests), 1)
            finally:
                await engine._async_client.aclose()
                engine._client.close()
        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
