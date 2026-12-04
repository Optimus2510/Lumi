"""Local streaming, cancellation and protocol regression tests."""
import asyncio
import json
import threading
import unittest
from contextlib import aclosing
from unittest.mock import patch

import httpx

from openjarvis.agents.orchestrator import OrchestratorAgent
from openjarvis.core.types import Message, Role
from openjarvis.engine.ollama import OllamaEngine
from openjarvis.lumi_local import MODEL
from openjarvis.lumi_streaming import StreamCancelled, VisibleText, worker_events
from openjarvis.server import jarvis_brain, routes
from openjarvis.server.models import ChatCompletionRequest
from tests.test_lumi_tool_selection import StubTool


class ControlledStream(httpx.SyncByteStream):
    def __init__(self, gate, *, incomplete=False, tool_call=False):
        self.gate = gate
        self.incomplete = incomplete
        self.tool_call = tool_call
        self.closed = False

    def __iter__(self):
        yield b'{"message":{"thinking":"hidden","content":" Hello"},"done":false}\n'
        if not self.gate.wait(5):
            raise AssertionError("First chunk was not delivered before completion")
        if self.incomplete:
            return
        if self.tool_call:
            yield b'{"message":{"tool_calls":[{"function":{"name":"open_app","arguments":{}}}]},"done":true}\n'
        else:
            yield b'{"message":{"content":" world. "},"done":true,"done_reason":"stop","eval_count":5,"prompt_eval_count":20}\n'

    def close(self):
        self.closed = True


class StreamingTests(unittest.TestCase):
    def test_protocol_markers_across_boundaries(self):
        filter = VisibleText()
        parts = ['<th', 'ink>private', '</th', 'ink>Hello ', 'world. <to', 'ol_', 'call>secret']
        self.assertEqual(''.join(filter.feed(p) for p in parts) + filter.feed('', final=True), 'Hello world. ')
        filter = VisibleText()
        self.assertEqual(filter.feed('2 < 3', final=True), '2 < 3')

    def test_unterminated_reasoning_and_partial_markers_hidden(self):
        for parts, expected in [(['<think>','secret'], ''), (['OK <fun','ction=secret'], 'OK '), (['Hello <tool_'], 'Hello ')]:
            filter = VisibleText()
            self.assertEqual(''.join(filter.feed(x) for x in parts) + filter.feed('', final=True), expected)

    def engine(self, stream, requests):
        engine = OllamaEngine()
        self.addCleanup(engine._client.close)
        def handle(req):
            requests.append(json.loads(req.content))
            return httpx.Response(200, stream=stream)
        engine._client.close()
        engine._client = httpx.Client(base_url=engine._host, transport=httpx.MockTransport(handle))
        return engine

    def test_native_delta_precedes_completion_and_usage_preserved(self):
        gate = threading.Event()
        stream = ControlledStream(gate)
        requests, output = [], []
        engine = self.engine(stream, requests)
        def emit(text):
            output.append(text)
            gate.set()
        result = engine.generate([Message(role=Role.USER, content='Hello')], model=MODEL,
                                 lumi_on_delta=emit, think=False)
        self.assertEqual(output, ['Hello', ' world.'])
        self.assertEqual(result['content'], ''.join(output))
        self.assertEqual(result['usage']['completion_tokens'], 5)
        self.assertTrue(requests[0]['stream'])
        self.assertTrue(stream.closed)

    def test_partial_stream_not_retried_and_unexpected_tool_rejected(self):
        for incomplete, tool_call in [(True, False), (False, True)]:
            gate = threading.Event(); gate.set()
            stream = ControlledStream(gate, incomplete=incomplete, tool_call=tool_call)
            requests, output = [], []
            engine = self.engine(stream, requests)
            with self.assertRaises(RuntimeError):
                engine.generate([Message(role=Role.USER, content='Hello')], model=MODEL,
                                lumi_on_delta=output.append, think=False)
            self.assertEqual(output, ['Hello'])
            self.assertEqual(len(requests), 1)
            self.assertTrue(stream.closed)

    def test_hud_hides_split_protocol_and_preserves_first_delta(self):
        def fake(messages):
            for text in ['Hi! ', '<th', 'ink>secret</think>', 'Ready. ', '<tool_', 'call>secret']:
                yield text
            return {'content': 'Hi! Ready.', 'tool_calls': []}
        with patch.object(jarvis_brain, '_instant', return_value=None), patch.object(jarvis_brain, '_chat_stream', side_effect=fake), patch('openjarvis.server.assistant_tools.memory_facts', return_value=[]):
            gen = jarvis_brain.reply_stream('stream-test', [{'role': 'user', 'content': 'Hello'}])
            self.assertEqual(next(gen), 'Hi! ')
            self.assertEqual(''.join(gen), 'Ready. ')

    def test_hud_cancel_before_tool_execution(self):
        cancelled = threading.Event()
        def check():
            if cancelled.is_set():
                raise StreamCancelled()
        def fake(messages, **kwargs):
            yield 'Checking. '
            return {'content': 'Checking.', 'tool_calls': [{'id':'1','function':{'name':'open_app','arguments':'{}'}}]}
        with patch.object(jarvis_brain, '_instant', return_value=None), patch.object(jarvis_brain, '_chat_stream', side_effect=fake), patch('openjarvis.server.assistant_tools.memory_facts', return_value=[]), patch.object(jarvis_brain, '_run_tool') as tool:
            gen = jarvis_brain.reply_stream('stream-cancel', [{'role':'user','content':'A task'}], check_cancelled=check)
            self.assertEqual(next(gen), 'Checking. ')
            cancelled.set()
            with self.assertRaises(StreamCancelled):
                next(gen)
            tool.assert_not_called()

    def test_main_sse_delivers_first_token_before_native_completion(self):
        gate = threading.Event()
        stream = ControlledStream(gate)
        requests = []
        engine = self.engine(stream, requests)
        agent = OrchestratorAgent(engine, MODEL, tools=[StubTool('custom_mcp')], system_prompt='You are Lumi.')
        async def run():
            req = ChatCompletionRequest(model=MODEL, messages=[{'role':'user','content':'Hello'}], stream=True, lumi_desktop_intent=True)
            response = await routes._handle_agent_stream(agent, MODEL, req)
            async with aclosing(response.body_iterator) as it:
                await anext(it)  # role-only SSE
                first = await asyncio.wait_for(anext(it), 3)
                self.assertEqual(json.loads(first[6:])['choices'][0]['delta']['content'], 'Hello')
                self.assertFalse(gate.is_set())
                gate.set()
                rest = [chunk async for chunk in it]
            content = [json.loads(c[6:])['choices'][0]['delta'].get('content') for c in rest if '[DONE]' not in c]
            self.assertEqual([v for v in content if v], [' world.'])
            self.assertEqual(rest[-1], 'data: [DONE]\n\n')
        with patch.dict('os.environ', {'LUMI_TOOL_SELECTION':'adaptive','LUMI_REASONING_PROFILE':'adaptive'}):
            asyncio.run(run())
        self.assertEqual(len(requests), 1)
        self.assertTrue(requests[0]['stream'])

    def test_worker_disconnect_stops_later_work(self):
        gate, stopped = threading.Event(), threading.Event()
        def work(emit, check):
            try:
                emit('delta', 'first')
                gate.wait(3)
                check()
                self.fail('work continued after disconnect')
            except StreamCancelled:
                stopped.set()
        async def run():
            events = worker_events(work)
            self.assertEqual(await anext(events), ('delta', 'first'))
            await events.aclose()
            gate.set()
            self.assertTrue(await asyncio.to_thread(stopped.wait, 3))
        asyncio.run(run())
