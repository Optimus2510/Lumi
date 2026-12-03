"""Network-free tool selection, fallback and permission regression tests."""
import json
import os
import unittest
from unittest.mock import MagicMock, patch

from openjarvis.agents.orchestrator import OrchestratorAgent
from openjarvis.core.types import Message, Role, ToolResult
from openjarvis.lumi_local import MODEL
from openjarvis.lumi_tool_selection import select_tools, validate_calls
from openjarvis.server import jarvis_brain, routes
from openjarvis.server.models import ChatCompletionRequest
from openjarvis.tools._stubs import BaseTool, ToolSpec


def schema(name):
    return {"type": "function", "function": {"name": name, "description": "Test tool", "parameters": {"type": "object"}}}


CATALOGUE = [schema(n) for n in ("web_search", "check_email", "calendar_events", "list_reminders", "app_usage",
                                "read_clipboard", "git_status", "git_diff", "git_log", "open_app", "custom_mcp")]
NAMES = [t["function"]["name"] for t in CATALOGUE]
PROMPT = "Find the latest news about Android"
MESSAGES = [{"role": "system", "content": "Keep all permissions."}, {"role": "user", "content": PROMPT}]


def hud_call(name="web_search"):
    return {"id": "call_1", "function": {"name": name, "arguments": "{}"}, "type": "function"}


def hud_reply(text="", calls=None):
    def gen():
        if text:
            yield text
        return {"role": "assistant", "content": text, "tool_calls": calls}
    return gen()


def agent_reply(text="", name=None):
    return {"content": text, "tool_calls": [{"id": "call_1", "name": name, "arguments": "{}"}] if name else [],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2}, "finish_reason": "stop"}


class StubTool(BaseTool):
    def __init__(self, name):
        self.tool_id = name
        self._spec = ToolSpec(name=name, description="Test tool", parameters={"type": "object"})
        self.calls = 0

    @property
    def spec(self):
        return self._spec

    def execute(self, **params):
        self.calls += 1
        return ToolResult(tool_name=self.tool_id, content="verified result", success=True)


class ToolSelectionTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"LUMI_TOOL_SELECTION": "adaptive"})
        env.start()
        self.addCleanup(env.stop)

    def plan(self, text):
        return select_tools([{"role": "user", "content": text}], CATALOGUE)

    def consume(self, gen):
        parts = []
        while True:
            try:
                parts.append(next(gen))
            except StopIteration as stop:
                return "".join(parts), stop.value

    def make_agent(self, replies, **kwargs):
        engine = MagicMock()
        engine.engine_id = "ollama"
        engine.generate.side_effect = replies
        tools = [StubTool("web_search"), StubTool("custom_mcp")]
        agent = OrchestratorAgent(engine, MODEL, tools=tools, max_turns=3, **kwargs)
        return agent, engine, tools

    def test_greetings_omit_tool_definitions(self):
        for text in ("Hello, Lumi!", "Hello, Lumi! How are you?", "Who are you?"):
            self.assertEqual(self.plan(text).mode, "conversation")
            self.assertEqual(self.plan(text).tools, ())

    def test_high_confidence_domains(self):
        for text, expected in ((PROMPT, "web_search"), ("Look up Android news online", "web_search"),
                               ("Show my unread emails", "check_email"), ("Show my calendar for tomorrow", "calendar_events"),
                               ("List my reminders", "list_reminders"), ("Show my app usage today", "app_usage"),
                               ("Read my clipboard", "read_clipboard"), ("Git status", "git_status"),
                               ("Git diff", "git_diff"), ("Git log", "git_log")):
            with self.subTest(text=text):
                selection = self.plan(text)
                self.assertTrue(selection.requires_tool)
                self.assertEqual(selection.names, {expected})

    def test_ambiguous_or_compound_prompts_keep_all_tools(self):
        for text in ("Search for my files", "Look up my emails", "Search for Android online and email me", "Find the latest news about Android then open Chrome",
                     "Show my calendar and set a reminder", "Explain RAM", "Diagnose this Android bootloop", "Hello\nOpen Notepad",
                     "Don't read my clipboard", "What about tomorrow?", "हाँ", "use custom_mcp", "Continue"):
            with self.subTest(text=text):
                self.assertEqual(self.plan(text).tools, tuple(CATALOGUE))

    def test_missing_tools_and_invalid_config_keep_catalogue(self):
        self.assertEqual(select_tools(MESSAGES, CATALOGUE[1:]).tools, tuple(CATALOGUE[1:]))
        self.assertEqual(select_tools(MESSAGES, [schema("web_search")]).mode, "full")
        self.assertEqual(select_tools(MESSAGES, [{"unknown": "schema"}]).mode, "full")
        for value in ("full", "unexpected"):
            with patch.dict(os.environ, {"LUMI_TOOL_SELECTION": value}):
                self.assertEqual(self.plan(PROMPT).tools, tuple(CATALOGUE))

    def test_followups_and_tool_history_keep_full_catalogue(self):
        for history in (MESSAGES + [{"role": "assistant", "content": "Prior answer"}, {"role": "user", "content": "Hello"}],
                        MESSAGES + [{"role": "assistant", "tool_calls": [hud_call()]}, {"role": "tool", "tool_call_id": "call_1", "content": "data"}],
                        [{"role": "user", "content": "Hello", "images": ["image"]}]):
            self.assertEqual(select_tools(history, CATALOGUE).tools, tuple(CATALOGUE))
        self.assertEqual(select_tools([Message(Role.USER, PROMPT)], CATALOGUE).names, {"web_search"})

    def test_selection_never_mutates_catalogue(self):
        snapshot = json.dumps(CATALOGUE)
        self.plan(PROMPT)
        self.plan("Hello")
        self.assertEqual(json.dumps(CATALOGUE), snapshot)

    def test_hud_retry_does_not_display_unverified_first_answer(self):
        with patch.object(jarvis_brain, "_tools", return_value=CATALOGUE), patch.object(jarvis_brain.lumi_ollama, "stream", side_effect=[hud_reply("Unverified claim"), hud_reply("Full answer")]) as stream:
            text, result = self.consume(jarvis_brain._chat_stream(MESSAGES))
        self.assertEqual(text, "Full answer")
        self.assertEqual(result["content"], text)
        self.assertEqual(list(stream.call_args_list[0].args[1]), [CATALOGUE[0]])
        self.assertEqual(stream.call_args_list[1].args[1], CATALOGUE)

    def test_hud_tool_call_no_retry_and_later_round_full(self):
        with patch.object(jarvis_brain, "_tools", return_value=CATALOGUE), patch.object(jarvis_brain.lumi_ollama, "stream", side_effect=[hud_reply(calls=[hud_call()]), hud_reply("Result")]) as stream:
            _, result = self.consume(jarvis_brain._chat_stream(MESSAGES))
            self.assertEqual(stream.call_count, 1)
            history = MESSAGES + [result, {"role": "tool", "tool_call_id": "call_1", "content": "data"}]
            self.assertEqual(self.consume(jarvis_brain._chat_stream(history))[0], "Result")
        self.assertEqual(tuple(stream.call_args_list[1].args[1]), tuple(CATALOGUE))

    def test_hud_unadvertised_call_and_transport_error_do_not_retry(self):
        for effect, error in (([hud_reply(calls=[hud_call("open_app")])], ValueError), (RuntimeError("offline"), RuntimeError)):
            with patch.object(jarvis_brain, "_tools", return_value=CATALOGUE), patch.object(jarvis_brain.lumi_ollama, "stream", side_effect=effect) as stream:
                with self.assertRaises(error):
                    self.consume(jarvis_brain._chat_stream(MESSAGES))
                self.assertEqual(stream.call_count, 1)

    def test_main_agent_retry_and_token_accounting(self):
        agent, engine, tools = self.make_agent([agent_reply("Unverified"), agent_reply(name="web_search"), agent_reply("Verified")])
        result = agent.run(PROMPT, lumi_select_tools=True)
        self.assertEqual(result.content, "Verified")
        self.assertEqual(result.metadata["prompt_tokens"], 30)
        self.assertEqual(result.metadata["completion_tokens"], 6)
        self.assertEqual([t.calls for t in tools], [1, 0])
        names = [[t["function"]["name"] for t in call.kwargs["tools"]] for call in engine.generate.call_args_list]
        self.assertEqual(names, [["web_search"], ["web_search", "custom_mcp"], ["web_search", "custom_mcp"]])

    def test_main_agent_rejects_unadvertised_calls(self):
        agent, engine, tools = self.make_agent([agent_reply(name="custom_mcp")])
        with self.assertRaises(ValueError):
            agent.run(PROMPT, lumi_select_tools=True)
        self.assertEqual([t.calls for t in tools], [0, 0])
        self.assertEqual(engine.generate.call_count, 1)

    def test_main_agent_governance_remains_active(self):
        agent, _, tools = self.make_agent([agent_reply(name="web_search"), agent_reply("Denied")], before_tool_call=lambda name, args: False)
        result = agent.run(PROMPT, lumi_select_tools=True)
        self.assertFalse(result.tool_results[0].success)
        self.assertEqual([t.calls for t in tools], [0, 0])

    def test_main_api_opt_in_and_other_callers(self):
        for opted in (True, False):
            agent, engine, _ = self.make_agent([agent_reply("Hello")])
            req = ChatCompletionRequest(model=MODEL, messages=[{"role": "user", "content": "Hello"}], lumi_desktop_intent=opted)
            response = routes._handle_agent(agent, MODEL, req)
            self.assertEqual(response.choices[0].message.content, "Hello")
            self.assertEqual("tools" in engine.generate.call_args.kwargs, not opted)
        agent, engine, _ = self.make_agent([agent_reply("Hello")])
        agent.run("Hello")
        self.assertEqual(len(engine.generate.call_args.kwargs["tools"]), 2)


if __name__ == "__main__":
    unittest.main()
