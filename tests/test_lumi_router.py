"""Regression tests for shared intent routing; no real device actions or network."""
import asyncio
import unittest
from unittest.mock import patch

import httpx
from fastapi import FastAPI

from openjarvis.lumi_local import MODEL
from openjarvis.server import jarvis_brain, routes, lumi_live_tools, pc_control
from openjarvis.server.lumi_router import classify, run_readonly


class RouterTests(unittest.TestCase):
    def test_existing_live_intents_are_shared(self):
        for prompt in ("Weather in Ahmedabad", "My computer specifications",
                       "Take a screenshot and describe what you see.",
                       "Search the web for Android news"):
            with self.subTest(prompt=prompt):
                main = classify(prompt)
                self.assertEqual(main.kind, "live")
                self.assertEqual(main, classify(prompt, allow_hud_actions=True))
        with patch.object(lumi_live_tools, "run_intent", return_value="Verified weather") as run:
            self.assertEqual(jarvis_brain._instant("test", "Weather in Ahmedabad"), "Verified weather")
            run.assert_called_once_with(("get_weather", "Ahmedabad"), "Weather in Ahmedabad")

    def test_math_is_local_and_exact(self):
        examples = {"Calculate 847 multiplied by 36.": "847 * 36 = 30492",
                    "What is 0.1 + 0.2?": "0.1 + 0.2 = 0.3",
                    "Calculate -2.5 times 4": "-2.5 * 4 = -10",
                    "Calculate 10 divided by 4": "10 / 4 = 2.5",
                    "Compute 5 minus 7": "5 - 7 = -2",
                    "Calculate 1/0": "Division by zero is undefined."}
        for prompt, expected in examples.items():
            with self.subTest(prompt=prompt):
                route = classify(prompt)
                self.assertEqual(route.kind, "math")
                self.assertEqual(run_readonly(route, prompt), expected)
        self.assertIn("≈", run_readonly(classify("Calculate 1/3"), "Calculate 1/3"))

    def test_clock_is_shared(self):
        for prompt, name in (("What time is it?", "time"), ("What's the date today?", "date")):
            route = classify(prompt)
            self.assertEqual((route.kind, route.name), ("clock", name))
            self.assertEqual(route, classify(prompt, allow_hud_actions=True))

    def test_ambiguous_requests_remain_agent_requests(self):
        for prompt in ("Hello", "yes", "Explain Android", "Calculate 5 + 10%", "Calculate 1 + 2 -",
                       "Calculate 2**999", "Calculate 1234567890123+1", "Calculate 2+2 then open Notepad",
                       "Calculate 2+2\nOpen Notepad", "Don't take a screenshot", "Describe my screen and email it",
                       "Search the web for Android and email the results", "What about tomorrow?",
                       "Calculate __import__('os').system('notepad')", "What is the weather in Ahmedabad and Delhi?"):
            with self.subTest(prompt=prompt):
                self.assertEqual(classify(prompt).kind, "agent")
                self.assertEqual(classify(prompt, allow_hud_actions=True).kind, "agent")

    def test_hud_only_actions_not_added_to_main_api(self):
        for prompt, name in (("Open Notepad", "open_app"), ("Set volume to 50%", "media_control"),
                             ("Set brightness to 60%", "set_brightness"), ("Lock my PC", "lock_pc")):
            with self.subTest(prompt=prompt):
                self.assertEqual(classify(prompt).kind, "agent")
                self.assertEqual(classify(prompt, allow_hud_actions=True).name, name)
        with patch.object(jarvis_brain, "_run_tool", return_value="Opened notepad.") as run:
            self.assertEqual(jarvis_brain._instant("test", "Open Notepad"), "Opened notepad.")
            run.assert_called_once_with("test", "open_app", {"name": "Notepad"}, "Open Notepad")

    def test_unknown_application_falls_through(self):
        with patch.object(pc_control, "_start_menu_shortcuts", return_value={}), patch.object(jarvis_brain, "_run_tool") as run:
            self.assertIsNone(jarvis_brain._instant("test", "Open nonexistent test app"))
            run.assert_not_called()

    def test_pending_approval_is_not_bypassed(self):
        conv = "router-test-pending"
        draft = {"kind": "pc", "say": "Confirm?"}
        with patch.dict(jarvis_brain._DRAFTS, {conv: draft}), patch.object(jarvis_brain, "_approved", return_value="Confirmed") as approve, patch.object(jarvis_brain, "_instant") as instant:
            self.assertEqual("".join(jarvis_brain.reply_stream(conv, [{"role": "user", "content": "yes"}])), "Confirmed")
            approve.assert_called_once_with(conv, draft, "yes")
            instant.assert_not_called()

    def test_hud_confirmation_response_preserved(self):
        conv = "router-test-confirmation"
        def run(*args):
            jarvis_brain._DRAFTS[conv] = {"kind": "pc", "say": "Confirm lock?"}
            return "Prepared but NOT done yet; the user must confirm."
        with patch.dict(jarvis_brain._DRAFTS, {}), patch.object(jarvis_brain, "_run_tool", side_effect=run):
            self.assertEqual(jarvis_brain._instant(conv, "Lock my PC"), "Confirm lock?")
            self.assertIn(conv, jarvis_brain._DRAFTS)

    def test_main_chat_math_stream_and_nonstream_require_local_origin(self):
        app = FastAPI()
        app.state.engine = object()  # no inference method: direct path must not call it
        app.include_router(routes.router)
        async def exercise():
            transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 12345))
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8000") as client:
                payload = {"model": MODEL, "messages": [{"role": "user", "content": "Calculate 847 multiplied by 36."}], "lumi_desktop_intent": True}
                for streaming in (False, True):
                    payload["stream"] = streaming
                    response = await client.post("/v1/chat/completions", json=payload, headers={"Origin": "http://127.0.0.1:8000"})
                    self.assertEqual(response.status_code, 200)
                    self.assertIn("30492", response.text)
                    if streaming:
                        self.assertIn("[DONE]", response.text)
                    for headers in ({}, {"Origin": "https://example.com"}):
                        denied = await client.post("/v1/chat/completions", json=payload, headers=headers)
                        self.assertEqual(denied.status_code, 403)
        asyncio.run(exercise())


if __name__ == "__main__":
    unittest.main()
