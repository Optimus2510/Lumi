"""Offline regression tests for the desktop read-only fast path."""
import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from fastapi import FastAPI

from openjarvis.core.types import ToolResult
from openjarvis.lumi_local import MODEL
from openjarvis.server import assistant_tools, jarvis_brain, lumi_live_tools as live, routes
from openjarvis.tools.web_search import WebSearchTool


class LiveToolTests(unittest.TestCase):
    def test_exact_prompts(self):
        prompts = {
            "Tell me my computer's CPU, GPU and RAM specifications.": "hardware_info",
            "Take a screenshot and describe what you see.": "read_screen",
            "What is the current weather in Ahmedabad?": "get_weather",
            "Search the internet for the latest Android news and provide source links.": "web_search",
        }
        for prompt, name in prompts.items():
            with self.subTest(prompt=prompt):
                self.assertEqual(live.match_intent(prompt)[0], name)

    def test_other_requests_are_not_intercepted(self):
        for prompt in ["open notepad", "Don't take a screenshot", "Describe my screen and email it",
                       "Search the web for Android and send an email", "Hello", "What is the weather in Ahmedabad and Delhi?"]:
            self.assertIsNone(live.match_intent(prompt), prompt)

    def test_weather_uses_provider_values(self):
        data = {"place": "Ahmedabad", "now": {"temp_c": 30.6, "sky": "partly cloudy", "feels_like_c": 29.4,
                "humidity_pct": 23, "wind_kmh": 2.9}, "today": {"min_c": 18, "max_c": 30.8, "rain_chance_pct": 0},
                "tomorrow": {"min_c": 18.2, "max_c": 32.1, "sky": "overcast"}}
        with patch.object(jarvis_brain, "get_weather", return_value=data) as provider:
            text = live.run_intent(("get_weather", "Ahmedabad"), "Weather in Ahmedabad")
        provider.assert_called_once_with("Ahmedabad")
        self.assertIn("30.6°C, partly cloudy", text)
        self.assertIn("32.1°C, overcast", text)

    def test_weather_error_is_not_a_guess(self):
        with patch.object(jarvis_brain, "get_weather", return_value={"error": "No data"}):
            self.assertIn("unavailable", live.run_intent(("get_weather", "Unknown"), "Weather in Unknown"))

    def test_hardware_formatting(self):
        data = {"cpu": [{"Name": "Test CPU", "NumberOfCores": 16, "NumberOfLogicalProcessors": 24}],
                "gpu": [{"Name": "Test GPU", "DriverVersion": "1.0"}], "nvidia_vram": [{"name": "Test GPU", "mib": 8192}],
                "ram_installed_gib": 32, "ram_usable_gib": 31.9, "ram": [{"Capacity": 16*2**30, "ConfiguredClockSpeed": 5600}]}
        with patch.object(live, "hardware_info", return_value=data):
            text = live.run_intent(("hardware_info", ""), "My computer specifications")
        self.assertIn("16 cores, 24 threads", text)
        self.assertIn("8192 MiB", text)
        self.assertIn("32 GiB installed", text)

    def test_screen_consent_guard(self):
        with patch.object(assistant_tools, "read_screen", return_value="Visible window") as screen:
            self.assertIn("Only look", live.run_intent(("read_screen", "describe"), "send it"))
            screen.assert_not_called()
            self.assertEqual(live.run_intent(live.match_intent("Take a screenshot and describe what you see."),
                                           "Take a screenshot and describe what you see."), "Visible window")
            screen.assert_called_once()

    def test_rss_fallback(self):
        failed = ToolResult(tool_name="web_search", content="Search error: No results", success=False)
        with patch.object(WebSearchTool, "_search_providers", return_value=failed), patch.object(live, "news_rss", return_value="Headline\nSource: https://news.google.com/test"):
            result = WebSearchTool().search_only("Android news")
            self.assertTrue(result.success)
            self.assertEqual(result.metadata["engine"], "google_news_rss")
            self.assertIn("Headline", result.content)

    def test_no_fabricated_search_results(self):
        with patch.object(jarvis_brain, "web_search", return_value={"success": False}):
            self.assertIn("could not verify", live.run_intent(("web_search", "Android news"), "Search the internet for Android news"))

    def test_rss_parser(self):
        xml = b'<rss><channel><item><title>Example Android headline</title><source>Publisher</source><pubDate>Thu, 03 Dec 2026 10:00:00 GMT</pubDate><link>https://news.google.com/rss/articles/example</link></item><item><title>Bad link</title><link>javascript:bad</link></item></channel></rss>'
        def handler(request):
            self.assertEqual(request.url.host, "news.google.com")
            return httpx.Response(200, content=xml)
        client = httpx.Client(transport=httpx.MockTransport(handler))
        with client, patch.object(live.httpx, "stream", side_effect=client.stream):
            result = live.news_rss("Android news")
        self.assertIn("Example Android headline", result)
        self.assertIn("Publisher", result)
        self.assertNotIn("Bad link", result)

    def test_main_chat_local_only(self):
        app = FastAPI()
        app.state.engine = object()
        app.include_router(routes.router)
        async def exercise():
            transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 12345))
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8000") as client:
                payload = {"model": MODEL, "messages": [{"role": "user", "content": "Weather in Ahmedabad"}],
                           "lumi_desktop_intent": True, "stream": True}
                allowed = await client.post("/v1/chat/completions", json=payload, headers={"Origin": "http://127.0.0.1:8000"})
                self.assertEqual(allowed.status_code, 200)
                self.assertIn("Verified weather", allowed.text)
                self.assertIn("[DONE]", allowed.text)
                denied = await client.post("/v1/chat/completions", json=payload, headers={"Origin": "https://example.com"})
                self.assertEqual(denied.status_code, 403)
                absent = await client.post("/v1/chat/completions", json=payload)
                self.assertEqual(absent.status_code, 403)
        with patch.object(live, "run_intent", return_value="Verified weather") as execute:
            asyncio.run(exercise())
        execute.assert_called_once()


if __name__ == "__main__":
    unittest.main()
