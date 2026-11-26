import importlib.util
import sys
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import httpx


def load_provider():
    # The plugin runs inside Hermes; keep these checks independent of its install.
    agent = ModuleType("agent.web_search_provider")
    agent.WebSearchProvider = object
    agent.get_provider_env = lambda name: ""
    spec = importlib.util.spec_from_file_location(
        "search_provider_under_test", Path(__file__).resolve().parents[1] / "provider.py"
    )
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"agent.web_search_provider": agent}):
        spec.loader.exec_module(module)
    return module


provider = load_provider()
OFFICIAL = "https://api.openai.com/v1/responses"
QUERY = "private test query"
KEY = "fake-test-credential"


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.search = provider.OpenAIWebSearchProvider()
        self.env = {
            "OPENAI_SEARCH_API_KEY": KEY,
            "OPENAI_SEARCH_MODEL": "gpt-5-mini",
        }
        hermes_tools = ModuleType("tools.interrupt")
        hermes_tools.is_interrupted = lambda: False
        self.enterContext(patch.dict(sys.modules, {"tools.interrupt": hermes_tools}))
        self.enterContext(patch.object(provider, "get_provider_env", self.env.get))
        self.enterContext(patch.object(provider, "_load_config", return_value={}))
        self.post = self.enterContext(patch("httpx.post"))
        self.request = httpx.Request("POST", OFFICIAL)

    def respond(self, status=200, **kwargs):
        self.post.return_value = httpx.Response(status, request=self.request, **kwargs)

    def test_unsafe_destinations_are_rejected_before_any_request(self):
        for url in ("http://api.openai.com/v1/responses", "https://example.invalid/",
                    OFFICIAL + "?extra=1", OFFICIAL + "/"):
            with self.subTest(url=url):
                self.env["OPENAI_SEARCH_URL"] = url
                self.assertFalse(self.search.is_available())
                self.assertFalse(self.search.search(QUERY)["success"])
        self.post.assert_not_called()

    def test_official_request_retains_citations_and_enforces_limits(self):
        self.respond(json={"status": "completed", "output": [{
            "type": "message",
            "content": [{"type": "output_text", "text": "Grounded answer", "annotations": [
                {"type": "url_citation", "url": "https://example.org", "title": "Source"}
            ]}],
        }]})
        for url in (None, OFFICIAL):
            with self.subTest(url=url), self.assertLogs(provider.logger, level="INFO") as logs:
                self.env["OPENAI_SEARCH_URL"] = url
                self.assertTrue(self.search.is_available())
                result = self.search.search(QUERY)
                self.assertEqual(result["data"]["web"][0]["description"], "Grounded answer")
            self.assertNotIn(QUERY, " ".join(logs.output))
            self.assertEqual(self.post.call_args.args, (OFFICIAL,))
            options = self.post.call_args.kwargs
            self.assertIs(options["trust_env"], False)
            self.assertIs(options["follow_redirects"], False)
            self.assertEqual(options["headers"]["Authorization"], f"Bearer {KEY}")
            payload = options["json"]
            self.assertEqual(payload["input"], [{"role": "user", "content": QUERY}])
            self.assertIs(payload["store"], False)
            self.assertEqual(payload["max_output_tokens"], 2048)
            self.assertEqual(payload["max_tool_calls"], 3)

    def test_errors_omit_raw_http_and_transport_details(self):
        private = f"{QUERY} {KEY}"
        cases = [
            httpx.Response(401, request=self.request, text=private),
            httpx.Response(307, request=self.request, headers={"Location": "https://example.invalid/"}),
            httpx.Response(200, request=self.request, json={"error": {"message": private}}),
            httpx.Response(200, request=self.request, json={
                "status": "incomplete", "incomplete_details": {"reason": private},
            }),
            httpx.ConnectError(private, request=self.request),
            httpx.ReadTimeout(private, request=self.request),
        ]
        self.post.side_effect = cases
        for case in cases:
            with self.subTest(kind=type(case)), self.assertLogs(provider.logger) as logs:
                result = self.search.search(QUERY)
                self.assertFalse(result["success"])
            text = result["error"] + " ".join(logs.output)
            self.assertNotIn(KEY, text)
            self.assertNotIn(QUERY, text)
        self.assertEqual(self.post.call_count, len(cases))

    def test_rate_limit_counts_failed_attempts_and_reopens_after_a_minute(self):
        self.respond(503)
        with patch.object(provider, "monotonic") as clock, self.assertLogs(provider.logger):
            clock.return_value = 100
            for _ in range(10):
                self.assertEqual(self.search.search(QUERY)["error"], "OpenAI API HTTP 503")
            clock.return_value = 159.9
            self.assertIn("rate limit", self.search.search(QUERY)["error"])
            self.assertEqual(self.post.call_count, 10)
            clock.return_value = 160
            self.search.search(QUERY)
            self.assertEqual(self.post.call_count, 11)

    def test_setup_only_prompts_for_key_and_model(self):
        schema = self.search.get_setup_schema()
        self.assertEqual(schema["badge"], "paid")
        self.assertEqual(
            {item["key"] for item in schema["env_vars"]},
            {"OPENAI_SEARCH_API_KEY", "OPENAI_SEARCH_MODEL"},
        )
