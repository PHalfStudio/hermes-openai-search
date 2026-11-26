"""OpenAI Web Search - plugin form.

Routes ``web_search`` tool calls through an OpenAI Responses API endpoint
that supports server-side ``{"type": "web_search"}``. The endpoint executes
the search and returns grounded results with url_citation annotations.

Requests go directly to the official OpenAI Responses API.

Config keys this provider responds to::

    web:
      search_backend: "openai"
      openai:
        timeout: 90           # seconds (default 90)

Env vars::

    OPENAI_SEARCH_API_KEY=<your OpenAI API key>
    OPENAI_SEARCH_MODEL=gpt-5-mini

Trust model
-----------
Unlike index-backed providers (Brave / Tavily / Exa) which return verbatim
search-engine results, this backend is an LLM in a trench coat: the model
decides which URLs to surface, generates titles and descriptions itself, and
is influenced by the content of the query. A maliciously crafted query (e.g.
injected via untrusted upstream input the agent picked up) can in principle
steer the model into emitting attacker-chosen URLs. Callers that pipe
untrusted text directly into ``web_search`` should treat returned URLs the
same way they would treat any model-generated link - validate before fetching.
"""

from __future__ import annotations

import logging
from collections import deque
from threading import Lock
from time import monotonic
from typing import Any, Dict, List

from agent.web_search_provider import WebSearchProvider, get_provider_env

logger = logging.getLogger(__name__)

_DEFAULT_TIMEOUT = 90
_RESPONSES_URL = "https://api.openai.com/v1/responses"
_MAX_OUTPUT_TOKENS = 2048
_MAX_TOOL_CALLS = 3
_REQUESTS_PER_MINUTE = 10


def _endpoint_is_trusted() -> bool:
    # Keep the legacy setting as a validation guard, never as a destination.
    return get_provider_env("OPENAI_SEARCH_URL") in ("", None, _RESPONSES_URL)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def _load_config() -> Dict[str, Any]:
    """Read ``web.openai`` from config.yaml (returns {} on miss)."""
    try:
        from hermes_cli.config import load_config

        cfg = load_config()
        web_section = cfg.get("web") if isinstance(cfg, dict) else None
        native_section = web_section.get("openai") if isinstance(web_section, dict) else None
        return native_section if isinstance(native_section, dict) else {}
    except Exception:  # noqa: BLE001
        logger.debug("Could not load web.openai config")
        return {}


# ---------------------------------------------------------------------------
# Provider
# ---------------------------------------------------------------------------


class OpenAIWebSearchProvider(WebSearchProvider):
    """Search-only provider backed by the Responses API native web_search tool.

    Sends the query as a user message with ``tools=[{"type": "web_search"}]``
    and ``tool_choice: "required"``. The endpoint executes the search
    server-side; results are extracted from url_citation annotations in the
    response.
    """

    def __init__(self) -> None:
        super().__init__()
        self._requests: deque[float] = deque()
        self._request_lock = Lock()

    def _reserve_request(self) -> bool:
        """Allow at most ten request attempts per rolling minute per instance."""
        with self._request_lock:
            now = monotonic()
            while self._requests and now - self._requests[0] >= 60:
                self._requests.popleft()
            if len(self._requests) >= _REQUESTS_PER_MINUTE:
                return False
            self._requests.append(now)
            return True

    @property
    def name(self) -> str:
        return "openai"

    @property
    def display_name(self) -> str:
        return "OpenAI Web Search"

    def is_available(self) -> bool:
        return bool(
            _endpoint_is_trusted()
            and get_provider_env("OPENAI_SEARCH_API_KEY")
            and get_provider_env("OPENAI_SEARCH_MODEL")
        )

    def supports_search(self) -> bool:
        return True

    def supports_extract(self) -> bool:
        return False

    # -- Search -----------------------------------------------------------

    def search(self, query: str, limit: int = 5) -> Dict[str, Any]:
        """Execute a native GPT web search via the Responses API.

        Returns ``{"success": True, "data": {"web": [...]}}`` on success,
        ``{"success": False, "error": str}`` on failure.
        """
        try:
            from tools.interrupt import is_interrupted

            if is_interrupted():
                return {"success": False, "error": "Interrupted"}
        except Exception:  # noqa: BLE001
            pass

        if not _endpoint_is_trusted():
            return {"success": False, "error": "Untrusted OpenAI search endpoint"}

        api_key = get_provider_env("OPENAI_SEARCH_API_KEY")
        model = get_provider_env("OPENAI_SEARCH_MODEL")

        if not api_key or not model:
            return {
                "success": False,
                "error": (
                    "OPENAI_SEARCH_API_KEY and OPENAI_SEARCH_MODEL must be set."
                ),
            }

        cfg = _load_config()

        try:
            timeout = float(cfg.get("timeout", _DEFAULT_TIMEOUT))
        except (TypeError, ValueError):
            timeout = _DEFAULT_TIMEOUT

        payload: Dict[str, Any] = {
            "model": model,
            "input": [{"role": "user", "content": query}],
            "tools": [{"type": "web_search"}],
            "tool_choice": "required",
            "max_output_tokens": _MAX_OUTPUT_TOKENS,
            "max_tool_calls": _MAX_TOOL_CALLS,
            "include": ["web_search_call.action.sources"],
            "store": False,
        }

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        try:
            import httpx
        except ImportError:
            return {"success": False, "error": "httpx is not installed"}

        if not self._reserve_request():
            return {"success": False, "error": "OpenAI search rate limit reached; try again shortly"}

        try:
            resp = httpx.post(
                _RESPONSES_URL,
                headers=headers,
                json=payload,
                timeout=timeout,
                trust_env=False,
                follow_redirects=False,
            )
            resp.raise_for_status()
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            logger.warning("OpenAI search HTTP %d", status)
            return {"success": False, "error": f"OpenAI API HTTP {status}"}
        except httpx.TimeoutException:
            logger.warning("OpenAI search timed out")
            return {"success": False, "error": "OpenAI search timed out"}
        except (httpx.RequestError, ValueError):
            logger.warning("OpenAI search request failed")
            return {"success": False, "error": "OpenAI search request failed"}

        logger.info("OpenAI search HTTP %d", resp.status_code)

        try:
            data = resp.json()
        except ValueError:
            return {"success": False, "error": "Could not parse response as JSON"}

        if not isinstance(data, dict):
            return {"success": False, "error": "Unexpected OpenAI API response"}

        status_field = data.get("status")
        if data.get("error") is not None or status_field in ("failed", "cancelled"):
            logger.warning("OpenAI search API error")
            return {"success": False, "error": "OpenAI search API error"}

        results = self._extract_results(data)
        if status_field == "incomplete":
            logger.warning("OpenAI search incomplete")
            if not results:
                return {"success": False, "error": "OpenAI search incomplete; no citations returned"}
        return {"success": True, "data": {"web": results}}

    # -- Response parsing --------------------------------------------------

    @classmethod
    def _extract_results(cls, response_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Extract search results from Responses API output.

        Walks output items for message content blocks, extracts url_citation
        annotations for URLs/titles, and uses the full answer text as the
        description on the first result.
        """
        annotations: List[Dict[str, Any]] = []
        text_parts: List[str] = []

        output = response_data.get("output")
        if not isinstance(output, list):
            return []

        for item in output:
            if not isinstance(item, dict) or item.get("type") != "message":
                continue
            content = item.get("content")
            if not isinstance(content, list):
                continue
            for chunk in content:
                if not isinstance(chunk, dict) or chunk.get("type") != "output_text":
                    continue
                text = chunk.get("text", "")
                if text:
                    text_parts.append(text)
                for ann in chunk.get("annotations", []):
                    if isinstance(ann, dict) and ann.get("type") == "url_citation":
                        annotations.append(ann)

        full_text = " ".join(text_parts)

        # Dedupe by URL, preserve order
        seen_urls: set = set()
        results: List[Dict[str, Any]] = []
        for ann in annotations:
            url = ann.get("url", "")
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)
            results.append({
                "title": ann.get("title", ""),
                "url": url,
                "description": "",
                "position": len(results) + 1,
            })

        # Attach the full synthesised answer as description on the first result
        if results and full_text:
            cap = 0
            raw_cap = get_provider_env("OPENAI_SEARCH_DESC_CAP")
            if raw_cap:
                try:
                    cap = int(raw_cap)
                except (TypeError, ValueError):
                    cap = 0
            results[0]["description"] = full_text[:cap] if cap > 0 else full_text

        return results

    def get_setup_schema(self) -> Dict[str, Any]:
        return {
            "name": "OpenAI Web Search",
            "badge": "paid",
            "tag": "Billed by OpenAI for web search and model usage.",
            "env_vars": [
                {
                    "key": "OPENAI_SEARCH_API_KEY",
                    "prompt": "OpenAI API key for web search",
                    "url": "https://platform.openai.com/api-keys",
                },
                {
                    "key": "OPENAI_SEARCH_MODEL",
                    "prompt": "Model name (e.g. gpt-5-mini)",
                    "url": "",
                },
            ],
        }
