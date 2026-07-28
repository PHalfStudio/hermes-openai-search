"""OpenAI Web Search - plugin form.

Routes ``web_search`` tool calls through an OpenAI Responses API endpoint
that supports server-side ``{"type": "web_search"}``. The endpoint executes
the search and returns grounded results with url_citation annotations.

Works with any Responses-API-compatible endpoint that supports the native
web_search tool - OpenAI, OpenRouter, or any compatible proxy.

Config keys this provider responds to::

    web:
      search_backend: "openai"
      openai:
        timeout: 90           # seconds (default 90)

Env vars::

    OPENAI_SEARCH_URL=https://openrouter.ai/api/v1/responses
    OPENAI_SEARCH_API_KEY=sk-...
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
from typing import Any, Dict, List

from agent.web_search_provider import WebSearchProvider, get_provider_env

logger = logging.getLogger(__name__)

_DEFAULT_TIMEOUT = 90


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
    except Exception as exc:  # noqa: BLE001
        logger.debug("Could not load web.openai config: %s", exc)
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

    @property
    def name(self) -> str:
        return "openai"

    @property
    def display_name(self) -> str:
        return "OpenAI Web Search"

    def is_available(self) -> bool:
        return bool(
            get_provider_env("OPENAI_SEARCH_URL")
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

        url = get_provider_env("OPENAI_SEARCH_URL")
        api_key = get_provider_env("OPENAI_SEARCH_API_KEY")
        model = get_provider_env("OPENAI_SEARCH_MODEL")

        if not url or not api_key or not model:
            return {
                "success": False,
                "error": (
                    "OPENAI_SEARCH_URL, OPENAI_SEARCH_API_KEY, and "
                    "OPENAI_SEARCH_MODEL must all be set."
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

        logger.info(
            "openai web search: '%s' (model=%s, endpoint=%s)",
            query, model, url,
        )

        try:
            resp = httpx.post(url, headers=headers, json=payload, timeout=timeout)
            resp.raise_for_status()
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code if exc.response is not None else 0
            body = ""
            try:
                body = exc.response.text[:300] if exc.response is not None else ""
            except Exception:  # noqa: BLE001
                pass
            logger.warning("openai search HTTP %d: %s", status, body)
            return {"success": False, "error": f"HTTP {status}: {body}".rstrip()}
        except httpx.RequestError as exc:
            logger.warning("openai search request error: %s", exc)
            return {"success": False, "error": f"Request failed: {exc}"}

        try:
            data = resp.json()
        except Exception:  # noqa: BLE001
            return {"success": False, "error": "Could not parse response as JSON"}

        # Check for error envelope (HTTP 200 with error body)
        api_error = data.get("error") if isinstance(data, dict) else None
        if isinstance(api_error, dict):
            err_msg = api_error.get("message") or api_error.get("code") or "unknown"
            return {"success": False, "error": f"API error: {err_msg}"}

        # Check response status
        status_field = data.get("status") if isinstance(data, dict) else None
        if status_field == "incomplete":
            incomplete = data.get("incomplete_details") or {}
            reason = incomplete.get("reason", "unknown")
            logger.warning("openai search incomplete: %s", reason)
            # Still try to extract whatever results came back

        results = self._extract_results(data)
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
            "badge": "free",
            "tag": "Server-side search via Responses API (OpenAI, OpenRouter, or compatible proxy).",
            "env_vars": [
                {
                    "key": "OPENAI_SEARCH_URL",
                    "prompt": "Responses API endpoint URL",
                    "url": "",
                },
                {
                    "key": "OPENAI_SEARCH_API_KEY",
                    "prompt": "API key for the endpoint",
                    "url": "",
                },
                {
                    "key": "OPENAI_SEARCH_MODEL",
                    "prompt": "Model name (e.g. gpt-5-mini)",
                    "url": "",
                },
            ],
        }
