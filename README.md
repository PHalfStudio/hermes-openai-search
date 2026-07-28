# hermes-openai-search

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**OpenAI web search provider plugin for [Hermes Agent](https://github.com/NousResearch/hermes-agent).**

> Server-side agentic search. One tool call, grounded results, no external API keys.

`hermes-openai-search` replaces Hermes's built-in web search backends (Tavily,
SearXNG, DDGS, etc.) with server-side search via the OpenAI Responses API. The
search model visits pages, extracts content, and returns a grounded answer with
citations - replacing the typical two-step `web_search` + `web_extract` workflow
in a single call.

Works with any endpoint that supports the Responses API native `web_search` tool:

- **OpenAI** directly (`https://api.openai.com/v1/responses`)
- **OpenRouter** (`https://openrouter.ai/api/v1/responses`)
- Any Responses-API-compatible endpoint

## Table of contents

- [What it does](#what-it-does)
- [Quick start](#quick-start)
- [Configuration](#configuration)
- [Trust model](#trust-model)
- [File structure](#file-structure)
- [License](#license)

## What it does

With traditional search backends, a spec lookup typically requires:

1. `web_search` - returns 5 noisy snippets (~5K chars into context)
2. Model picks the best URL and calls `web_extract` (~10-15K chars)
3. Sometimes a second `web_extract` if the first page wasn't enough

Total: ~15-20K chars of context across 2-3 tool turns.

With this plugin, the same query returns ~5K chars of structured, accurate
content in one call. The search model already visited the page and extracted the
relevant information. Net savings: ~10-15K chars of context and 1-2 fewer tool
turns per search.

The search model performs agentic multi-search when needed - it may run multiple
queries, read pages, and synthesise results before returning a grounded answer
with `url_citation` annotations.

## Quick start

### Prerequisites

- [Hermes Agent](https://github.com/NousResearch/hermes-agent)
- An API key for a Responses-API-compatible endpoint
- A model that supports the Responses API native `web_search` tool (GPT-5 family and above, e.g. `gpt-5-mini`, `gpt-5.4-mini`, `gpt-5.6-luna`)

### Install the plugin

Clone into the web provider plugin directory:

```bash
git clone https://github.com/qxxaa/hermes-openai-search \
  ~/.hermes/plugins/web/hermes-openai-search
```

For a profile-specific install:

```bash
git clone https://github.com/qxxaa/hermes-openai-search \
  ~/.hermes/profiles/myprofile/plugins/web/hermes-openai-search
```

### Configure

Add the required environment variables to `~/.hermes/.env`:

```bash
OPENAI_SEARCH_URL=https://openrouter.ai/api/v1/responses
OPENAI_SEARCH_API_KEY=sk-or-v1-...
OPENAI_SEARCH_MODEL=openai/gpt-5-mini
```

### Activate it

The plugin has two names:

- Plugin manifest name: `web-openai`
- Web search backend name: `openai`

Both must be configured in `~/.hermes/config.yaml`:

```yaml
plugins:
  enabled:
    - web-openai

web:
  search_backend: openai
```

Restart Hermes after changing plugin or web backend config.

### Verify it loaded

Run:

```bash
hermes tools
```

The web search row should show `openai` as the active backend.

### Update it

```bash
cd ~/.hermes/plugins/web/hermes-openai-search && git pull --ff-only
```

Restart Hermes after updating.

## Configuration

### Required environment variables

| Variable | Description | Example |
|---|---|---|
| `OPENAI_SEARCH_URL` | Responses API endpoint | `https://openrouter.ai/api/v1/responses` |
| `OPENAI_SEARCH_API_KEY` | API key for the endpoint | `sk-or-v1-...` |
| `OPENAI_SEARCH_MODEL` | Model to use for search | `openai/gpt-5-mini` |

### Optional environment variables

| Variable | Description | Default |
|---|---|---|
| `OPENAI_SEARCH_DESC_CAP` | Max characters for the description field. Unset = uncapped. | Uncapped |

### Optional config.yaml

```yaml
web:
  openai:
    timeout: 90    # seconds, default 90
```

### Hermes self-install prompt

Paste this into a Hermes session to install and configure the plugin:

```
Install the hermes-openai-search plugin from github.com/qxxaa/hermes-openai-search.
Clone it to ~/.hermes/plugins/web/hermes-openai-search/ and configure:
- OPENAI_SEARCH_URL=<your endpoint>
- OPENAI_SEARCH_API_KEY=<your key>
- OPENAI_SEARCH_MODEL=<your model>
Set web.search_backend to "openai" in config.yaml and add "web-openai"
to plugins.enabled. Restart to activate.
```

## Trust model

Unlike index-backed providers (Brave, Tavily, Exa) which return verbatim
search-engine results, this backend routes through an LLM. The search model
decides which URLs to surface and generates descriptions itself. A maliciously
crafted query could in principle steer the model's URL selection. Treat returned
URLs with the same caution as any model-generated content.

## File structure

```
hermes-openai-search/
  README.md         # This file
  LICENSE           # MIT
  __init__.py       # Plugin registration
  provider.py       # WebSearchProvider implementation
  plugin.yaml       # Plugin manifest
```

## License

[MIT](LICENSE)
