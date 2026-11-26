# hermes-openai-search

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**OpenAI web search provider plugin for [Hermes Agent](https://github.com/NousResearch/hermes-agent).**

> Server-side search with citations. OpenAI bills for web search and model usage.

`hermes-openai-search` replaces Hermes's built-in web search backends (Tavily,
SearXNG, DDGS, etc.) with server-side search via the OpenAI Responses API. The
search model visits pages, extracts content, and returns a grounded answer with
citations - replacing the typical two-step `web_search` + `web_extract` workflow
in a single call.

This fork sends requests only to `https://api.openai.com/v1/responses`. It
ignores HTTP proxy and custom CA environment variables and does not follow
redirects. The host needs direct HTTPS access to OpenAI.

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

The search model can call the web search tool multiple times before returning an
answer with `url_citation` annotations. Each request allows up to **3 built-in
tool calls** and **2,048 output tokens**, including reasoning tokens. Each
provider instance allows **10 request attempts per rolling minute**, including
failed requests. The rate limit resets on restart and is not shared across
processes or machines. These limits do not set an account-wide spending cap.
See [OpenAI's Responses API reference](https://developers.openai.com/api/reference/resources/responses/methods/create)
for the request parameters.

## Quick start

### Prerequisites

- [Hermes Agent](https://github.com/NousResearch/hermes-agent)
- An [OpenAI Platform API key](https://platform.openai.com/api-keys)
- An OpenAI model that supports the Responses API native `web_search` tool, such as [GPT-5 mini](https://developers.openai.com/api/docs/models/gpt-5-mini)

### Install the plugin

Clone into the web provider plugin directory:

```bash
git clone https://github.com/PHalfStudio/hermes-openai-search \
  ~/.hermes/plugins/web/hermes-openai-search
```

For a profile-specific install:

```bash
git clone https://github.com/PHalfStudio/hermes-openai-search \
  ~/.hermes/profiles/myprofile/plugins/web/hermes-openai-search
```

### Configure

Add the required environment variables to `~/.hermes/.env`:

```bash
OPENAI_SEARCH_API_KEY=YOUR_OPENAI_API_KEY
OPENAI_SEARCH_MODEL=gpt-5-mini
```

When upgrading from 1.x, remove `OPENAI_SEARCH_URL` from the active profile's
environment, or leave it set to the exact official URL above. Any other value
blocks search. Use an OpenAI Platform key and an OpenAI model ID, without the
OpenRouter prefix. If you previously sent an OpenAI key to an endpoint you do not
trust, revoke it and configure a new key.

For separate Hermes profiles, use a dedicated search key for each profile's
`.env` so each key can be revoked independently. Keep those files out of Git.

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

### Pin and update it

Check out a reviewed commit before enabling the plugin. For updates, fetch and
review the new commit before explicitly changing the installed revision:

```bash
cd ~/.hermes/plugins/web/hermes-openai-search
git fetch origin
git switch --detach REVIEWED_COMMIT
```

Restart Hermes after updating.

## Configuration

### Required environment variables

| Variable | Description | Example |
|---|---|---|
| `OPENAI_SEARCH_API_KEY` | Dedicated OpenAI Platform API key | Your own API key |
| `OPENAI_SEARCH_MODEL` | Model to use for search | `gpt-5-mini` |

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
Install the hermes-openai-search plugin from github.com/PHalfStudio/hermes-openai-search.
Clone it to ~/.hermes/plugins/web/hermes-openai-search/ and check out a commit
I've reviewed. Ask me to set OPENAI_SEARCH_API_KEY locally in my profile's .env;
do not ask me to paste the key into chat. Set OPENAI_SEARCH_MODEL=gpt-5-mini
and remove any old OPENAI_SEARCH_URL override.
Set web.search_backend to "openai" in config.yaml and add "web-openai"
to plugins.enabled. Restart to activate.
```

## Trust model

The plugin sends the current query rather than the conversation history. It
requests `store: false` for the response; OpenAI's other data retention policies
still apply. Plugin logs omit search queries, response error bodies, and raw
network exceptions.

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
  tests/            # Offline request and response checks
```

Run the offline checks with `python -B -m unittest discover -s tests -v`
in a Python environment with `httpx` installed.

## License

[MIT](LICENSE)
