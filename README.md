# Multi-Agent AI Assistant

A self-hosted personal assistant for one user: voice and text capture, specialist LLM agents over
your own data in PostgreSQL, and MCP in both directions. The Python package and CLI are named
`chief_of_staff`.

## What it does

- Captures text, voice and images from a PWA chat over WebSocket and HTTP, and files them as notes,
  tasks, expenses, workouts or projects.
- Answers questions through four specialist agents (financial, productivity, health, strategy) that
  call tools over your data and can hand off to each other.
- Imports N26 transactions (Gmail parsing or CSV), categorizes them with an LLM and holds them for
  approval.
- Embeds notes in pgvector (1536 dimensions) for semantic search by cosine distance.
- Exposes note, task and search tools to MCP clients, and lets its agents call external MCP servers.

## How it works

A message is transcribed if it is audio, then one model call returns the intent (store, query or
chat), a category and a short reply. Stores are persisted; queries go to a router that picks an agent.

| Decision | Why, and the trade-off | Where (`src/chief_of_staff/`) |
|----------|------------------------|-------------------------------|
| Ports for external services | LLM, embeddings, speech, bank and repository interfaces keep vendors replaceable. | `domain/ports/`, `infra/` |
| Classify and reply in one call | One round trip instead of two; a second model call is spent only on queries. | `domain/services/unified_chat.py` |
| Router, then specialist | Each agent sees a small tool set. Handoffs are capped and loops detected. | `domain/services/agents/orchestrator_v2.py` |
| Provider fallback | Any OpenAI error retries on Anthropic. | `infra/llm/fallback.py` |
| Model-written SQL is untrusted | Parsed to an AST, checked against table, column and function allowlists, then run read-only with a timeout on a non-superuser role. Off until that role exists. | `domain/services/finance_insights.py` |
| Fail-closed authentication | Tailscale identity (loopback only, same-origin for writes) or a bearer key. Only `/health` is open. | `apps/api/auth.py` |
| MCP data isolation | Untrusted external tools go to a separate agent with no internal tools or history, and one turn cannot mix both. Cross-source requests are refused. | `domain/services/agents/base.py`, `infra/mcp/` |
| One composition root | The API and the MCP server share the wiring; the MCP server loads no audio models. | `apps/container.py` |

The PWA escapes server, model and email content before rendering it, and every response carries
security headers ([`apps/api/security_headers.py`](src/chief_of_staff/apps/api/security_headers.py)).

## Stack

- Python 3.12+, FastAPI, SQLAlchemy (async), Alembic
- PostgreSQL 16 with pgvector
- OpenAI (primary) and Anthropic (fallback)
- Speech: Groq Whisper or local faster-whisper; OpenAI text-to-speech
- MCP Python SDK, sqlglot
- Vanilla HTML and JavaScript PWA

## Run it locally

Requires Python 3.12+, [uv](https://docs.astral.sh/uv/), Docker and an OpenAI API key.

```bash
git clone https://github.com/RenatoLagos/multi-agent-assistant.git
cd multi-agent-assistant
uv sync --extra dev

cp .env.example .env
# Set OPENAI_API_KEY and at least one of COS_API_KEY or AUTH_TAILSCALE_LOGINS.
# Replace the other placeholder values, or clear the ones for features you do not use.

docker compose -f infra/compose/docker-compose.yml up -d
uv run alembic upgrade head
uv run cos-serve
```

The API listens on `127.0.0.1:8000`. A browser cannot send the API key, so using the web UI
requires [`tailscale serve`](docs/configuration.md#remote-access--authentication). Without
`GROQ_API_KEY`, the first start downloads a local Whisper model.

To use it as an MCP server (no `cos-serve` needed):

```bash
claude mcp add chief-of-staff -- uv --directory /path/to/multi-agent-assistant run cos-mcp
```

Configuration guides:

- [Remote access and authentication](docs/configuration.md#remote-access--authentication)
- [MCP server](docs/configuration.md#mcp-server)
- [MCP client](docs/configuration.md#mcp-client-external-servers)
- [Finance query role](docs/configuration.md#finance-query-role-required-for-finance-questions)

## Tests

```bash
uv run pytest tests/unit          # no database or API keys needed
uv run pytest tests/integration   # needs PostgreSQL
```

The JavaScript escaping helpers are tested under Node and skipped if it is not installed.

## Status and limits

A personal tool, self-hosted for a single user. There are no accounts or multi-tenancy.

- Data is stored locally, but inference, embeddings and text-to-speech use cloud APIs.
- Provider fallback covers the chat classify-and-reply call, not the router, the specialist agents
  or finance queries, which call OpenAI directly.
- Chat answers do not yet retrieve from semantic memory. Vector search is exposed through the MCP
  `search_notes` tool; in-app agents read structured tables.
- The hexagonal boundary is partial: several domain services query the ORM directly.
- The CSP still allows inline scripts; output escaping is the primary XSS defense.
- External MCP servers are not reconnected if they die.

---

Built by Renato Lagos:
[portfolio](https://porfolio-renatolagos-projects.vercel.app) |
[LinkedIn](https://www.linkedin.com/in/renato-lagos/)
