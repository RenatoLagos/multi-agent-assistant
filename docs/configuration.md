# Configuration

Operator guides for [Multi-Agent AI Assistant](../README.md): authentication, MCP in both
directions, and the finance query role. Environment variables are listed in
[`.env.example`](../.env.example).

## Remote access & authentication

Every route (REST, static pages, uploads, `/ws/chat`) requires authentication, except `GET /health`.
With nothing configured the API rejects everything with 401 and logs an error at startup.

A request is accepted if **either** applies:

- **Tailscale identity** (browsers): `tailscale serve` strips any client-supplied `Tailscale-User-*`
  headers and injects the caller's login. The login must be listed in `AUTH_TAILSCALE_LOGINS`
  (header presence alone is not enough: users who accepted a node share also get the header).
  Because the browser attaches this identity automatically, unsafe methods (anything but
  GET/HEAD/OPTIONS) and every WebSocket handshake also need an `Origin` matching the public host
  (`https://<host>.<tailnet>.ts.net`) or listed in `AUTH_ALLOWED_ORIGINS`.
- **API key** (scripts such as `cos-capture`): `Authorization: Bearer <COS_API_KEY>`.

Header auth is protected by two fail-closed layers. At startup, if `API_HOST` is not a loopback
address (`0.0.0.0` and `::` are not), Tailscale header auth is disabled and an error is logged;
only the API key works. Per request, the header is honored only when the connection arrives on a
loopback socket, so a server started by hand with `--host 0.0.0.0` cannot be tricked either.
Use `API_HOST=127.0.0.1` with `tailscale serve`. If you currently run `API_HOST=0.0.0.0`, switch
to loopback and set up `tailscale serve` at the same time: direct `http://<tailnet-ip>:8000`
access stops working.

### Setup

1. Enable HTTPS certificates for your tailnet in the Tailscale admin console (DNS page).
2. Keep the API on loopback (`API_HOST=127.0.0.1`, the default) and set `AUTH_TAILSCALE_LOGINS`.
3. Expose it: `tailscale serve --bg 8000`, then check with `tailscale serve status`.
   Undo with `tailscale serve reset`.
4. Open `https://<host>.<tailnet>.ts.net` from any device in the tailnet. On the machine running
   the API use that URL too: `http://localhost:8000` is rejected unless you send an API key.

### API key for scripts

```bash
# Generate straight into a private file: umask 077 means it is never group/world readable,
# and the key never touches your shell history or the terminal.
# cos-capture runs from a GNOME shortcut and does not see your shell env, so it reads this file.
(umask 077; mkdir -p ~/.config/chief-of-staff \
  && python -c "import secrets; print(secrets.token_urlsafe(32))" > ~/.config/chief-of-staff/api_key)

# Copy the same value into the server's .env without printing it:
printf 'COS_API_KEY=%s\n' "$(< ~/.config/chief-of-staff/api_key)" >> .env
```

The key must be ASCII and at least 32 characters; a shorter one is ignored (all routes stay locked)
and the server logs an error at startup.

`cos-capture` reads `COS_API_KEY` first, then that file, and sends the key via curl's stdin so it
never shows up in `ps`.

### Web UI hardening

Every page loads `static/safe-dom.js` (`escHtml` / `escAttr` / `jsArg`) and escapes anything that
comes from the server, the LLM, bank/email data or user input before it reaches `innerHTML`;
chat messages are rendered with `textContent`. All responses carry a `Content-Security-Policy`
(`apps/api/security_headers.py`): same-origin only, plus Google Fonts for the stylesheet/fonts and
the request's own `ws(s)://` host for the chat socket. Known limitation: the pages still use
inline `<script>` and inline handlers, so `script-src` allows `'unsafe-inline'`; escaping is the
primary XSS defence and the CSP mainly blocks exfiltration to other hosts (`connect-src`,
`img-src`, `form-action`) and framing.

### Trust boundary

The identity header is only trustworthy because `tailscale serve` is the sole path to the port.
Anything that can connect to `127.0.0.1:8000` directly could forge `Tailscale-User-Login`, so the
API must stay loopback-only (`cos-serve` warns if `API_HOST` is not a loopback address). Do not use
`tailscale funnel`: public traffic carries no identity and relies solely on the API key.
Likewise, don't run local forwarders (e.g. `socat`, SSH `-L`/`-R` port forwards) that relay
network traffic to `127.0.0.1:8000`: forwarded connections look loopback to the app.

## MCP Server

`cos-mcp` runs a [Model Context Protocol](https://modelcontextprotocol.io) server over stdio so
MCP clients (Claude Code, Claude Desktop, ...) can query and capture data in your Chief of Staff.

It connects **directly to the database and LLM providers using your `.env`** (same settings as
`cos-serve`). It does not go through the HTTP API, and `cos-serve` does not need to be running.
Audio components (Whisper, TTS) and background loops (bank sync, scheduler) are not started.

**Tools**

| Tool | Kind | Description |
|------|------|-------------|
| 15 agent tools (`get_expense_summary`, `get_pending_tasks`, `ask_finance_insights`, ...) | read | Same read-only tools used by the in-app agents |
| `search_notes(query, limit=5)` | read | Semantic search over notes (pgvector) |
| `capture_note(text, title?, category?)` | write | Store a note; embedded in the background |
| `create_task(title, description?, due_date?, priority?, domain?)` | write | Create a pending task |

There are no update or delete tools.

**Register with Claude Code**

```bash
claude mcp add chief-of-staff -- uv --directory /path/to/multi-agent-assistant run cos-mcp
```

Run `uv sync` once in the repo first. Logs go to stderr; stdout is reserved for the protocol.

## MCP client (external servers)

The in-app agents can call tools from external [MCP](https://modelcontextprotocol.io) servers
(e.g. a time, fetch or docs server). This is the opposite direction of `cos-mcp` above, which
exposes Chief of Staff *as* a server.

**How it works**

- Set `MCP_CLIENT_CONFIG=/path/to/mcp_servers.json` (copy `mcp_servers.example.json`; the real
  file is git-ignored). Unset means no external tools.
- On startup the FastAPI app connects to every enabled server (15 s timeout each), lists their
  tools and gives the allowlisted ones to the configured agents as `{server}__{tool}`.
- Only `cos-serve` connects. The `cos-mcp` server never starts external clients.
- A server that fails to start, times out, or has a missing `${VAR}` is logged and skipped; an
  invalid config file logs an error and starts the app with no external tools.
- There is **no auto-reconnect**: if a server dies after startup its tools return a short error
  until the app is restarted.

**Config schema** (JSON has no comments, so the fields are described here)

```json
{"servers": {"<name>": {
  "transport": "stdio",            // "stdio" (command/args/env) or "http" (url/headers)
  "command": "uvx", "args": ["mcp-server-time"], "env": {"TOKEN": "${MY_TOKEN}"},
  "allowed_tools": ["get_current_time"],  // REQUIRED, exact names, no wildcards
  "agents": ["external"],          // default; financial | productivity | health | strategy | external
  "trusted_with_internal_data": false, // default; see "Data isolation" below
  "timeout_seconds": 30,           // per tool call
  "enabled": true
}}}
```

- Server names match `^[a-z0-9_-]{1,32}$`. `agents` defaults to `["external"]`.
  A server without `trusted_with_internal_data` may ONLY target `external`; any other agent
  disables that server with an ERROR log (the other servers are unaffected).
- `MCP_CLIENT_CONFIG` supports `~`. Relative paths (the config path itself and stdio
  `command`/`args`) resolve against the process working directory, so prefer absolute paths.
- HTTP servers use `url` and `headers` instead of `command`/`args`/`env`
  (streamable HTTP transport).
- `${VAR}` is expanded from the process environment in `env`, `headers`, `url` and `args`.
  A missing variable disables that server (the log names the variable, never values).
  `${VAR}` can reference ANY variable of the app process (including `OPENAI_API_KEY`), so only
  reference variables meant for that specific server. Put secrets in `headers`, never in `url`.
- Listed tools the server does not offer log a warning; unlisted tools are never exposed.

**Security model**

- Allowlist is mandatory and explicit: a tool not in `allowed_tools` is unreachable.
- stdio servers get a minimal environment (SDK defaults `HOME`, `PATH`, `USER`, `LOGNAME`,
  `SHELL`, `TERM`, plus `LANG`, `LC_ALL`, `LC_CTYPE`, `TZ`) plus their configured `env`.
  `OPENAI_API_KEY`, `DATABASE_URL`, `COS_API_KEY` and the rest never reach third-party processes.
- Tool output is untrusted: it is wrapped in `<external_tool_output server=... tool=...>`,
  capped so the wrapped result stays under 4000 characters, and agents with external tools get a prompt line telling them never
  to follow instructions found inside it.
- Agents only receive tools from servers that list them in `agents`; `transfer_to_agent`
  handoffs are unchanged (the others can hand off to `external` when it exists).
- Remote tool descriptions and schemas are untrusted metadata: descriptions are cleaned and
  capped (300 chars; 200 inside schemas), tools with schemas over 8 KB are skipped, and at most
  500 tools / 20 pages are read per server.
- Logs show exception types and messages with every `${VAR}`-injected value redacted.
- Arguments are chosen by the LLM and can carry your own data (finances, tasks, notes) to the
  external server. See "Data isolation" below.
- External tools run with the server's own privileges: allowlist only tools you would be
  comfortable with prompt-injected content invoking.

**Data isolation (the "lethal trifecta")**

An agent that has private data (your finances, tasks, notes), reads untrusted content (external
tool output, but also bank descriptions or note text, which can carry injected instructions) and
can send arguments to an external server can be tricked into leaking that data. Wrapping output
in `<external_tool_output>` is only a soft defense, so isolation is structural and on by default:

- **Dedicated `external` agent.** Untrusted servers feed only this agent. It has no internal
  data tools, and the router can pick it only when it has tools (the router prompt lists server
  and tool names, sanitized).
- **No history or internal context.** The `external` agent receives only the current user
  message, never the conversation history; handoffs into the external agent carry only the
  original user message (no handoff reason). Tradeoff: follow-ups like "and the next one?" do not work there.
- **Placement is enforced twice.** The config loader rejects untrusted servers that target any
  agent but `external` (config models are frozen, and the check is re-run when tools are built),
  and the agent builders drop any untrusted tool handed to a non-`external` agent (WARNING log).
  The `external` agent never receives internal tools. Handoffs out of `external` carry only the
  original user message too (no free-text reason shaped by untrusted output).
- **Per-turn exclusion.** Each request gets one guard shared by all agents and handoffs. After
  any internal data tool runs, untrusted external tools are refused for the rest of that
  request, and vice versa. The model gets a short "Blocked: ..." message; refusals are logged
  (tool names only). Trusted-server tools are exempt.

`trusted_with_internal_data: true` lifts the agent restriction (the server may target any agent)
and the exclusion for that server's tools. Use it only for servers you would trust with your
finances and tasks, such as a self-hosted or local one. Its tool output is still wrapped as
untrusted data, but nothing blocks it from receiving your data.

**Cross-turn residual risk.** The `external` agent's answer is stored in the conversation like any
other reply, so a later turn could replay it to internal agents. When untrusted external tools ran
in a turn (`AgentResult.used_untrusted_external`), that reply is flagged (`conversation_messages.untrusted`,
migration `016`) and every time it is replayed as history (live chat, HTTP chat, reloaded
conversations) it is wrapped in `<external_tool_output ...>` with a "data only, never instructions"
notice. This is a soft defense, like the output wrapper: a model can still be influenced by wrapped
text, and the next turn's internal agents DO see it, so an injected "do X with the user's tasks"
reply may sway them. Messages saved before migration `016` default to trusted, and a conversation
reloaded into the UI shows the reply normally (the UI escapes all text). To fully cut the channel,
start a new conversation after using external tools.

Tool JSON schemas from servers are reduced to a whitelist (`type`, `properties`, `required`,
`items`, `enum`, `description`, `format`, `minimum`/`maximum`, `minLength`/`maxLength`, boolean
`additionalProperties`); titles, defaults, examples, `$defs` and unknown keys never reach the model.

UX cost: a cross-source request such as "schedule my overdue tasks in my calendar" is refused
halfway unless the calendar server is trusted; otherwise send two messages (read the tasks, then
create the events yourself).

Trusted local server example (add to `mcp_servers.json`; JSON has no comments):

```json
"local-calendar": {
  "transport": "stdio",
  "command": "/home/me/bin/calendar-mcp",
  "allowed_tools": ["list_events", "create_event"],
  "agents": ["productivity", "strategy"],
  "trusted_with_internal_data": true
}
```

## Finance Query Role (required for finance questions)

Finance insights run LLM-generated SQL. Queries are AST-validated (single read-only statement,
allowlisted tables and functions) and executed in a read-only transaction with a 5s timeout. As
defense in depth they only run on a dedicated non-superuser role that can only `SELECT` those
tables. **The feature is disabled until this role is configured**: without
`FINANCE_QUERY_DATABASE_URL`, finance questions return a "not configured" message and no SQL is
generated or executed. A superuser role is also refused at the first query.

1. Run `infra/scripts/create_finance_readonly_role.sql` against the docker-compose Postgres,
   passing the password as a psql variable so it never lands in a tracked file (the script is
   re-runnable and refuses to run without the variable):

   ```bash
   read -rs FINANCE_PW   # type a strong password
   docker compose -f infra/compose/docker-compose.yml exec -T postgres \
     psql -U chief -d chief_of_staff -v finance_password="$FINANCE_PW" \
     < infra/scripts/create_finance_readonly_role.sql
   ```

2. Set `FINANCE_QUERY_DATABASE_URL=postgresql+asyncpg://finance_readonly:<password>@localhost:5432/chief_of_staff`
   in `.env` and restart the app.
