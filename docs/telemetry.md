# Traces (OpenTelemetry, Arize Phoenix)

`codex-acp` can send a trace of each Codex turn over OTLP/HTTP (protobuf), in the
[OpenInference](https://github.com/Arize-ai/openinference) conventions that [Arize Phoenix](https://phoenix.arize.com/)
reads: the turn, each call of the model with its messages and token usage, and each tool call. It is off unless an
OTLP endpoint is set. Tracing never changes a turn: an export that fails is logged and dropped, and an event that
cannot be recorded is skipped.

## Settings

| Variable | Meaning |
|---|---|
| `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` | The traces URL, e.g. `http://phoenix:6006/v1/traces`. Setting it turns tracing on. |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | The OTLP base URL, used when the traces URL is unset (`/v1/traces` is appended). |
| `OTEL_SERVICE_NAME` | The service name of the spans and the turn's `agent.name` (default `codex-agent`). |
| `PHOENIX_PROJECT_NAME` | The Phoenix project: the `x-project-name` header and `openinference.project.name` (default `default`). |
| `PHOENIX_API_KEY` | Sent as `Authorization: Bearer …` when set. |
| `OTEL_CAPTURE_LLM_MESSAGES` | `true` records the messages of each model call and the tool definitions it was given. Otherwise a model call keeps its message roles and names, the names of the tools it called and its token counts only. |
| `OTEL_CAPTURE_TOOL_OUTPUT` | Whose output a trace records: `true` (every tool), `false` or unset (none), or tool names with `*` wildcards, comma-separated, each matched against a tool's name (`exec`, `exec_command`, `mcp__knowledge__knowledge_search`) and an MCP tool's own name (`knowledge_search`). A failed tool's error is recorded whatever the setting. In code mode a script's result (`exec`, `wait`) holds what it printed, the output of the tools it called among it: once a script ran a tool whose output is not recorded, no script result of the turn is, and a failed script keeps its error only. |

## Spans

| Span | Kind | What it holds |
|---|---|---|
| `agent_turn` | AGENT | One Codex turn: `input.value` (its prompt; from its first Buzz event block, without the context block before it), `output.value` (the agent's final answer, or everything it said when Codex labels none), `session.id`, `user.id`, `metadata`, `tag.tags`, `codex.turn.status`, `codex.llm_calls` and the turn's tokens under `codex.turn.token_count.*`. |
| `helper_turn` | CHAIN | A turn of an ephemeral thread the adapter starts for itself (it names a conversation with a cheap model): the same model-call spans under it, tagged `codex-helper`, with no session and no user, so that it is neither a turn of the agent nor part of a Buzz thread's session; its tokens are still counted. An [ephemeral ACP session](ephemeral-sessions.md) is not one: its turns and its sub-agents' turns are `agent_turn`s. |
| `llm:<model>` | LLM | One response of the model: `llm.input_messages.*` (what was fed to the model since its previous call: the tools, the instructions, the user's messages, tool outputs), `llm.output_messages.0.*` (its text and tool calls), `codex.reasoning` (its reasoning summaries), `llm.tools.*` (the tool definitions, on the call that was given them), `llm.invocation_parameters`, and `llm.token_count.*` with `prompt_details.cache_read`, `prompt_details.cache_write` and `completion_details.reasoning`. |
| `tool:<name>` | TOOL | One tool call: `tool.name`, `tool.call_id`, `tool.parameters` (and `input.value`), `output.value` when recorded, `tool.is_error`, `tool.output_bytes`, and for the tools Codex runs `codex.exit_code` and `codex.duration_ms`. |
| `steer` | CHAIN | A message steered into the running turn (`turn/steer`). It ends when Codex takes the message into the turn (`steer.delivered=true`), or with the turn. |

The model's own tool calls (`exec` in Codex's code mode; `exec_command`, `apply_patch` and the other tools when it calls
them directly) run from the call to its recorded output. The tools Codex runs for them are their children: commands
(`exec_command`), MCP tools (`mcp__<server>__<tool>`), file changes (`apply_patch`), `web_search`, `view_image`,
`image_generation` and the sub-agent tools (`spawn_agent`, `wait_agent`, `send_message` …). A sub-agent's turn is traced
under the tool call that started it, in its parent's session.

### Sessions

A turn's prompt from buzz-acp, the ACP bridge of the Buzz team chat, carries the Nostr event that started it
(`Event ID:`, `Channel:`, `From:` and `Parsed: root=… parent=…` lines). The turn's `session.id` is then the Buzz thread's root event,
so that Phoenix's Sessions view shows a thread as one session; `user.id` is the sender's public key, and the ids go to
`nostr.*` attributes and `metadata`. Any other prompt's `session.id` is the ACP session id.

## How model calls are read

A new session starts its Codex thread with `experimentalRawEvents` (an experimental `thread/start` field). The
app-server then sends `rawResponseItem/completed` for each item recorded into the thread's history and
`rawResponse/completed` with the exact usage of each model call: a model call is the items fed to the model since the
previous call, then the items it answered, ended by its `rawResponse/completed`.

Codex takes the field on `thread/start` only, so a resumed or forked thread has no raw events. Its model calls are taken
from the turn's items instead, one call for each `thread/tokenUsage/updated`: the user's message, the tool calls and
their output, the agent's messages and reasoning, without the instructions and the tool definitions.

## What a trace never holds

Every value is cut (8,192 characters for a message, a tool's input or its output) and its secrets are masked first:

- the values, and their base64, of the environment variables whose names say they hold a secret (`TOKEN`, `SECRET`,
  `PASSWORD`, `API_KEY`, `PRIVATE_KEY`, `CREDENTIAL`, `AUTH_TAG` …);
- keys known by their shape: Nostr `nsec1…`, `sk-…` API keys, GitLab and GitHub tokens, Google OAuth tokens, JWTs;
- values known by their place: `PRIVATE-TOKEN` and `Authorization` headers, a URL's password, and the token fields of
  JSON (`access_token`, `refresh_token`, `id_token`, `api_key`), as in Codex's `auth.json`;
- the URL of each MCP server that the client gives the adapter, and its query string and header values of 8
  characters or more (Codex's errors quote the URL).

One turn records at most 400 model calls, 1,000 tool calls and 200 steered messages; a model call shows at most 48
input messages (the newest) and 64 tool definitions. A turn still running when the adapter is killed is not exported.
