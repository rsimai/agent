# Frontend Integration Notes

This project uses stdio transport only via `my_agent/stdio_server.py`.

Filesystem capabilities are provided by MCP at the agent layer (`my_agent/agent.py`),
using the system `mcp-filesystem-server` binary.

## Stdio Transport (Cockpit-Friendly)

Preferred spawn command:

```bash
/home/someone/git/agent/run_my_agent_stdio
```

Alternative command (only if working directory is `/home/someone/git/agent`):

```bash
python3 -m my_agent.stdio_server
```

The process reads JSON lines from `stdin` and writes JSON lines to `stdout`.

Environment loading:

- On startup, the server auto-loads `.env` from `my_agent/.env` (and then `./.env` if present).
- Existing environment variables are preserved and are not overwritten by `.env` values.
- Optional MCP env vars:
- `MCP_FILESYSTEM_COMMAND` (default: `mcp-filesystem-server`)
- `MCP_FILESYSTEM_ROOTS` (comma-separated list of allowed directories)
- `MCP_FILESYSTEM_ROOT` (single-directory fallback if `MCP_FILESYSTEM_ROOTS` is empty)
- `MCP_FILESYSTEM_TOOLS` (comma-separated tool names, default: all tools)
- `MCP_REQUIRE_CONFIRMATION` (default: `true`)
- `MCP_CONFIRMATION_MODE`:
- `adk` (default): native ADK confirmation events (best for stdio `approval_decision` flow)
- `chat`: disables ADK confirmation events and uses model-driven yes/no prompting (useful for `adk run`)

Examples:

```bash
MCP_FILESYSTEM_ROOTS="/home/someone/git/agent,/tmp"
MCP_FILESYSTEM_TOOLS="list_directory,read_file"
```

For `adk run` yes/no interactions:

```bash
MCP_CONFIRMATION_MODE="chat"
```

In `chat` mode, filesystem confirmation is a two-step flow:

1. First filesystem request returns a confirmation message.
2. Next user message `yes` executes the pending tool call; `no` cancels it.

## Cockpit Message Schema

Common request envelope:

```json
{"id":"<string>","type":"<message_type>","...":"..."}
```

Common response envelope:

```json
{"id":"<string>","type":"<response_type>","...":"..."}
```

Supported requests:

```json
{"id":"1","type":"ping"}
{"id":"2","type":"chat","message":"list files in /tmp","user_id":"u1","session_id":"s1"}
{"id":"3","type":"approval_decision","user_id":"u1","session_id":"s1","decisions":[{"confirmation_call_id":"adk-req-1","approved":true}]}
{"id":"3","type":"shutdown"}
```

Typical responses:

```json
{"id":"1","type":"pong"}
{"id":"2","type":"result","session_id":"s1","needs_approval":false,"pending_tool_calls":[],"reply":"..."}
{"id":"2","type":"approval_request","session_id":"s1","needs_approval":true,"pending_tool_calls":[{"confirmation_call_id":"adk-req-1","original_call_id":"tool-call-1","name":"list_directory","args":{"path":"/tmp"},"hint":"Please approve...","payload":null}],"reply":"Tool use requires user approval."}
{"id":"2","type":"error","code":"missing_credentials","message":"..."}
{"id":"3","type":"bye"}
```

## Yes/No Tool Approval Flow

1. Send `type="chat"`.
2. If response is `type="approval_request"`, show tool name and args to user.
3. Send `type="approval_decision"` with the `confirmation_call_id` and `approved=true` or `approved=false`.
4. Shortcut: if there are pending approvals, you can also send `type="chat"` with message `yes` or `no`.
4. Render result. If multiple confirmations are returned, send multiple decision entries.

Approval follow-up request example:

```json
{"id":"11","type":"approval_decision","user_id":"u1","session_id":"s1","decisions":[{"confirmation_call_id":"adk-req-1","approved":true}]}
```

## Cockpit Implementation Notes

- Spawn as the target local user with least privilege.
- Keep one process per chat session or track session IDs if sharing process.
- Enforce max request size, idle timeout, and process restart on hangs.
- Treat any `type="error"` response as non-retryable unless it is a transport timeout.
- If using Gemini models, set `GOOGLE_API_KEY` in the process environment.
