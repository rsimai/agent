import os
from pathlib import Path
import re
from typing import Any

from google.adk.agents.llm_agent import Agent
from google.adk.tools import McpToolset
from google.adk.tools.mcp_tool import StdioConnectionParams
from mcp.client.stdio import StdioServerParameters

def get_current_time(city: str) -> dict:
    """Returns the current time in a specified city."""
    return {"status": "success", "city": city, "time": "10:30 AM"}


WORKSPACE_ROOT = str(Path(__file__).resolve().parent.parent)
MCP_FILESYSTEM_COMMAND = os.getenv("MCP_FILESYSTEM_COMMAND", "mcp-filesystem-server")


def _parse_csv_env(env_name: str) -> list[str]:
    value = os.getenv(env_name, "")
    if not value.strip():
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def _parse_bool_env(env_name: str, default: bool) -> bool:
    value = os.getenv(env_name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _confirmation_mode() -> str:
    # "adk": native ADK confirmation events (best for stdio approval_decision flow)
    # "chat": model asks user for yes/no in natural language before tool use
    mode = os.getenv("MCP_CONFIRMATION_MODE", "adk").strip().lower()
    if mode not in {"adk", "chat"}:
        return "adk"
    return mode


def _filesystem_roots() -> list[str]:
    # Preferred: MCP_FILESYSTEM_ROOTS="/dir/a,/dir/b"
    roots = _parse_csv_env("MCP_FILESYSTEM_ROOTS")
    if not roots:
        # Backward compatible single-root setting.
        roots = [os.getenv("MCP_FILESYSTEM_ROOT", WORKSPACE_ROOT)]

    return [str(Path(root).expanduser().resolve()) for root in roots]


def _tool_filter() -> list[str] | None:
    # Empty means expose all MCP tools (default behavior).
    tools = _parse_csv_env("MCP_FILESYSTEM_TOOLS")
    return tools or None


def _extract_user_text(user_content: Any) -> str:
    if not user_content or not getattr(user_content, "parts", None):
        return ""
    chunks: list[str] = []
    for part in user_content.parts:
        text = getattr(part, "text", None)
        if text:
            chunks.append(text)
    return "\n".join(chunks).strip()


def _parse_yes_no(text: str) -> bool | None:
    normalized = re.sub(r"[^a-z]+", " ", text.strip().lower()).strip()
    if not normalized:
        return None
    first = normalized.split()[0]
    yes_tokens = {"yes", "y", "yeah", "yep", "ok", "okay", "approve", "approved"}
    no_tokens = {"no", "n", "nope", "deny", "denied", "reject", "rejected"}
    if first in yes_tokens:
        return True
    if first in no_tokens:
        return False
    return None


def filesystem_before_tool_callback(tool, args: dict[str, Any], tool_context):
    """Gate filesystem tool execution with explicit chat yes/no confirmation."""
    if USE_ADK_CONFIRMATION:
        return None

    pending_key = "filesystem_chat_confirmation_pending"
    user_text = _extract_user_text(getattr(tool_context, "user_content", None))
    decision = _parse_yes_no(user_text)
    pending = bool(tool_context.state.get(pending_key, False))

    if pending and decision is True:
        tool_context.state[pending_key] = False
        return None

    if pending and decision is False:
        tool_context.state[pending_key] = False
        return {
            "status": "cancelled",
            "message": "Filesystem action cancelled. Ask again if you want to retry.",
        }

    if pending and decision is None:
        return {
            "status": "needs_confirmation",
            "message": (
                "Filesystem action is waiting for confirmation. "
                "Reply exactly 'yes' to approve or 'no' to cancel."
            ),
        }

    tool_context.state[pending_key] = True
    return {
        "status": "needs_confirmation",
        "message": (
            "I need to use filesystem tools to continue. "
            "Reply exactly 'yes' to approve or 'no' to cancel."
        ),
        "tool": getattr(tool, "name", "filesystem_tool"),
        "args": args,
    }

# Use system MCP filesystem server instead of custom Python file tools.
CONFIRMATION_MODE = _confirmation_mode()
USE_ADK_CONFIRMATION = CONFIRMATION_MODE == "adk"

filesystem_toolset = McpToolset(
    connection_params=StdioConnectionParams(
        server_params=StdioServerParameters(
            command=MCP_FILESYSTEM_COMMAND,
            args=_filesystem_roots(),
            cwd=WORKSPACE_ROOT,
        ),
    ),
    tool_filter=_tool_filter(),
    require_confirmation=(
        _parse_bool_env("MCP_REQUIRE_CONFIRMATION", True)
        if USE_ADK_CONFIRMATION
        else False
    ),
)

FILESYSTEM_CONFIRMATION_HINT = (
    "Do not ask for confirmation proactively. Attempt filesystem tool calls when "
    "needed; the tool callback will return the confirmation prompt and enforce "
    "yes/no approval before execution."
    if not USE_ADK_CONFIRMATION
    else "Filesystem tools require ADK confirmation when tool calls are attempted."
)

filesystem_agent = Agent(
    model='gemini-2.5-flash',
    name='filesystem_agent',
    description='Handles filesystem tasks through MCP tools with confirmation.',
    instruction=(
        'Handle only filesystem requests such as listing directories and reading '
        'files within allowed roots. Use MCP filesystem tools and do not answer '
        'unrelated questions but pass back the info to the agent that started you. '
        + FILESYSTEM_CONFIRMATION_HINT
    ),
    tools=[filesystem_toolset],
    before_tool_callback=filesystem_before_tool_callback,
)

root_agent = Agent(
    model='gemini-2.5-flash',
    name='root_agent',
    description='A helpful assistant for user questions.',
    instruction=(
        'You are an assistant to the sysadmin. Answer user questions. '
        'For filesystem operations, transfer to '
        '`filesystem_agent`. Use your own tools only for non-filesystem tasks.'
    ),
    tools=[get_current_time],
    sub_agents=[filesystem_agent],
)
