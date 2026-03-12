from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys
import traceback
import uuid
from dataclasses import dataclass
from typing import Any

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from dotenv import load_dotenv

try:
    from google.adk.flows.llm_flows.functions import (
        REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
    )
except Exception:  # noqa: BLE001
    REQUEST_CONFIRMATION_FUNCTION_CALL_NAME = "adk_request_confirmation"

try:
    from .agent import root_agent
except ImportError:
    # Supports direct script execution: python3 /path/to/stdio_server.py
    from agent import root_agent

APP_NAME = os.getenv("ADK_APP_NAME", "my_agent_stdio")
DEFAULT_USER_ID = "frontend-user"


def _load_environment() -> None:
    """Load .env values commonly expected during local execution.

    ADK CLI loads project environment values, but direct stdio execution does not.
    """
    module_dir = Path(__file__).resolve().parent
    candidates = [
        module_dir / ".env",
        Path.cwd() / ".env",
    ]
    for env_path in candidates:
        if env_path.exists():
            load_dotenv(dotenv_path=env_path, override=False)


_load_environment()


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict[str, Any]


@dataclass
class ToolApprovalRequest:
    confirmation_call_id: str
    original_call_id: str
    name: str
    args: dict[str, Any]
    hint: str
    payload: Any


class StdioAgentServer:
    """Line-oriented JSON protocol for local process integration over stdio."""

    def __init__(self) -> None:
        self._session_service = InMemorySessionService()
        self._pending_confirmations: dict[str, list[ToolApprovalRequest]] = {}
        self._latest_pending_session_by_user: dict[str, str] = {}
        self._runner = Runner(
            agent=root_agent,
            app_name=APP_NAME,
            session_service=self._session_service,
            auto_create_session=True,
        )

    def run(self) -> int:
        self._emit({"type": "ready", "app_name": APP_NAME})

        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue

            try:
                request = json.loads(line)
            except json.JSONDecodeError as exc:
                self._emit(
                    {
                        "type": "error",
                        "code": "invalid_json",
                        "message": str(exc),
                    }
                )
                continue

            response = self._handle_request(request)
            if response is not None:
                self._emit(response)

            if request.get("type") == "shutdown":
                return 0

        return 0

    def _handle_request(self, request: dict[str, Any]) -> dict[str, Any] | None:
        msg_type = request.get("type")
        request_id = request.get("id")

        if msg_type == "ping":
            return {"id": request_id, "type": "pong"}

        if msg_type == "shutdown":
            return {"id": request_id, "type": "bye"}

        if msg_type == "chat":
            return self._handle_chat(request, request_id)

        if msg_type == "approval_decision":
            return self._handle_approval_decision(request, request_id)

        return {
            "id": request_id,
            "type": "error",
            "code": "unknown_type",
            "message": f"Unsupported message type: {msg_type!r}",
        }

    def _handle_chat(self, request: dict[str, Any], request_id: Any) -> dict[str, Any]:
        message = request.get("message")
        if not isinstance(message, str) or not message.strip():
            return {
                "id": request_id,
                "type": "error",
                "code": "invalid_request",
                "message": "chat.message must be a non-empty string",
            }

        if self._has_missing_credentials():
            return {
                "id": request_id,
                "type": "error",
                "code": "missing_credentials",
                "message": (
                    "Missing model credentials. Set GOOGLE_API_KEY for Gemini API "
                    "or configure Vertex AI environment variables."
                ),
            }

        user_id = str(request.get("user_id") or DEFAULT_USER_ID)
        requested_session_id = request.get("session_id")
        if isinstance(requested_session_id, str) and requested_session_id.strip():
            session_id = requested_session_id
        else:
            session_id = self._latest_pending_session_by_user.get(user_id, str(uuid.uuid4()))

        pending = self._pending_confirmations.get(session_id, [])
        if pending:
            decision = self._parse_yes_no(message)
            if decision is True:
                decisions = [
                    {
                        "confirmation_call_id": item.confirmation_call_id,
                        "approved": True,
                    }
                    for item in pending
                ]
                return self._resume_with_approval_decisions(
                    request_id=request_id,
                    user_id=user_id,
                    session_id=session_id,
                    decisions=decisions,
                )
            if decision is False:
                decisions = [
                    {
                        "confirmation_call_id": item.confirmation_call_id,
                        "approved": False,
                    }
                    for item in pending
                ]
                return self._resume_with_approval_decisions(
                    request_id=request_id,
                    user_id=user_id,
                    session_id=session_id,
                    decisions=decisions,
                )

        user_message = types.Content(
            role="user",
            parts=[types.Part(text=message)],
        )
        return self._run_and_format(
            request_id=request_id,
            user_id=user_id,
            session_id=session_id,
            new_message=user_message,
        )

    def _handle_approval_decision(
        self,
        request: dict[str, Any],
        request_id: Any,
    ) -> dict[str, Any]:
        if self._has_missing_credentials():
            return {
                "id": request_id,
                "type": "error",
                "code": "missing_credentials",
                "message": (
                    "Missing model credentials. Set GOOGLE_API_KEY for Gemini API "
                    "or configure Vertex AI environment variables."
                ),
            }

        session_id = request.get("session_id")
        user_id = str(request.get("user_id") or DEFAULT_USER_ID)
        if not isinstance(session_id, str) or not session_id.strip():
            session_id = self._latest_pending_session_by_user.get(user_id)
            if not session_id:
                return {
                    "id": request_id,
                    "type": "error",
                    "code": "invalid_request",
                    "message": (
                        "approval_decision.session_id is required when there is "
                        "no pending approval session for this user"
                    ),
                }

        decisions = request.get("decisions")
        if not isinstance(decisions, list) or not decisions:
            return {
                "id": request_id,
                "type": "error",
                "code": "invalid_request",
                "message": "approval_decision.decisions must be a non-empty list",
            }

        return self._resume_with_approval_decisions(
            request_id=request_id,
            user_id=user_id,
            session_id=session_id,
            decisions=decisions,
        )

    def _resume_with_approval_decisions(
        self,
        *,
        request_id: Any,
        user_id: str,
        session_id: str,
        decisions: list[dict[str, Any]],
    ) -> dict[str, Any]:
        pending = self._pending_confirmations.get(session_id, [])

        parts: list[types.Part] = []
        for decision in decisions:
            if not isinstance(decision, dict):
                continue

            call_id = decision.get("confirmation_call_id")
            if not isinstance(call_id, str) or not call_id.strip():
                original_call_id = decision.get("original_call_id")
                if isinstance(original_call_id, str) and original_call_id.strip():
                    mapped = next(
                        (
                            item.confirmation_call_id
                            for item in pending
                            if item.original_call_id == original_call_id
                        ),
                        None,
                    )
                    call_id = mapped

            if not isinstance(call_id, str) or not call_id.strip():
                continue

            confirmation_payload: dict[str, Any] = {
                "confirmed": bool(decision.get("approved", False)),
            }
            if "payload" in decision:
                confirmation_payload["payload"] = decision.get("payload")

            # Use ADK's canonical encapsulated response shape for confirmation.
            function_response = types.FunctionResponse(
                id=call_id,
                name=REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
                response={"response": json.dumps(confirmation_payload)},
            )
            parts.append(types.Part(function_response=function_response))

        if not parts:
            return {
                "id": request_id,
                "type": "error",
                "code": "invalid_request",
                "message": "No valid confirmation decisions were provided",
            }

        decision_message = types.Content(role="user", parts=parts)
        return self._run_and_format(
            request_id=request_id,
            user_id=user_id,
            session_id=session_id,
            new_message=decision_message,
        )

    def _run_and_format(
        self,
        *,
        request_id: Any,
        user_id: str,
        session_id: str,
        new_message: types.Content,
    ) -> dict[str, Any]:
        try:
            events = list(
                self._runner.run(
                    user_id=user_id,
                    session_id=session_id,
                    new_message=new_message,
                )
            )
        except Exception as exc:  # noqa: BLE001
            return {
                "id": request_id,
                "type": "error",
                "code": "runner_error",
                "message": str(exc),
            }

        if not events:
            return {
                "id": request_id,
                "type": "error",
                "code": "no_events",
                "message": (
                    "No response events from ADK runner. Verify model credentials "
                    "(for Gemini, set GOOGLE_API_KEY) and backend connectivity."
                ),
            }

        for event in events:
            if getattr(event, "error_code", None) or getattr(event, "error_message", None):
                return {
                    "id": request_id,
                    "type": "error",
                    "code": "model_error",
                    "message": getattr(event, "error_message", None) or "Model error",
                    "details": {
                        "error_code": getattr(event, "error_code", None),
                    },
                }

        confirmation_requests = self._collect_confirmation_requests(events)
        if confirmation_requests:
            self._pending_confirmations[session_id] = confirmation_requests
            self._latest_pending_session_by_user[user_id] = session_id
            return {
                "id": request_id,
                "type": "approval_request",
                "session_id": session_id,
                "needs_approval": True,
                "pending_tool_calls": [
                    self._approval_request_to_dict(req) for req in confirmation_requests
                ],
                "reply": "Tool use requires user approval.",
            }

        self._pending_confirmations.pop(session_id, None)
        if self._latest_pending_session_by_user.get(user_id) == session_id:
            self._latest_pending_session_by_user.pop(user_id, None)

        final_text = ""
        for event in events:
            if event.is_final_response():
                final_text = self._extract_text(event.content)

        return {
            "id": request_id,
            "type": "result",
            "session_id": session_id,
            "needs_approval": False,
            "pending_tool_calls": [],
            "reply": final_text,
        }

    @staticmethod
    def _extract_text(content: types.Content | None) -> str:
        if not content or not content.parts:
            return ""

        chunks: list[str] = []
        for part in content.parts:
            if getattr(part, "text", None):
                chunks.append(part.text)
        return "\n".join(chunks).strip()

    @staticmethod
    def _collect_tool_calls(events: list[Any]) -> list[ToolCall]:
        calls: list[ToolCall] = []
        for event in events:
            for call in event.get_function_calls():
                calls.append(
                    ToolCall(
                        id=call.id,
                        name=call.name,
                        args=dict(call.args or {}),
                    )
                )
        return calls

    @staticmethod
    def _collect_confirmation_requests(events: list[Any]) -> list[ToolApprovalRequest]:
        requests: list[ToolApprovalRequest] = []
        for event in events:
            for call in event.get_function_calls():
                if call.name != REQUEST_CONFIRMATION_FUNCTION_CALL_NAME:
                    continue

                args = dict(call.args or {})
                original = args.get("originalFunctionCall") or {}
                confirmation = args.get("toolConfirmation") or {}

                requests.append(
                    ToolApprovalRequest(
                        confirmation_call_id=call.id,
                        original_call_id=str(original.get("id", "")),
                        name=str(original.get("name", "")),
                        args=dict(original.get("args") or {}),
                        hint=str(confirmation.get("hint", "")),
                        payload=confirmation.get("payload"),
                    )
                )
        return requests

    @staticmethod
    def _tool_call_to_dict(call: ToolCall) -> dict[str, Any]:
        return {"id": call.id, "name": call.name, "args": call.args}

    @staticmethod
    def _approval_request_to_dict(request: ToolApprovalRequest) -> dict[str, Any]:
        return {
            "confirmation_call_id": request.confirmation_call_id,
            "original_call_id": request.original_call_id,
            "name": request.name,
            "args": request.args,
            "hint": request.hint,
            "payload": request.payload,
        }

    @staticmethod
    def _parse_yes_no(message: str) -> bool | None:
        normalized = re.sub(r"[^a-z]+", " ", message.strip().lower()).strip()
        if not normalized:
            return None
        tokens = normalized.split()
        first = tokens[0]

        yes_tokens = {"yes", "y", "yeah", "yep", "ok", "okay", "approve", "approved"}
        no_tokens = {"no", "n", "nope", "deny", "denied", "reject", "rejected"}

        if first in yes_tokens:
            return True
        if first in no_tokens:
            return False
        return None

    @staticmethod
    def _emit(payload: dict[str, Any]) -> None:
        sys.stdout.write(json.dumps(payload, separators=(",", ":")) + "\n")
        sys.stdout.flush()

    @staticmethod
    def _has_missing_credentials() -> bool:
        use_vertex = os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "").lower() in {
            "1",
            "true",
            "yes",
        }
        if use_vertex:
            return False
        return not bool(os.getenv("GOOGLE_API_KEY"))


def main() -> int:
    server = StdioAgentServer()
    try:
        return server.run()
    except KeyboardInterrupt:
        return 0
    except Exception:  # noqa: BLE001
        payload = {
            "type": "error",
            "code": "fatal",
            "message": "Unhandled fatal server error",
            "traceback": traceback.format_exc(limit=5),
        }
        sys.stdout.write(json.dumps(payload, separators=(",", ":")) + "\n")
        sys.stdout.flush()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
