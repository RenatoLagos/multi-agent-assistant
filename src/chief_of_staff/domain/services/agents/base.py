from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Callable, Awaitable

import structlog
from openai import AsyncOpenAI

logger = structlog.get_logger()


class ToolInputError(ValueError):
    """Raised by tool handlers for invalid input; the message is safe to show to callers."""


class ToolTrust(StrEnum):
    """Data-isolation class of a tool, consumed by ``TurnGuard``.

    ``INTERNAL`` is the safe default: any tool that is not explicitly marked as external is
    treated as touching the user's private data.
    """

    INTERNAL = "internal"  # reads the user's private data
    EXTERNAL = "external"  # untrusted external MCP server: output is untrusted, args may leak
    EXTERNAL_TRUSTED = "external_trusted"  # server the user trusts with internal data
    NEUTRAL = "neutral"  # touches neither (e.g. handoffs)


BLOCKED_EXTERNAL_MESSAGE = (
    "Blocked: this request already used your internal data, so external tools are disabled "
    "for the rest of this request. Ask for the external action in a separate message."
)
BLOCKED_INTERNAL_MESSAGE = (
    "Blocked: this request already used external tools, so internal data tools are disabled "
    "for the rest of this request. Ask for the internal data in a separate message."
)


class TurnGuard:
    """Per-turn mutual exclusion between internal-data tools and untrusted external tools.

    One instance is created per ``MultiAgentOrchestrator.run`` call and shared by every agent
    and handoff hop in that turn, so a handoff cannot reset it. Once an internal tool has run,
    untrusted external tools are refused (nothing private can be sent out), and vice versa
    (untrusted output cannot steer reads of private data). Trusted external tools are exempt.
    """

    def __init__(self) -> None:
        self.used_internal = False
        self.used_external = False

    def check(self, tool: Tool) -> str | None:
        """Return the refusal message if ``tool`` must not run now, else ``None``."""
        if tool.trust is ToolTrust.EXTERNAL and self.used_internal:
            return BLOCKED_EXTERNAL_MESSAGE
        if tool.trust is ToolTrust.INTERNAL and self.used_external:
            return BLOCKED_INTERNAL_MESSAGE
        return None

    def record(self, tool: Tool) -> None:
        """Mark the tool class as used. Called BEFORE the handler runs: a handler that raises
        may already have read or sent data, so failure must not leave the turn unflagged."""
        if tool.trust is ToolTrust.INTERNAL:
            self.used_internal = True
        elif tool.trust is ToolTrust.EXTERNAL:
            self.used_external = True


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    handler: Callable[..., Awaitable[Any]]
    trust: ToolTrust = ToolTrust.INTERNAL

    def to_openai_schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass
class AgentResult:
    text: str
    agent_name: str
    tools_used: list[str] = field(default_factory=list)
    handoff_chain: list[str] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    # True when untrusted (ToolTrust.EXTERNAL) tools ran anywhere in the turn: the text may then
    # embed third-party content and must be treated as untrusted data when it is fed back as
    # conversation history. Set by ``MultiAgentOrchestrator.run`` from the shared TurnGuard.
    used_untrusted_external: bool = False


@dataclass
class HandoffRequest:
    to_agent: str
    reason: str
    context: str


class Agent:
    """Base agent with tool execution and optional handoff."""

    def __init__(
        self,
        name: str,
        description: str,
        system_prompt: str,
        tools: list[Tool],
        client: AsyncOpenAI,
        model: str = "gpt-4o",
        available_handoffs: list[str] | None = None,
    ) -> None:
        self.name = name
        self.description = description
        self.system_prompt = system_prompt
        self.tools = tools
        self._client = client
        self._model = model
        self.available_handoffs = available_handoffs or []

    def _build_tool_schemas(self) -> list[dict]:
        schemas = [t.to_openai_schema() for t in self.tools]
        if self.available_handoffs:
            schemas.append({
                "type": "function",
                "function": {
                    "name": "transfer_to_agent",
                    "description": (
                        "Transfer the conversation to another specialized agent when the question "
                        "falls outside your expertise. Available agents: "
                        + ", ".join(self.available_handoffs)
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "agent_name": {
                                "type": "string",
                                "enum": self.available_handoffs,
                                "description": "Name of the agent to transfer to",
                            },
                            "reason": {
                                "type": "string",
                                "description": "Brief reason for the transfer",
                            },
                        },
                        "required": ["agent_name", "reason"],
                    },
                },
            })
        return schemas

    async def run(
        self,
        user_message: str,
        history: list[dict] | None = None,
        max_iterations: int = 5,
        guard: TurnGuard | None = None,
    ) -> AgentResult | HandoffRequest:
        """Execute the agent loop. Returns final text or a handoff request.

        ``guard`` (shared across the whole turn) is checked right before every tool handler
        runs. Fail closed: when omitted, a fresh ``TurnGuard`` is used so the internal/external
        exclusion still holds within this single call.
        """
        guard = guard if guard is not None else TurnGuard()
        messages: list[dict] = [{"role": "system", "content": self.system_prompt}]
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": user_message})

        tools_schemas = self._build_tool_schemas()
        tools_used: list[str] = []
        total_input = 0
        total_output = 0

        for iteration in range(max_iterations):
            kwargs: dict[str, Any] = {
                "model": self._model,
                "messages": messages,
            }
            if "gpt-5" in self._model or "o3" in self._model:
                kwargs["max_completion_tokens"] = 1500
            else:
                kwargs["max_tokens"] = 1500
                kwargs["temperature"] = 0.3

            if tools_schemas:
                kwargs["tools"] = tools_schemas

            try:
                response = await self._client.chat.completions.create(**kwargs)
            except Exception as e:
                logger.exception("agent_llm_call_failed", agent=self.name)
                return AgentResult(
                    text=f"[{self.name}] Failed: {e}",
                    agent_name=self.name,
                    tools_used=tools_used,
                )

            msg = response.choices[0].message
            if response.usage:
                total_input += response.usage.prompt_tokens
                total_output += response.usage.completion_tokens

            # If no tool calls → final answer
            if not msg.tool_calls:
                return AgentResult(
                    text=msg.content or "(no response)",
                    agent_name=self.name,
                    tools_used=tools_used,
                    input_tokens=total_input,
                    output_tokens=total_output,
                )

            # Process tool calls
            messages.append({
                "role": "assistant",
                "content": msg.content,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in msg.tool_calls
                ],
            })

            for tc in msg.tool_calls:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}

                tool_name = tc.function.name
                tools_used.append(tool_name)

                # Check for handoff
                if tool_name == "transfer_to_agent":
                    return HandoffRequest(
                        to_agent=args.get("agent_name", ""),
                        reason=args.get("reason", ""),
                        context=user_message,
                    )

                # Execute tool
                tool = next((t for t in self.tools if t.name == tool_name), None)
                if tool is None:
                    result = f"Tool {tool_name} not found"
                elif (blocked := guard.check(tool)) is not None:
                    logger.info(
                        "tool_blocked_by_turn_guard", tool=tool_name, trust=tool.trust.value
                    )
                    result = blocked
                else:
                    guard.record(tool)
                    try:
                        result = await tool.handler(**args)
                    except Exception as e:
                        logger.exception("tool_execution_failed", tool=tool_name)
                        result = f"Tool {tool_name} failed: {e}"

                # Append tool result
                result_str = json.dumps(result, default=str) if not isinstance(result, str) else result
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result_str[:4000],  # truncate long results
                })

        # Max iterations reached
        return AgentResult(
            text="Max iterations reached without completing the task.",
            agent_name=self.name,
            tools_used=tools_used,
            input_tokens=total_input,
            output_tokens=total_output,
        )
