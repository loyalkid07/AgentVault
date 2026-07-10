"""Shared type definitions for AgentVault.

All internal modules import types from here. This module has zero
external dependencies to avoid circular imports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Awaitable, Callable


class Role(str, Enum):
    """Message roles in the OpenAI chat format."""
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


@dataclass
class ToolCall:
    """A parsed tool call from an LLM response."""
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class Usage:
    """Token usage from an LLM call."""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


@dataclass
class LLMResponse:
    """Normalized response from any LLM provider."""
    content: str | None
    tool_calls: list[ToolCall] | None
    usage: Usage
    model: str
    latency_ms: float


@dataclass
class ToolResult:
    """Result of executing a single tool call."""
    call_id: str
    name: str
    result: str
    success: bool


@dataclass
class ToolDefinition:
    """A registered tool with its OpenAI-compatible schema."""
    name: str
    description: str
    schema: dict[str, Any]
    fn: Callable
    is_async: bool


@dataclass
class VerifierResult:
    """Outcome of a verification check on an agent response."""
    passed: bool
    feedback: str | None = None


@dataclass
class Session:
    """Conversation session with message history."""
    session_id: str
    messages: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def add_message(self, role: str, content: str, **kwargs: Any) -> None:
        """Append a message to the session history."""
        message: dict[str, Any] = {"role": role, "content": content}
        message.update(kwargs)
        self.messages.append(message)
        self.updated_at = datetime.now(timezone.utc)

    def add_user_message(self, content: str) -> None:
        """Convenience wrapper — append a user message."""
        self.add_message("user", content)

    def add_assistant_message(self, content: str) -> None:
        """Convenience wrapper — append an assistant message."""
        self.add_message("assistant", content)

    def to_llm_messages(self, system_prompt: str) -> list[dict[str, Any]]:
        """Return the message list ready for LLM consumption.

        If the session was just created (no messages yet) or the first message
        is not a system message, prepends the system prompt automatically.
        This mirrors the behaviour of ``run_agent_loop``, which adds the system
        message when a new session is first created.
        """
        if not self.messages or self.messages[0].get("role") != "system":
            return [{"role": "system", "content": system_prompt}] + list(self.messages)
        return list(self.messages)


# -- Type aliases for user-supplied callbacks --
VerifierFn = Callable[[str], Awaitable[VerifierResult]]
