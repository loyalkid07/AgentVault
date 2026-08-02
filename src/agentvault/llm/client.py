"""LLM client wrapping LiteLLM for unified provider access.

Handles retry logic, structured logging, and response normalization.
"""

from __future__ import annotations

import json
from typing import Any, AsyncGenerator

import litellm

from agentvault._types import LLMResponse, LLMStreamEvent, ToolCall, Usage
from agentvault.errors import (
    LLMConnectionError,
    LLMContextLengthError,
    LLMError,
    LLMRateLimitError,
)
from agentvault.logging import SpanContext, get_logger, log_event

logger = get_logger(__name__)

# Suppress LiteLLM's verbose internal logging
litellm.suppress_debug_info = True


def _value(obj: Any, name: str, default: Any = None) -> Any:
    """Read a field from either a LiteLLM object or a plain dictionary."""
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _parse_arguments(raw: Any, tool_name: str) -> dict[str, Any]:
    """Parse tool arguments without discarding malformed provider output."""
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw or "{}")
    except (TypeError, json.JSONDecodeError) as exc:
        raise LLMError(f"Invalid JSON arguments for tool '{tool_name}': {raw!r}") from exc
    if not isinstance(parsed, dict):
        raise LLMError(f"Arguments for tool '{tool_name}' must be a JSON object")
    return parsed


def _parse_tool_calls(raw_calls: list[Any]) -> list[ToolCall]:
    """Parse LiteLLM tool call objects into our normalized ToolCall type."""
    parsed: list[ToolCall] = []
    for tc in raw_calls:
        fn = _value(tc, "function")
        name = _value(fn, "name", "")
        call_id = _value(tc, "id", "")
        if not call_id or not name:
            raise LLMError("Provider returned an incomplete tool call")
        parsed.append(
            ToolCall(
                id=call_id,
                name=name,
                arguments=_parse_arguments(_value(fn, "arguments", "{}"), name),
            )
        )
    return parsed


class LLMClient:
    """Async LLM client backed by LiteLLM.

    Parameters
    ----------
    model : str
        LiteLLM model identifier (e.g., ``"gpt-4o"``, ``"claude-sonnet-4-20250514"``).
    temperature : float
        Sampling temperature.
    max_tokens : int | None
        Maximum tokens to generate.
    max_retries : int
        Number of retries on transient failures (429, 500, 502, 503, timeout).
    timeout : float
        Per-call timeout in seconds.
    """

    def __init__(
        self,
        model: str,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        max_retries: int = 3,
        timeout: float = 120.0,
    ) -> None:
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._max_retries = max_retries
        self._timeout = timeout

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        """Send a chat completion request.

        Parameters
        ----------
        messages : list[dict]
            OpenAI-format message list.
        tools : list[dict] | None
            OpenAI-format tool schemas. If None, no tools are available.
        temperature : float | None
            Override the default temperature for this call.

        Returns
        -------
        LLMResponse
            Normalized response with content, tool calls, and usage.

        Raises
        ------
        LLMConnectionError
            On network/timeout failures after all retries.
        LLMRateLimitError
            On 429 after all retries.
        LLMContextLengthError
            When input exceeds the model's context window.
        """
        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": temperature if temperature is not None else self._temperature,
            "num_retries": self._max_retries,
            "timeout": self._timeout,
        }

        if self._max_tokens is not None:
            kwargs["max_tokens"] = self._max_tokens

        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        with SpanContext("llm.chat") as span:
            log_event(
                logger,
                "llm.call.start",
                model=self._model,
                message_count=len(messages),
                tool_count=len(tools) if tools else 0,
            )

            try:
                response = await litellm.acompletion(**kwargs)
            except litellm.ContextWindowExceededError as e:
                raise LLMContextLengthError(str(e)) from e
            except litellm.RateLimitError as e:
                raise LLMRateLimitError(str(e)) from e
            except (
                litellm.Timeout,
                litellm.APIConnectionError,
                litellm.ServiceUnavailableError,
            ) as e:
                raise LLMConnectionError(str(e)) from e

            choice = response.choices[0]
            message = choice.message

            # Parse tool calls if present
            tool_calls: list[ToolCall] | None = None
            if message.tool_calls:
                tool_calls = _parse_tool_calls(message.tool_calls)

            # Build usage stats
            usage = Usage(
                prompt_tokens=getattr(response.usage, "prompt_tokens", 0),
                completion_tokens=getattr(response.usage, "completion_tokens", 0),
                total_tokens=getattr(response.usage, "total_tokens", 0),
            )

            llm_response = LLMResponse(
                content=message.content,
                tool_calls=tool_calls,
                usage=usage,
                model=response.model or self._model,
                latency_ms=round(span.elapsed_ms, 2),
            )

            log_event(
                logger,
                "llm.call.end",
                model=llm_response.model,
                latency_ms=llm_response.latency_ms,
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                has_tool_calls=tool_calls is not None,
            )

            return llm_response

    async def stream_events(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncGenerator[LLMStreamEvent, None]:
        """Yield text and complete tool-call events from one streaming request."""
        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": self._temperature,
            "timeout": self._timeout,
            "stream": True,
        }

        if self._max_tokens is not None:
            kwargs["max_tokens"] = self._max_tokens

        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        log_event(
            logger,
            "llm.stream.start",
            model=self._model,
            message_count=len(messages),
            tool_count=len(tools) if tools else 0,
        )

        try:
            stream = await litellm.acompletion(**kwargs)
        except litellm.ContextWindowExceededError as e:
            raise LLMContextLengthError(str(e)) from e
        except litellm.RateLimitError as e:
            raise LLMRateLimitError(str(e)) from e
        except (litellm.Timeout, litellm.APIConnectionError, litellm.ServiceUnavailableError) as e:
            raise LLMConnectionError(str(e)) from e

        token_count = 0
        tool_fragments: dict[int, dict[str, str]] = {}
        tool_calls_emitted = False

        async for chunk in stream:
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            delta = choice.delta

            content = _value(delta, "content")
            if content:
                token_count += 1
                yield LLMStreamEvent(kind="token", delta=content)

            for raw_tool_call in (_value(delta, "tool_calls", None) or []):
                index = int(_value(raw_tool_call, "index", 0) or 0)
                fragment = tool_fragments.setdefault(
                    index,
                    {"id": "", "name": "", "arguments": ""},
                )
                call_id = _value(raw_tool_call, "id", "") or ""
                if call_id:
                    fragment["id"] = call_id

                function = _value(raw_tool_call, "function") or {}
                fragment["name"] += _value(function, "name", "") or ""
                fragment["arguments"] += _value(function, "arguments", "") or ""

            if _value(choice, "finish_reason") == "tool_calls":
                tool_calls = self._finish_streamed_tool_calls(tool_fragments)
                yield LLMStreamEvent(kind="tool_calls", tool_calls=tool_calls)
                tool_calls_emitted = True

        if tool_fragments and not tool_calls_emitted:
            tool_calls = self._finish_streamed_tool_calls(tool_fragments)
            yield LLMStreamEvent(kind="tool_calls", tool_calls=tool_calls)

        log_event(logger, "llm.stream.end", model=self._model, tokens_streamed=token_count)

    @staticmethod
    def _finish_streamed_tool_calls(
        fragments: dict[int, dict[str, str]],
    ) -> list[ToolCall]:
        if not fragments:
            raise LLMError("Stream ended without tool call data")
        tool_calls: list[ToolCall] = []
        for index in sorted(fragments):
            fragment = fragments[index]
            name = fragment["name"]
            if not fragment["id"] or not name:
                raise LLMError("Stream ended with an incomplete tool call")
            tool_calls.append(
                ToolCall(
                    id=fragment["id"],
                    name=name,
                    arguments=_parse_arguments(fragment["arguments"], name),
                )
            )
        return tool_calls

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncGenerator[str, None]:
        """Backward-compatible raw token stream.

        New integrations should use ``stream_events()`` so tool calls are
        obtained from the original stream without a second LLM request.
        """
        async for event in self.stream_events(messages, tools):
            if event.kind == "token" and event.delta:
                yield event.delta
            elif event.kind == "tool_calls":
                yield "__TOOL_CALLS__"
