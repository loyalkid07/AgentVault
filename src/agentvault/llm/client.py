"""LLM client wrapping LiteLLM for unified provider access.

Handles retry logic, structured logging, and response normalization.
"""

from __future__ import annotations

import json
import time
from typing import Any, AsyncGenerator

import litellm

from agentvault._types import LLMResponse, ToolCall, Usage
from agentvault.logging import get_logger, log_event, SpanContext

logger = get_logger(__name__)

# Suppress LiteLLM's verbose internal logging
litellm.suppress_debug_info = True


from agentvault.errors import (
    LLMConnectionError,
    LLMRateLimitError,
    LLMContextLengthError,
)


def _parse_tool_calls(raw_calls: list[Any]) -> list[ToolCall]:
    """Parse LiteLLM tool call objects into our normalized ToolCall type."""
    parsed: list[ToolCall] = []
    for tc in raw_calls:
        fn = tc.function
        try:
            args = json.loads(fn.arguments) if isinstance(fn.arguments, str) else fn.arguments
        except json.JSONDecodeError:
            args = {}
        parsed.append(ToolCall(id=tc.id, name=fn.name, arguments=args))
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
            except (litellm.Timeout, litellm.APIConnectionError, litellm.ServiceUnavailableError) as e:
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

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncGenerator[str, None]:
        """Stream a chat completion, yielding raw text deltas as they arrive.

        This method is intentionally lower-level than ``chat()``. It yields
        each text delta string directly — no normalization, no ``LLMResponse``
        wrapper. The caller (e.g., ``AgentDeployment.stream``) is responsible
        for buffering tool call deltas and managing the pause/resume cycle when
        ``finish_reason == "tool_calls"`` is detected.

        Parameters
        ----------
        messages : list[dict]
            OpenAI-format message list.
        tools : list[dict] | None
            OpenAI-format tool schemas.

        Yields
        ------
        str
            Text delta strings as produced by the LLM. Empty deltas are skipped.

        Raises
        ------
        LLMConnectionError
            On network/timeout failures.
        LLMRateLimitError
            On 429 after all retries.
        LLMContextLengthError
            When input exceeds the model's context window.
        """
        from typing import AsyncGenerator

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
        async for chunk in stream:
            choice = chunk.choices[0]
            delta = choice.delta

            # Yield text content deltas
            if delta.content:
                token_count += 1
                yield delta.content

            # Signal tool call detection via a special sentinel value so the
            # caller (serve.py) knows to pause the stream and execute tools.
            # We do not buffer tool call arguments here — that is serve.py's job.
            if choice.finish_reason == "tool_calls":
                yield "__TOOL_CALLS__"

        log_event(logger, "llm.stream.end", model=self._model, tokens_streamed=token_count)
