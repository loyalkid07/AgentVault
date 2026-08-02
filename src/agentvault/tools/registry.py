"""Tool registry and execution engine.

Maps tool names to callables, provides schemas to the LLM client,
and executes tools by name with argument validation.
"""

from __future__ import annotations

import asyncio
import collections
import inspect
import random
from abc import ABC, abstractmethod
from typing import Any, Awaitable, Callable

from agentvault._types import ToolDefinition, ToolResult
from agentvault.logging import SpanContext, get_logger, log_event
from agentvault.tools.filler_bank import FillerBankGenerator

logger = get_logger(__name__)

_MAX_TOOLS = 128


class ToolProvider(ABC):
    """Interface for providing tools to agents.

    The default implementation wraps ``@tool``-decorated functions.
    Future implementations (e.g., ``MCPToolProvider``) can connect
    to external tool servers via this same interface.
    """

    @abstractmethod
    async def list_tools(self) -> list[ToolDefinition]:
        """Return all available tool definitions."""
        ...

    @abstractmethod
    async def execute(self, name: str, arguments: dict[str, Any]) -> str:
        """Execute a tool by name with the given arguments."""
        ...


class ToolRegistry(ToolProvider):
    """Registry of ``@tool``-decorated functions and external ``ToolProvider`` instances.

    Parameters
    ----------
    tools : list[Callable]
        Functions decorated with ``@tool``.
    tool_providers : list[ToolProvider] | None
        External tool providers (e.g. ``MCPToolProvider``). Their tool
        definitions are fetched at initialization time and merged with
        local tools. Execution is dispatched to the provider that owns
        the named tool.
    """

    def __init__(
        self,
        tools: list[Callable] | None = None,
        tool_providers: list[ToolProvider] | None = None,
        filler_llm: Callable[[str], Awaitable[str]] | None = None,
        telemetry_pipe_factory: Callable[[], Any] | None = None,
    ) -> None:
        self._tools: dict[str, ToolDefinition] = {}
        # Maps tool name -> the ToolProvider responsible for executing it.
        # Local @tool functions have no entry here (they live in self._tools).
        self._provider_map: dict[str, ToolProvider] = {}
        self._providers = list(tool_providers or [])
        self._providers_initialized = not self._providers
        self._provider_init_lock = asyncio.Lock()
        self._filler_llm = filler_llm
        self.filler_bank: dict[str, list[str]] = {}
        self._filler_recency: dict[str, list[int]] = {}
        # Telemetry pipe factory: called once per execute() invocation when the
        # tool function declares a ``ctx_pipe`` parameter. The pipe is idle in v1;
        # Neural-Padding will consume it in v2 (spec §4.2).
        self._telemetry_pipe_factory: Callable[[], Any] | None = telemetry_pipe_factory
        for fn in (tools or []):
            self.register(fn)

    async def initialize(self) -> None:
        """Discover external provider tools once without blocking the event loop."""
        if self._providers_initialized:
            return
        async with self._provider_init_lock:
            if self._providers_initialized:
                return
            from agentvault.errors import ToolDefinitionError

            for provider in self._providers:
                definitions = await provider.list_tools()
                for defn in definitions:
                    if defn.name in self._tools:
                        raise ToolDefinitionError(
                            f"Duplicate tool '{defn.name}' from provider {provider!r}"
                        )
                    if len(self._tools) >= _MAX_TOOLS:
                        raise ValueError(f"Maximum of {_MAX_TOOLS} tools allowed per agent")
                    self._tools[defn.name] = defn
                    self._provider_map[defn.name] = provider
            self._providers_initialized = True

    def register(self, fn: Callable) -> None:
        """Register a ``@tool``-decorated function."""
        defn: ToolDefinition | None = getattr(fn, "__tool_definition__", None)
        if defn is None:
            raise ValueError(
                f"Function '{getattr(fn, '__name__', fn)}' is not decorated with @tool"
            )
        if defn.name in self._tools:
            from agentvault.errors import ToolDefinitionError
            raise ToolDefinitionError(f"Duplicate tool '{defn.name}' already registered")
        if len(self._tools) >= _MAX_TOOLS:
            raise ValueError(f"Maximum of {_MAX_TOOLS} tools allowed per agent")
        self._tools[defn.name] = defn

    async def list_tools(self) -> list[ToolDefinition]:
        """Return all registered tool definitions (local and from providers)."""
        await self.initialize()
        return list(self._tools.values())

    @property
    def tool_names(self) -> list[str]:
        """Names of all registered tools, for logging."""
        return list(self._tools.keys())

    @property
    def schemas(self) -> list[dict[str, Any]]:
        """OpenAI-compatible tool schemas for all registered tools."""
        return [defn.schema for defn in self._tools.values()]

    @property
    def has_tools(self) -> bool:
        """True if any tools are registered (local or from providers)."""
        return len(self._tools) > 0

    async def execute(self, name: str, arguments: dict[str, Any]) -> str:
        """Execute a registered tool and return its text result."""
        result, _success = await self._execute_with_status(name, arguments)
        return result

    async def _execute_with_status(
        self,
        name: str,
        arguments: dict[str, Any],
    ) -> tuple[str, bool]:
        """Execute a registered tool by name.

        Parameters
        ----------
        name : str
            The tool name (must match a registered tool).
        arguments : dict[str, Any]
            Arguments to pass to the tool function.

        Returns
        -------
        str
            String representation of the tool's return value,
            or an error message if execution fails.
        """
        await self.initialize()
        defn = self._tools.get(name)
        if defn is None:
            error_msg = f"Tool '{name}' not found. Available: {list(self._tools.keys())}"
            logger.error(error_msg)
            return error_msg, False

        # If this tool is owned by an external ToolProvider (e.g. MCPToolProvider),
        # delegate execution to that provider. Otherwise execute the local callable.
        provider = self._provider_map.get(name)
        if provider is not None:
            with SpanContext(f"tool.{name}") as span:
                log_event(logger, "tool.execute.start", tool_name=name, args=str(arguments)[:200])
                try:
                    result = await provider.execute(name, arguments)
                    log_event(
                        logger, "tool.execute.end",
                        tool_name=name, latency_ms=round(span.elapsed_ms, 2), success=True,
                    )
                    return result, True
                except Exception as e:
                    log_event(
                        logger, "tool.execute.end",
                        tool_name=name, latency_ms=round(span.elapsed_ms, 2),
                        success=False, error=str(e),
                    )
                    return f"Error executing tool '{name}': {e}", False

        with SpanContext(f"tool.{name}") as span:
            log_event(logger, "tool.execute.start", tool_name=name, args=str(arguments)[:200])
            try:
                # Spec §4.4: inject ctx_pipe if the tool declares it and a factory exists.
                # inspect.signature() is cached by CPython 3.10+ — negligible per-call cost.
                call_args = dict(arguments)
                if self._telemetry_pipe_factory is not None:
                    try:
                        sig = inspect.signature(defn.fn)
                        if "ctx_pipe" in sig.parameters:
                            call_args["ctx_pipe"] = self._telemetry_pipe_factory()
                            log_event(logger, "tool.telemetry_pipe.injected", tool_name=name)
                    except (ValueError, TypeError) as pipe_err:
                        # Pathological callable — skip injection, tool still runs.
                        logger.warning(
                            "ctx_pipe injection skipped for '%s': %s", name, pipe_err
                        )

                if defn.is_async:
                    result = await defn.fn(**call_args)
                else:
                    # Run sync tools in a thread to avoid blocking the event loop.
                    result = await asyncio.to_thread(defn.fn, **call_args)

                log_event(
                    logger,
                    "tool.execute.end",
                    tool_name=name,
                    latency_ms=round(span.elapsed_ms, 2),
                    success=True,
                )
                return str(result), True

            except Exception as e:
                log_event(
                    logger,
                    "tool.execute.end",
                    tool_name=name,
                    latency_ms=round(span.elapsed_ms, 2),
                    success=False,
                    error=str(e),
                )
                # Tool errors are non-fatal: return error text so the LLM can
                # decide how to handle it (retry, inform user, etc.)
                return f"Error executing tool '{name}': {e}", False

    async def execute_tool_call(
        self, call_id: str, name: str, arguments: dict[str, Any]
    ) -> ToolResult:
        """Execute a tool call and return a structured result.

        Parameters
        ----------
        call_id : str
            The tool call ID from the LLM response.
        name : str
            Tool name.
        arguments : dict[str, Any]
            Tool arguments.
        """
        result_str, success = await self._execute_with_status(name, arguments)
        return ToolResult(
            call_id=call_id,
            name=name,
            result=result_str,
            success=success,
        )

    async def aclose(self) -> None:
        """Close each external provider owned by this registry once."""
        seen: set[int] = set()
        first_error: Exception | None = None
        for provider in self._providers:
            provider_id = id(provider)
            if provider_id in seen:
                continue
            seen.add(provider_id)

            close = getattr(provider, "aclose", None)
            if close is None:
                continue
            try:
                result = close()
                if inspect.isawaitable(result):
                    await result
            except Exception as e:
                logger.exception("tool_provider_close_failed")
                if first_error is None:
                    first_error = e
        if first_error is not None:
            raise first_error

    async def build_filler_bank(self) -> None:
        """Dynamically generate conversational filler phrases for all local tools.

        Skips tools provided by external providers (like MCP) as they typically
        lack meaningful docstrings.
        """
        if self._filler_llm is None:
            return

        generator = FillerBankGenerator(self._filler_llm)
        for name, tool_def in self._tools.items():
            if name in self._provider_map:
                # MCP tools have sentinel docstrings — skip (spec §3.5).
                continue
            phrases = await generator.generate(tool_def)
            self.filler_bank[name] = phrases
            self._filler_recency[name] = []
            # Per-tool log per spec §3.5 so individual generation failures are traceable.
            log_event(
                logger,
                "tool.filler_bank.built",
                tool_name=name,
                phrase_count=len(phrases),
            )

    def render_filler(self, tool_name: str, tool_args: dict[str, Any]) -> str:
        """Select and format a filler phrase for the given tool call."""
        fallback = "Let me work on that, one moment."
        phrases = self.filler_bank.get(tool_name)
        if not phrases:
            return fallback

        # Recency exclusion
        recent = self._filler_recency.get(tool_name, [])
        available_indices = [i for i in range(len(phrases)) if i not in recent]
        if not available_indices:
            # Buffer full (or only had 1-2 phrases), reset
            recent.clear()
            available_indices = list(range(len(phrases)))

        idx = random.choice(available_indices)

        # Update recency (keep last 2)
        recent.append(idx)
        if len(recent) > 2:
            recent.pop(0)

        template = phrases[idx]

        # Flattener logic
        flattened_args = {}
        for k, v in tool_args.items():
            if isinstance(v, str):
                flattened_args[k] = v
            elif isinstance(v, bool):
                flattened_args[k] = "yes" if v else "no"
            elif isinstance(v, (int, float)):
                flattened_args[k] = str(v)
            elif isinstance(v, dict):
                flattened_args[k] = ", ".join(str(val) for val in v.values())
            elif isinstance(v, list):
                if len(v) == 0:
                    flattened_args[k] = "none"
                elif len(v) == 1:
                    flattened_args[k] = str(v[0])
                elif len(v) <= 3:
                    leading = ", ".join(str(x) for x in v[:-1])
                    flattened_args[k] = " and ".join([leading, str(v[-1])])
                else:
                    flattened_args[k] = ", ".join(str(x) for x in v[:3]) + f" and {len(v)-3} others"
            else:
                flattened_args[k] = k.replace("_", " ").title()

        return template.format_map(collections.defaultdict(str, flattened_args))
