"""Tool registry and execution engine.

Maps tool names to callables, provides schemas to the LLM client,
and executes tools by name with argument validation.
"""

from __future__ import annotations

import asyncio
import json
from abc import ABC, abstractmethod
from typing import Any, Callable

from agentvault._types import ToolDefinition, ToolResult
from agentvault.logging import get_logger, log_event, SpanContext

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
    ) -> None:
        self._tools: dict[str, ToolDefinition] = {}
        # Maps tool name -> the ToolProvider responsible for executing it.
        # Local @tool functions have no entry here (they live in self._tools).
        self._provider_map: dict[str, ToolProvider] = {}
        for fn in (tools or []):
            self.register(fn)
        # tool_providers are resolved synchronously at construction time so that
        # __init__ can be a plain (non-async) method. Two paths:
        #
        # 1. No running event loop (e.g. local dev, script startup): use asyncio.run().
        # 2. Running event loop (e.g. Ray Actor __init__): asyncio.run() raises
        #    RuntimeError. Instead call list_tools_sync() which uses httpx.Client
        #    (blocking) for this one startup call only.
        import asyncio
        try:
            asyncio.get_running_loop()
            _in_async_context = True
        except RuntimeError:
            _in_async_context = False

        for provider in (tool_providers or []):
            if _in_async_context:
                if not hasattr(provider, "list_tools_sync"):
                    raise RuntimeError(
                        f"ToolProvider {provider!r} does not implement list_tools_sync(). "
                        "When initializing inside a running event loop (e.g. a Ray Actor), "
                        "providers must implement list_tools_sync() using a synchronous HTTP "
                        "client. See MCPToolProvider.list_tools_sync() for the pattern."
                    )
                definitions = provider.list_tools_sync()  # type: ignore[attr-defined]
            else:
                definitions = asyncio.run(provider.list_tools())

            for defn in definitions:
                if defn.name in self._tools or defn.name in self._provider_map:
                    from agentvault.errors import ToolDefinitionError
                    raise ToolDefinitionError(
                        f"Duplicate tool '{defn.name}' from provider {provider!r}"
                    )
                if len(self._tools) + len(self._provider_map) >= _MAX_TOOLS:
                    raise ValueError(f"Maximum of {_MAX_TOOLS} tools allowed per agent")
                self._tools[defn.name] = defn
                self._provider_map[defn.name] = provider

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
        defn = self._tools.get(name)
        if defn is None:
            error_msg = f"Tool '{name}' not found. Available: {list(self._tools.keys())}"
            logger.error(error_msg)
            return error_msg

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
                    return str(result)
                except Exception as e:
                    log_event(
                        logger, "tool.execute.end",
                        tool_name=name, latency_ms=round(span.elapsed_ms, 2),
                        success=False, error=str(e),
                    )
                    return f"Error executing tool '{name}': {e}"

        with SpanContext(f"tool.{name}") as span:
            log_event(logger, "tool.execute.start", tool_name=name, args=str(arguments)[:200])
            try:
                if defn.is_async:
                    result = await defn.fn(**arguments)
                else:
                    # Run sync tools in a thread to avoid blocking the event loop
                    result = await asyncio.to_thread(defn.fn, **arguments)

                log_event(
                    logger,
                    "tool.execute.end",
                    tool_name=name,
                    latency_ms=round(span.elapsed_ms, 2),
                    success=True,
                )
                return str(result)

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
                return f"Error executing tool '{name}': {e}"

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
        result_str = await self.execute(name, arguments)
        success = not result_str.startswith("Error executing tool")
        return ToolResult(
            call_id=call_id,
            name=name,
            result=result_str,
            success=success,
        )
