"""MCP (Model Context Protocol) tool provider.

Implements the ``ToolProvider`` interface so that external MCP servers can
be connected to an agent as a drop-in tool source, with no changes to the
core agent loop or tool registry.

Usage::

    from agentvault.tools.mcp_client import MCPToolProvider

    # In AgentDeployment.bind(...)
    ResearcherAgent = AgentDeployment.options(...).bind(
        ...
        tool_providers=[
            MCPToolProvider("http://github-mcp-server:8080"),
            MCPToolProvider("http://filesystem-mcp-server:8081"),
        ]
    )

MCP servers are treated as external dependencies — they must already be running.
AgentVault never spawns or manages MCP server processes.

The provider establishes one persistent ``httpx.AsyncClient`` session per MCP
server when the ``AgentDeployment`` Actor boots, and reuses it for all tool
list and execution calls.

Protocol Reference
------------------
AgentVault uses the JSON-RPC-over-HTTP variant of the MCP specification.
- ``POST /`` with method ``tools/list``   → returns available tool definitions
- ``POST /`` with method ``tools/call``   → executes a named tool

See: https://modelcontextprotocol.io/docs/concepts/transports
"""

from __future__ import annotations

import json
from typing import Any

import httpx

from agentvault._types import ToolDefinition
from agentvault.logging import get_logger
from agentvault.tools.registry import ToolProvider

logger = get_logger(__name__)


class MCPToolProvider(ToolProvider):
    """Connects to a running MCP server and exposes its tools to an agent.

    Parameters
    ----------
    server_url : str
        Base URL of the MCP server (e.g. ``"http://localhost:8080"``).
        Must be reachable from the Ray worker at initialization time.
    timeout : float
        Per-request timeout in seconds for MCP API calls. Defaults to 30s.
        Tool calls themselves may be slow (e.g. filesystem ops), so tune
        this to match the slowest expected tool in your MCP server.
    """

    def __init__(self, server_url: str, timeout: float = 30.0) -> None:
        self._server_url = server_url.rstrip("/")
        # One persistent HTTP session per MCP server. Established once when the
        # Ray Actor boots; reused for all list_tools and execute calls from this
        # Actor, eliminating per-call TCP handshake overhead.
        self._client = httpx.AsyncClient(
            base_url=self._server_url,
            timeout=timeout,
            headers={"Content-Type": "application/json"},
        )
        logger.info(f"MCPToolProvider initialized for server: {self._server_url}")

    async def list_tools(self) -> list[ToolDefinition]:
        """Fetch available tools from the MCP server.

        Called once at ``AgentDeployment`` startup (inside ``ToolRegistry.__init__``).
        The results are stored in ``ToolRegistry._tools`` for the lifetime of the Actor.

        Returns
        -------
        list[ToolDefinition]
            Tool definitions built from the MCP server's tool list response.

        Raises
        ------
        httpx.HTTPError
            If the MCP server is unreachable or returns a non-2xx response.
            This is fatal at Actor startup — an agent with broken tool connections
            should not start. Fail closed.
        """
        payload = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/list",
            "params": {},
        }
        response = await self._client.post("/", content=json.dumps(payload))
        response.raise_for_status()
        data = response.json()

        raw_tools: list[dict[str, Any]] = data.get("result", {}).get("tools", [])
        definitions: list[ToolDefinition] = []
        for raw in raw_tools:
            defn = _mcp_tool_to_definition(raw, provider=self)
            definitions.append(defn)
            logger.info(
                f"MCPToolProvider registered tool '{defn.name}' from {self._server_url}"
            )
        return definitions

    async def execute(self, name: str, arguments: dict[str, Any]) -> str:
        """Execute a named tool on the MCP server.

        Parameters
        ----------
        name : str
            Tool name (must match a tool returned by ``list_tools``).
        arguments : dict[str, Any]
            Tool arguments as a JSON-serializable dict.

        Returns
        -------
        str
            The tool's result as a string. If the MCP server returns a
            structured result, it is JSON-serialized.

        Raises
        ------
        httpx.HTTPError
            If the MCP server is unreachable or returns a non-2xx response.
        RuntimeError
            If the MCP server returns a JSON-RPC error object.
        """
        payload = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": name,
                "arguments": arguments,
            },
        }
        response = await self._client.post("/", content=json.dumps(payload))
        response.raise_for_status()
        data = response.json()

        if "error" in data:
            code = data["error"].get("code", "unknown")
            msg = data["error"].get("message", "unknown error")
            raise RuntimeError(
                f"MCP server '{self._server_url}' returned error for tool '{name}': "
                f"[{code}] {msg}"
            )

        result = data.get("result", {})
        # MCP results can contain a "content" list of text/image blocks.
        # Extract the first text block as the primary result string.
        content_blocks = result.get("content", [])
        if content_blocks:
            text_blocks = [
                block["text"] for block in content_blocks
                if block.get("type") == "text" and "text" in block
            ]
            if text_blocks:
                return "\n".join(text_blocks)

        # Fallback: JSON-serialize the raw result dict.
        return json.dumps(result)

    async def aclose(self) -> None:
        """Close the underlying async HTTP session. Called when the Ray Actor shuts down."""
        await self._client.aclose()

    def list_tools_sync(self) -> list[ToolDefinition]:
        """Synchronous variant of ``list_tools()``.

        Used by ``ToolRegistry.__init__`` when initializing inside a Ray Actor,
        where ``asyncio.run()`` would raise ``RuntimeError: This event loop is
        already running``. Uses a short-lived ``httpx.Client`` (synchronous)
        for this one startup call; all subsequent calls use the async client.

        Raises
        ------
        httpx.HTTPError
            If the MCP server is unreachable. Fatal at startup — fail closed.
        """
        payload = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/list",
            "params": {},
        }
        # Short-lived sync client: only used once at Actor startup.
        # The persistent async client (self._client) handles all runtime calls.
        with httpx.Client(
            base_url=self._server_url,
            timeout=self._client.timeout,
            headers={"Content-Type": "application/json"},
        ) as sync_client:
            response = sync_client.post("/", content=json.dumps(payload))
            response.raise_for_status()
            data = response.json()

        raw_tools: list[dict[str, Any]] = data.get("result", {}).get("tools", [])
        definitions: list[ToolDefinition] = []
        for raw in raw_tools:
            defn = _mcp_tool_to_definition(raw, provider=self)
            definitions.append(defn)
            logger.info(
                f"MCPToolProvider registered tool '{defn.name}' from {self._server_url}"
            )
        return definitions


def _mcp_tool_to_definition(
    raw: dict[str, Any],
    provider: MCPToolProvider,
) -> ToolDefinition:
    """Convert an MCP tool description to an AgentVault ``ToolDefinition``.

    MCP's ``tools/list`` response returns tools in a format close to but not
    identical to OpenAI's function-calling schema. This function normalizes it.

    Parameters
    ----------
    raw : dict
        A single tool object from the MCP ``tools/list`` response.
    provider : MCPToolProvider
        The provider instance that owns this tool (used for the schema source tag).
    """
    name: str = raw["name"]
    description: str = raw.get("description", f"Tool '{name}' from MCP server.")

    # MCP uses ``inputSchema`` (JSON Schema object). OpenAI expects ``parameters``.
    input_schema: dict[str, Any] = raw.get("inputSchema", {
        "type": "object",
        "properties": {},
        "required": [],
    })

    openai_schema = {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": input_schema,
        },
    }

    # ToolDefinition requires `fn` (the callable). For MCP tools, execution is
    # delegated to `provider.execute()` by ToolRegistry, so `fn` is never called
    # directly. We store a sentinel so the field is not None.
    # `is_async` is set True because provider.execute() is always awaitable.
    return ToolDefinition(
        name=name,
        description=description,
        schema=openai_schema,
        fn=_mcp_sentinel,
        is_async=True,
    )


async def _mcp_sentinel(*args: Any, **kwargs: Any) -> str:
    """Sentinel function. Never called — MCP tool execution is always routed
    through ``MCPToolProvider.execute()`` via ``ToolRegistry._provider_map``."""
    raise RuntimeError(
        "MCP sentinel function was called directly. This is a bug in ToolRegistry routing."
    )
