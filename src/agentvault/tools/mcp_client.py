"""MCP (Model Context Protocol) tool provider.

Implements the ``ToolProvider`` interface so that external MCP servers can
be connected to an agent as a drop-in tool source, with no changes to the
core agent loop or tool registry.

Usage::

    from agentvault.tools.mcp_client import MCPToolProvider

    class ResearcherAgent(AgentDeployment):
        def setup_tool_providers(self):
            return [
                MCPToolProvider("http://github-mcp-server:8080"),
                MCPToolProvider("http://filesystem-mcp-server:8081"),
            ]

    app = ResearcherAgent.deployment(num_replicas=2).bind(...)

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
from itertools import count
from typing import Any, Mapping

import httpx

from agentvault._types import ToolDefinition
from agentvault.logging import get_logger
from agentvault.tools.registry import ToolProvider

logger = get_logger(__name__)

_PROTOCOL_VERSION = "2025-06-18"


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

    def __init__(
        self,
        server_url: str,
        timeout: float = 30.0,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        self._server_url = server_url.rstrip("/")
        self._request_ids = count(1)
        self._session_id: str | None = None
        self._protocol_version = _PROTOCOL_VERSION
        self._initialized = False
        self._initialize_lock = __import__("asyncio").Lock()
        client_headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            **dict(headers or {}),
        }
        self._client = httpx.AsyncClient(
            timeout=timeout,
            headers=client_headers,
        )
        logger.info(f"MCPToolProvider initialized for server: {self._server_url}")

    def _request_headers(self) -> dict[str, str]:
        headers = {"MCP-Protocol-Version": self._protocol_version}
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
        return headers

    async def _post(self, payload: dict[str, Any]) -> tuple[httpx.Response, dict[str, Any]]:
        response = await self._client.post(
            self._server_url,
            json=payload,
            headers=self._request_headers(),
        )
        response.raise_for_status()
        if response.status_code == 202 or not response.content:
            return response, {}
        content_type = response.headers.get("content-type", "")
        if "application/json" not in content_type:
            raise RuntimeError(
                "AgentVault's MCP provider currently requires application/json "
                "responses; streaming MCP responses are not supported"
            )
        data = response.json()
        if not isinstance(data, dict):
            raise RuntimeError("MCP server returned a non-object JSON-RPC response")
        if "error" in data:
            error = data.get("error") or {}
            raise RuntimeError(
                f"MCP server '{self._server_url}' returned "
                f"[{error.get('code', 'unknown')}] {error.get('message', 'unknown error')}"
            )
        return response, data

    async def initialize(self) -> None:
        """Negotiate protocol/capabilities once before normal MCP operations."""
        if self._initialized:
            return
        async with self._initialize_lock:
            if self._initialized:
                return
            request_id = next(self._request_ids)
            response, data = await self._post({
                "jsonrpc": "2.0",
                "id": request_id,
                "method": "initialize",
                "params": {
                    "protocolVersion": _PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "agentvault", "version": "0.2.0"},
                },
            })
            result = data.get("result")
            if not isinstance(result, dict):
                raise RuntimeError("MCP initialize response is missing a result object")
            negotiated = result.get("protocolVersion")
            if not isinstance(negotiated, str) or not negotiated:
                raise RuntimeError("MCP initialize response has no protocol version")
            capabilities = result.get("capabilities", {})
            if not isinstance(capabilities, dict) or "tools" not in capabilities:
                raise RuntimeError("MCP server did not advertise the tools capability")

            self._protocol_version = negotiated
            self._session_id = response.headers.get("Mcp-Session-Id")
            await self._post({
                "jsonrpc": "2.0",
                "method": "notifications/initialized",
            })
            self._initialized = True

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
        await self.initialize()
        raw_tools: list[dict[str, Any]] = []
        cursor: str | None = None
        while True:
            params = {"cursor": cursor} if cursor else {}
            _, data = await self._post({
                "jsonrpc": "2.0",
                "id": next(self._request_ids),
                "method": "tools/list",
                "params": params,
            })
            result = data.get("result")
            if not isinstance(result, dict):
                raise RuntimeError("MCP tools/list response is missing a result object")
            page = result.get("tools", [])
            if not isinstance(page, list):
                raise RuntimeError("MCP tools/list result has a non-list tools field")
            raw_tools.extend(page)
            cursor = result.get("nextCursor")
            if not cursor:
                break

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
        await self.initialize()
        _, data = await self._post({
            "jsonrpc": "2.0",
            "id": next(self._request_ids),
            "method": "tools/call",
            "params": {
                "name": name,
                "arguments": arguments,
            },
        })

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
                text = "\n".join(text_blocks)
                if result.get("isError"):
                    raise RuntimeError(text)
                return text

        if result.get("isError"):
            raise RuntimeError(f"MCP tool '{name}' reported an execution error")

        if "structuredContent" in result:
            return json.dumps(result["structuredContent"])

        # Fallback: JSON-serialize the raw result dict.
        return json.dumps(result)

    async def aclose(self) -> None:
        """Close the underlying async HTTP session. Called when the Ray Actor shuts down."""
        if self._session_id:
            try:
                response = await self._client.delete(
                    self._server_url,
                    headers=self._request_headers(),
                )
                if response.status_code not in (200, 202, 204, 405):
                    response.raise_for_status()
            except httpx.HTTPError as e:
                logger.warning("Failed to terminate MCP session: %s", e)
        await self._client.aclose()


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
