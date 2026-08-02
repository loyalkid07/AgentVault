"""Focused tests for boundary validation and remaining correctness fixes."""

import json
from types import SimpleNamespace

import httpx
import pytest

from agentvault import Agent, tool
from agentvault._types import Session, bounded_llm_messages
from agentvault.errors import (
    ConfigurationError,
    StateConflictError,
    StateSerializationError,
    ToolDefinitionError,
)
from agentvault.orchestrator import Orchestrator
from agentvault.serve import RequestValidationError, _parse_agent_request
from agentvault.state.redis import RedisStore
from agentvault.tools.mcp_client import MCPToolProvider
from agentvault.tools.registry import ToolProvider, ToolRegistry


def test_pep604_optional_is_not_required() -> None:
    @tool
    def lookup(query: str | None) -> str:
        """Look up an optional query."""
        return query or ""

    parameters = lookup.__tool_definition__.schema["function"]["parameters"]
    assert parameters["properties"]["query"] == {"type": "string"}
    assert parameters["required"] == []


def test_tool_parameters_require_annotations() -> None:
    with pytest.raises(ToolDefinitionError, match="must have a type annotation"):

        @tool
        def invalid(value):
            """An invalid untyped tool."""
            return value


def test_context_window_does_not_start_with_orphaned_tool_results() -> None:
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "old"},
        {"role": "assistant", "content": "", "tool_calls": []},
        {"role": "tool", "content": "one"},
        {"role": "tool", "content": "two"},
        {"role": "assistant", "content": "answer"},
        {"role": "user", "content": "new"},
    ]

    bounded = bounded_llm_messages(messages, 4)

    assert bounded[0]["role"] == "system"
    assert bounded[1]["role"] == "assistant"
    assert bounded[-1]["content"] == "new"


@pytest.mark.asyncio
async def test_tool_success_does_not_depend_on_result_text() -> None:
    @tool
    def misleading() -> str:
        """Return text that resembles the old error convention."""
        return "Error executing tool is a phrase in this valid result"

    result = await ToolRegistry([misleading]).execute_tool_call(
        "call-1",
        "misleading",
        {},
    )

    assert result.success is True


@pytest.mark.asyncio
async def test_request_validation_is_explicit() -> None:
    valid = SimpleNamespace(
        json=lambda: _async_value({
            "session_id": " session ",
            "input_text": "hello",
            "metadata": {"tenant": "one"},
        })
    )
    assert await _parse_agent_request(valid) == (
        "session",
        "hello",
        {"tenant": "one"},
    )

    invalid = SimpleNamespace(json=lambda: _async_value({"input_text": "hello"}))
    with pytest.raises(RequestValidationError, match="session_id"):
        await _parse_agent_request(invalid)


async def _async_value(value):
    return value


class FakePipeline:
    def __init__(self, raw: str | None = None) -> None:
        self.raw = raw
        self.saved_payload: str | None = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, traceback) -> None:
        return None

    async def watch(self, key: str) -> None:
        return None

    async def get(self, key: str) -> str | None:
        return self.raw

    async def unwatch(self) -> None:
        return None

    def multi(self) -> None:
        return None

    def set(self, key: str, payload: str, ex: int) -> None:
        self.saved_payload = payload

    async def execute(self) -> None:
        return None


class FakeRedisClient:
    def __init__(self, raw: str | None = None) -> None:
        self.pipe = FakePipeline(raw)

    def pipeline(self, transaction: bool = True) -> FakePipeline:
        return self.pipe


def _fake_redis_store(raw: str | None = None) -> RedisStore:
    store = object.__new__(RedisStore)
    store._client = FakeRedisClient(raw)
    store._ttl = 60
    store._prefix = "test:"
    return store


@pytest.mark.asyncio
async def test_redis_save_uses_optimistic_revision() -> None:
    store = _fake_redis_store()
    session = Session("one")

    await store.save(session)

    assert session.revision == 1
    payload = json.loads(store._client.pipe.saved_payload)
    assert payload["revision"] == 1


@pytest.mark.asyncio
async def test_redis_save_rejects_stale_session() -> None:
    current = json.dumps({"revision": 2})
    store = _fake_redis_store(current)
    session = Session("one", revision=1)

    with pytest.raises(StateConflictError, match="changed from revision"):
        await store.save(session)


@pytest.mark.asyncio
async def test_redis_save_rejects_non_json_metadata() -> None:
    store = _fake_redis_store()
    session = Session("one", metadata={"bad": object()})

    with pytest.raises(StateSerializationError, match="not JSON serializable"):
        await store.save(session)
    assert session.revision == 0


class FakeProvider(ToolProvider):
    def __init__(self) -> None:
        self.list_calls = 0
        self.closed = False

    async def list_tools(self):
        self.list_calls += 1
        return []

    async def execute(self, name, arguments):
        return "unused"

    async def aclose(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_registry_initializes_and_closes_provider_once() -> None:
    provider = FakeProvider()
    registry = ToolRegistry(tool_providers=[provider])

    await registry.initialize()
    await registry.initialize()
    await registry.aclose()

    assert provider.list_calls == 1
    assert provider.closed is True


@pytest.mark.asyncio
async def test_mcp_lifecycle_pagination_and_structured_result() -> None:
    methods: list[str] = []
    request_ids: list[int] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE":
            return httpx.Response(204)
        body = json.loads(request.content)
        method = body["method"]
        methods.append(method)
        if "id" in body:
            request_ids.append(body["id"])
        if method == "initialize":
            return httpx.Response(
                200,
                headers={"Mcp-Session-Id": "session-1"},
                json={
                    "jsonrpc": "2.0",
                    "id": body["id"],
                    "result": {
                        "protocolVersion": "2025-06-18",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "fake", "version": "1"},
                    },
                },
            )
        if method == "notifications/initialized":
            assert request.headers["mcp-session-id"] == "session-1"
            return httpx.Response(202)
        if method == "tools/list":
            cursor = body["params"].get("cursor")
            tool_name = "second" if cursor else "first"
            result = {
                "tools": [{
                    "name": tool_name,
                    "description": tool_name,
                    "inputSchema": {"type": "object", "properties": {}},
                }]
            }
            if cursor is None:
                result["nextCursor"] = "page-2"
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": result})
        return httpx.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": body["id"],
                "result": {"structuredContent": {"ok": True}},
            },
        )

    provider = MCPToolProvider("https://mcp.example.test/mcp")
    await provider._client.aclose()
    provider._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        tools = await provider.list_tools()
        result = await provider.execute("first", {})
    finally:
        await provider.aclose()

    assert [definition.name for definition in tools] == ["first", "second"]
    assert json.loads(result) == {"ok": True}
    assert methods == [
        "initialize",
        "notifications/initialized",
        "tools/list",
        "tools/list",
        "tools/call",
    ]
    assert request_ids == sorted(set(request_ids))


def test_orchestrator_rejects_duplicate_agents() -> None:
    first = Agent("same", "fake", "First")
    second = Agent("same", "fake", "Second")

    with pytest.raises(ConfigurationError, match="must be unique"):
        Orchestrator("coordinator", "fake", "Coordinate", [first, second])
