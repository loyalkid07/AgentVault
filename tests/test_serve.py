"""Focused tests for the Ray Serve worker and streaming contracts."""

from types import SimpleNamespace
from typing import Any

import pytest

from agentvault._types import LLMStreamEvent, ToolCall, ToolResult
from agentvault.serve import AgentDeployment


class FakeStore:
    def __init__(self) -> None:
        self.session = None
        self.saved_messages: list[list[dict[str, Any]]] = []
        self.closed = False

    async def get(self, session_id: str):
        return self.session

    async def save(self, session) -> None:
        self.session = session
        self.saved_messages.append([dict(message) for message in session.messages])

    async def close(self) -> None:
        self.closed = True


class FakeRegistry:
    has_tools = True
    schemas = [{"type": "function"}]

    def __init__(self) -> None:
        self.closed = False

    def render_filler(self, name: str, arguments: dict[str, Any]) -> str:
        return "Working on it."

    async def execute_tool_call(
        self,
        call_id: str,
        name: str,
        arguments: dict[str, Any],
    ) -> ToolResult:
        return ToolResult(call_id, name, "tool result", True)

    async def aclose(self) -> None:
        self.closed = True


class FakeStreamingLLM:
    def __init__(self) -> None:
        self.calls = 0

    async def stream_events(self, messages, tools=None):
        self.calls += 1
        if self.calls == 1:
            yield LLMStreamEvent(
                kind="tool_calls",
                tool_calls=[ToolCall("call-1", "lookup", {"query": "Ray"})],
            )
        else:
            yield LLMStreamEvent(kind="token", delta="Final answer")

    async def chat(self, messages, tools=None):
        raise AssertionError("streaming must not issue a second fallback LLM call")


async def _no_filler_bank() -> None:
    return None


@pytest.mark.asyncio
async def test_streaming_uses_one_llm_call_per_iteration_and_persists_tools() -> None:
    store = FakeStore()
    worker = SimpleNamespace(
        _config=SimpleNamespace(
            system_prompt="System",
            max_iterations=3,
            max_history_messages=50,
        ),
        _state_store=store,
        _tool_registry=FakeRegistry(),
        _llm=FakeStreamingLLM(),
        _ensure_filler_bank=_no_filler_bank,
    )

    chunks = [
        chunk
        async for chunk in AgentDeployment._stream_raw_impl(worker, "sid", "Question", {})
    ]

    assert worker._llm.calls == 2
    assert any(b"Final answer" in chunk for chunk in chunks)
    roles = [message["role"] for message in store.saved_messages[-1]]
    assert roles == ["system", "user", "assistant", "tool", "assistant"]
    tool_arguments = store.saved_messages[-1][2]["tool_calls"][0]["function"]["arguments"]
    assert tool_arguments == '{"query": "Ray"}'


@pytest.mark.asyncio
async def test_close_releases_registry_and_store() -> None:
    registry = FakeRegistry()
    store = FakeStore()
    worker = SimpleNamespace(_closed=False, _tool_registry=registry, _state_store=store)

    await AgentDeployment.close(worker)
    await AgentDeployment.close(worker)

    assert registry.closed is True
    assert store.closed is True


def test_deployment_builder_uses_standard_ray_serve_api(monkeypatch) -> None:
    import agentvault.serve as serve_module

    class FakeDeployment:
        def __init__(self, worker_class) -> None:
            self.worker_class = worker_class
            self.options_received = None

        def options(self, **options):
            self.options_received = options
            return self

    class FakeServe:
        def __init__(self) -> None:
            self.created = None

        def deployment(self, worker_class):
            self.created = FakeDeployment(worker_class)
            return self.created

    fake_serve = FakeServe()
    monkeypatch.setattr(serve_module, "_SERVE_AVAILABLE", True)
    monkeypatch.setattr(serve_module, "serve", fake_serve)

    deployment = AgentDeployment.deployment(num_replicas=2)

    assert issubclass(deployment.worker_class, AgentDeployment)
    assert deployment.options_received == {"num_replicas": 2}
