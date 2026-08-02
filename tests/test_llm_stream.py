"""LLM streaming normalization tests."""

from types import SimpleNamespace

import pytest

from agentvault.errors import LLMError
from agentvault.llm.client import LLMClient, _parse_tool_calls


def test_malformed_tool_arguments_raise() -> None:
    raw_call = SimpleNamespace(
        id="call-1",
        function=SimpleNamespace(name="lookup", arguments="{bad json"),
    )

    with pytest.raises(LLMError, match="Invalid JSON arguments"):
        _parse_tool_calls([raw_call])


@pytest.mark.asyncio
async def test_stream_events_reassembles_tool_call_deltas(monkeypatch) -> None:
    import agentvault.llm.client as client_module

    chunks = [
        SimpleNamespace(
            choices=[SimpleNamespace(
                delta=SimpleNamespace(
                    content=None,
                    tool_calls=[SimpleNamespace(
                        index=0,
                        id="call-1",
                        function=SimpleNamespace(name="lookup", arguments='{"query":'),
                    )],
                ),
                finish_reason=None,
            )],
        ),
        SimpleNamespace(
            choices=[SimpleNamespace(
                delta=SimpleNamespace(
                    content=None,
                    tool_calls=[SimpleNamespace(
                        index=0,
                        id=None,
                        function=SimpleNamespace(name=None, arguments='"Ray"}'),
                    )],
                ),
                finish_reason="tool_calls",
            )],
        ),
    ]

    async def fake_stream():
        for chunk in chunks:
            yield chunk

    async def fake_completion(**kwargs):
        return fake_stream()

    monkeypatch.setattr(client_module.litellm, "acompletion", fake_completion)
    client = LLMClient(model="fake")

    events = [event async for event in client.stream_events([], tools=[{"type": "function"}])]

    assert len(events) == 1
    assert events[0].kind == "tool_calls"
    assert events[0].tool_calls[0].id == "call-1"
    assert events[0].tool_calls[0].arguments == {"query": "Ray"}
