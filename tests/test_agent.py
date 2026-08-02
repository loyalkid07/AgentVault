"""AgentVault core test suite.

Runs with: pytest tests/ -v
Requires: pytest-asyncio (pip install agentvault[dev])

All LLM calls are intercepted by MockLLM so no API key is needed.
"""

import json
from typing import Any

import pytest

from agentvault import Agent, tool
from agentvault._types import LLMResponse, Session, ToolCall, Usage, VerifierResult
from agentvault.errors import MaxIterationsError, VerificationError
from agentvault.tools.registry import ToolRegistry
from agentvault.voice import sentence_chunks

# ---------------------------------------------------------------------------
# Shared test helpers
# ---------------------------------------------------------------------------

class MockLLM:
    """Fake LLM client that returns pre-configured responses in order."""

    def __init__(self) -> None:
        self.responses: list[LLMResponse] = []
        self.call_count: int = 0

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        if self.call_count < len(self.responses):
            response = self.responses[self.call_count]
        else:
            response = LLMResponse(
                content="Fallback response",
                tool_calls=None,
                usage=Usage(10, 10, 20),
                model="mock-model",
                latency_ms=10.0,
            )
        self.call_count += 1
        return response


def _resp(content: str | None = None, tool_calls: list[ToolCall] | None = None) -> LLMResponse:
    return LLMResponse(
        content=content,
        tool_calls=tool_calls,
        usage=Usage(0, 0, 0),
        model="mock",
        latency_ms=1.0,
    )


# ---------------------------------------------------------------------------
# Agent tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_agent_basic_execution() -> None:
    """Agent returns LLM text response on a single non-tool turn."""
    agent = Agent(name="test_agent", model="gpt-4o", system_prompt="Test.")
    mock = MockLLM()
    mock.responses = [_resp("Hello there!")]
    agent._llm = mock  # type: ignore[assignment]

    result = await agent.run("Hi")
    assert result == "Hello there!"
    assert mock.call_count == 1


@pytest.mark.asyncio
async def test_agent_tool_calling() -> None:
    """Agent executes a tool and returns the synthesized response."""

    @tool
    def echo(text: str) -> str:
        """Echo the text."""
        return f"Echo: {text}"

    agent = Agent(name="test_agent", model="gpt-4o", system_prompt="Test.", tools=[echo])
    mock = MockLLM()
    mock.responses = [
        _resp(tool_calls=[ToolCall(id="call_1", name="echo", arguments={"text": "Hello"})]),
        _resp("The tool said: Echo: Hello"),
    ]
    agent._llm = mock  # type: ignore[assignment]

    result = await agent.run("Echo Hello")
    assert result == "The tool said: Echo: Hello"
    assert mock.call_count == 2


@pytest.mark.asyncio
async def test_max_iterations() -> None:
    """MaxIterationsError is raised when the loop cap is hit."""

    @tool
    def keep_going() -> str:
        """Just keep going."""
        return "went"

    agent = Agent(
        name="test_agent",
        model="gpt-4o",
        system_prompt="Test.",
        tools=[keep_going],
        max_iterations=2,
    )
    mock = MockLLM()
    mock.responses = [
        _resp(tool_calls=[ToolCall(id=f"c{i}", name="keep_going", arguments={})])
        for i in range(10)
    ]
    agent._llm = mock  # type: ignore[assignment]

    with pytest.raises(MaxIterationsError):
        await agent.run("Start")


@pytest.mark.asyncio
async def test_verification_retries() -> None:
    """VerificationError is raised after max_retries verifier rejections."""

    async def always_fails(text: str) -> VerifierResult:
        return VerifierResult(passed=False, feedback="Never good enough.")

    agent = Agent(
        name="test_agent",
        model="gpt-4o",
        system_prompt="Test.",
        verifier=always_fails,
        max_retries=2,
    )
    mock = MockLLM()
    mock.responses = [_resp(f"Attempt {i}") for i in range(1, 4)]
    agent._llm = mock  # type: ignore[assignment]

    with pytest.raises(VerificationError, match="after 2 retries"):
        await agent.run("Start")

    assert mock.call_count == 3


# ---------------------------------------------------------------------------
# Session tests
# ---------------------------------------------------------------------------

def test_session_add_user_message() -> None:
    """add_user_message() appends a user role message."""
    s = Session(session_id="x")
    s.add_user_message("hello")
    assert s.messages == [{"role": "user", "content": "hello"}]


def test_session_add_assistant_message() -> None:
    """add_assistant_message() appends an assistant role message."""
    s = Session(session_id="x")
    s.add_assistant_message("hi")
    assert s.messages == [{"role": "assistant", "content": "hi"}]


def test_session_to_llm_messages_prepends_system() -> None:
    """to_llm_messages() prepends system prompt when messages list is empty."""
    s = Session(session_id="x")
    s.add_user_message("hello")
    msgs = s.to_llm_messages("You are a helpful assistant.")
    assert msgs[0] == {"role": "system", "content": "You are a helpful assistant."}
    assert msgs[1] == {"role": "user", "content": "hello"}


def test_session_to_llm_messages_no_prepend_if_system_exists() -> None:
    """to_llm_messages() does NOT prepend system if it's already first."""
    s = Session(session_id="x")
    s.add_message("system", "Original system.")
    s.add_user_message("hello")
    msgs = s.to_llm_messages("Different system.")
    # Must keep the original — no duplicate system message
    assert msgs[0] == {"role": "system", "content": "Original system."}
    assert len([m for m in msgs if m["role"] == "system"]) == 1


# ---------------------------------------------------------------------------
# sentence_chunks (voice utility) tests
# ---------------------------------------------------------------------------

async def _stream(tokens: list[str]):
    """Helper: async generator from a list of token strings."""
    for t in tokens:
        yield t


@pytest.mark.asyncio
async def test_sentence_chunks_basic() -> None:
    """Flushes on sentence-ending period."""
    tokens = ["Hello ", "world.", " How ", "are ", "you?"]
    result = []
    async for chunk in sentence_chunks(_stream(tokens)):
        result.append(chunk)
    assert result == ["Hello world.", "How are you?"]


@pytest.mark.asyncio
async def test_sentence_chunks_flushes_remainder() -> None:
    """Remaining buffer is flushed when the stream ends, even without punctuation."""
    tokens = ["No period here"]
    result = []
    async for chunk in sentence_chunks(_stream(tokens)):
        result.append(chunk)
    assert result == ["No period here"]


@pytest.mark.asyncio
async def test_sentence_chunks_newline_flush() -> None:
    """Flushes on newlines when flush_on_newline=True (default)."""
    tokens = ["Line one\n", "Line two\n", "Line three"]
    result = []
    async for chunk in sentence_chunks(_stream(tokens)):
        result.append(chunk)
    assert "Line one" in result
    assert "Line two" in result


@pytest.mark.asyncio
async def test_sentence_chunks_skips_short_fragments() -> None:
    """Fragments shorter than min_chunk_length are not yielded as separate chunks."""
    # "Ok." is 3 chars — below the default min_chunk_length=5
    tokens = ["Ok. This is a longer sentence."]
    result = []
    async for chunk in sentence_chunks(_stream(tokens), min_chunk_length=5):
        result.append(chunk)
    # "Ok" is too short to be its own chunk; it gets merged or skipped
    # The long sentence is definitely yielded
    full = " ".join(result)
    assert "longer sentence" in full


@pytest.mark.asyncio
async def test_sentence_chunks_empty_stream() -> None:
    """Empty token stream yields nothing."""
    result = []
    async for chunk in sentence_chunks(_stream([])):
        result.append(chunk)
    assert result == []

# ---------------------------------------------------------------------------
# ToolRegistry & Filler tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_tool_registry_filler_bank() -> None:
    """Test generating and rendering conversational fillers."""
    @tool
    def fetch_data(query: str, limit: int, verbose: bool) -> str:
        """Fetch some data."""
        return "Data"

    async def mock_filler_llm(prompt: str) -> str:
        return json.dumps([
            "Getting {query} with limit {limit} (verbose: {verbose}).",
            "Hold on, fetching {query}."
        ])

    registry = ToolRegistry(tools=[fetch_data], filler_llm=mock_filler_llm)
    await registry.build_filler_bank()

    assert "fetch_data" in registry.filler_bank
    assert len(registry.filler_bank["fetch_data"]) == 2

    # Test rendering logic and flattener
    args = {"query": "test", "limit": 10, "verbose": True}

    # Render multiple times to test recency exclusion and round-robin
    phrases = set()
    for _ in range(5):
        phrases.add(registry.render_filler("fetch_data", args))

    assert "Getting test with limit 10 (verbose: yes)." in phrases
    assert "Hold on, fetching test." in phrases

def test_render_filler_fallback() -> None:
    """If no fillers exist, rendering returns the fallback."""
    registry = ToolRegistry(tools=[])
    res = registry.render_filler("unknown_tool", {})
    assert res == "Let me work on that, one moment."
