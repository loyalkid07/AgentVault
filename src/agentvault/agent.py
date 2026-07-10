"""Core Agent class — the heart of AgentVault.

Implements the Reason → Act → Observe loop with pluggable backends
for state, execution, tools, and verification.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any, Callable, Awaitable, Type

from pydantic import BaseModel

from agentvault._loop import run_agent_loop
from agentvault._types import (
    LLMResponse,
    Session,
    ToolCall,
    ToolResult,
    VerifierResult,
    VerifierFn,
)
from agentvault.config import AgentConfig
from agentvault.errors import (
    AgentVaultError,
    ConfigurationError,
    MaxIterationsError,
    VerificationError,
    AgentTimeoutError,
)
from agentvault.executors.base import Executor
from agentvault.executors.local import AsyncLocalExecutor
from agentvault.llm.client import LLMClient
from agentvault.logging import get_logger, log_event, SpanContext
from agentvault.state.base import StateStore
from agentvault.state.memory import InMemoryStore
from agentvault.tools.registry import ToolRegistry

logger = get_logger(__name__)


class Agent:
    """LLM-powered agent with tool calling, verification, and pluggable backends.

    Parameters
    ----------
    name : str
        Unique agent identifier.
    model : str
        LiteLLM model string (e.g., ``"gpt-4o"``).
    system_prompt : str
        System-level instructions for the LLM.
    tools : list[Callable] | None
        Functions decorated with ``@tool``.
    state_store : StateStore | None
        Session persistence backend. Defaults to ``InMemoryStore()``.
    executor : Executor | None
        Execution backend. Defaults to ``AsyncLocalExecutor()``.
    verifier : VerifierFn | None
        Optional callback to validate agent responses before returning.
    output_schema : type[BaseModel] | None
        Optional Pydantic model. If set, the agent's response is parsed
        and validated against this schema.
    max_iterations : int
        Hard cap on reasoning loop iterations.
    max_retries : int
        Number of verifier rejections before raising ``VerificationError``.
    temperature : float
        LLM sampling temperature.
    max_tokens : int | None
        Maximum tokens per LLM call.
    timeout : float
        Per-request timeout in seconds.

    Examples
    --------
    >>> from agentvault import Agent, tool
    >>>
    >>> @tool
    ... def search(query: str) -> str:
    ...     \"\"\"Search the web.\"\"\"
    ...     return f"Results for {query}"
    >>>
    >>> agent = Agent(
    ...     name="researcher",
    ...     model="gpt-4o",
    ...     system_prompt="You are a research assistant.",
    ...     tools=[search],
    ... )
    >>> result = await agent.run("Find papers on RAG")
    """

    def __init__(
        self,
        name: str,
        model: str,
        system_prompt: str,
        tools: list[Callable] | None = None,
        state_store: StateStore | None = None,
        executor: Executor | None = None,
        verifier: VerifierFn | None = None,
        output_schema: Type[BaseModel] | None = None,
        max_iterations: int = 10,
        max_retries: int = 3,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        timeout: float = 120.0,
    ) -> None:
        self._config = AgentConfig(
            name=name,
            model=model,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            max_iterations=max_iterations,
            max_retries=max_retries,
            timeout=timeout,
        )
        self._tool_registry = ToolRegistry(tools)
        self._state_store = state_store or InMemoryStore()
        self._executor = executor or AsyncLocalExecutor()
        self._verifier = verifier
        self._output_schema = output_schema
        self._llm = LLMClient(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
        )
        
        if getattr(self._executor, "is_distributed", False):
            raise ConfigurationError(
                "RayExecutor is no longer supported. Use agentvault.serve.AgentDeployment "
                "for distributed deployments. See the README for migration instructions."
            )

    @property
    def name(self) -> str:
        """Agent name."""
        return self._config.name

    @property
    def model(self) -> str:
        """LLM model string."""
        return self._config.model

    async def run(
        self,
        input_text: str,
        session_id: str | None = None,
        **metadata: Any,
    ) -> str | BaseModel:
        """Execute the agent's reasoning loop.

        Parameters
        ----------
        input_text : str
            The user's message.
        session_id : str | None
            Session identifier for stateful conversations. If None,
            a new UUID is generated (single-turn mode).
        **metadata
            Arbitrary key-value pairs stored in the session metadata.

        Returns
        -------
        str | BaseModel
            The agent's response. Returns a Pydantic model instance
            if ``output_schema`` was set, otherwise a string.

        Raises
        ------
        MaxIterationsError
            If the loop hits ``max_iterations`` without producing a response.
        VerificationError
            If the verifier rejects after ``max_retries`` attempts.
        """
        import asyncio
        from agentvault.errors import AgentTimeoutError
        
        try:
            return await asyncio.wait_for(
                self._executor.execute(
                    run_agent_loop,
                    session_id=session_id or str(uuid.uuid4()),
                    metadata=metadata,
                    input_text=input_text,
                    agent_name=self.name,
                    model=self.model,
                    system_prompt=self._config.system_prompt,
                    max_iterations=self._config.max_iterations,
                    max_retries=self._config.max_retries,
                    tool_schemas=self._tool_registry.schemas if self._tool_registry.has_tools else None,
                    execute_tool_call=self._tool_registry.execute_tool_call,
                    state_store=self._state_store,
                    llm_chat=self._llm.chat,
                    verifier=self._verifier,
                    output_schema=self._output_schema,
                ),
                timeout=self._config.timeout,
            )
        except asyncio.TimeoutError as e:
            raise AgentTimeoutError(f"Agent '{self.name}' exceeded global timeout of {self._config.timeout}s") from e

    def run_sync(
        self,
        input_text: str,
        session_id: str | None = None,
        **metadata: Any,
    ) -> str | BaseModel:
        """Synchronous wrapper around ``run()`` for scripts and notebooks.

        Creates a new event loop if none is running (e.g., in scripts).
        Uses the existing loop if called from within an async context
        that supports nested runs (e.g., Jupyter with nest_asyncio).
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop is None:
            return asyncio.run(self.run(input_text, session_id, **metadata))

        # If inside an existing loop (e.g. Jupyter), try nest_asyncio
        try:
            import nest_asyncio
            nest_asyncio.apply()
            return asyncio.run(self.run(input_text, session_id, **metadata))
        except ImportError:
            raise RuntimeError(
                "Cannot call run_sync() from within a running event loop. "
                "Use 'await agent.run()' instead, or install nest_asyncio."
            )


