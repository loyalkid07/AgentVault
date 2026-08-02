"""Multi-agent orchestrator using the agent-as-tool pattern.

A coordinator agent delegates sub-tasks to specialized sub-agents.
Sub-agents are exposed to the coordinator LLM as tools, reusing
the existing tool-calling infrastructure with zero new abstractions.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any, Callable

from pydantic import BaseModel

from agentvault._types import (
    VerifierFn,
    assistant_tool_call_message,
    bounded_llm_messages,
    messages_with_output_schema,
)
from agentvault.agent import Agent
from agentvault.config import AgentConfig
from agentvault.errors import (
    AgentTimeoutError,
    AgentVaultError,
    ConfigurationError,
    MaxIterationsError,
    VerificationError,
)
from agentvault.executors.base import Executor
from agentvault.executors.local import AsyncLocalExecutor
from agentvault.llm.client import LLMClient
from agentvault.logging import SpanContext, get_logger, log_event
from agentvault.state.base import StateStore
from agentvault.state.memory import InMemoryStore

logger = get_logger(__name__)


class OrchestratorError(AgentVaultError):
    """Raised when sub-agent delegation fails."""


def _agent_to_tool_schema(agent: Agent) -> dict[str, Any]:
    """Generate an OpenAI tool schema that represents a sub-agent.

    The coordinator LLM sees each sub-agent as a tool it can call
    with a ``task`` parameter describing what to delegate.
    """
    return {
        "type": "function",
        "function": {
            "name": f"delegate_to_{agent.name}",
            "description": (
                f"Delegate a task to the '{agent.name}' agent. "
                f"This agent's specialty: {agent._config.system_prompt[:200]}"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {
                        "type": "string",
                        "description": "A clear, self-contained task description for this agent.",
                    },
                },
                "required": ["task"],
            },
        },
    }


class Orchestrator:
    """Coordinator that delegates sub-tasks to specialized agents.

    The orchestrator wraps each sub-agent as a tool, so the coordinator
    LLM can naturally decide which agent to delegate to and what task
    to give it.

    Parameters
    ----------
    name : str
        Orchestrator identifier.
    model : str
        LiteLLM model string for the coordinator LLM.
    system_prompt : str
        Instructions for the coordinator (e.g., how to decompose tasks).
    agents : list[Agent]
        Sub-agents available for delegation.
    tools : list[Callable] | None
        Additional ``@tool``-decorated functions available to the coordinator
        (on top of the sub-agent delegation tools).
    state_store : StateStore | None
        Session persistence. Defaults to ``InMemoryStore()``.
    executor : Executor | None
        Execution backend. Defaults to ``AsyncLocalExecutor()``.
    verifier : VerifierFn | None
        Optional verification callback for the coordinator's final output.
    output_schema : type[BaseModel] | None
        Optional Pydantic schema for structured output.
    max_iterations : int
        Max reasoning loop iterations for the coordinator.
    temperature : float
        Coordinator LLM temperature.

    Examples
    --------
    >>> researcher = Agent(name="researcher", model="gpt-4o", ...)
    >>> writer = Agent(name="writer", model="gpt-4o", ...)
    >>>
    >>> orchestrator = Orchestrator(
    ...     name="coordinator",
    ...     model="gpt-4o",
    ...     system_prompt="You coordinate research and writing tasks.",
    ...     agents=[researcher, writer],
    ... )
    >>> result = await orchestrator.run("Write a blog post about async Python")
    """

    def __init__(
        self,
        name: str,
        model: str,
        system_prompt: str,
        agents: list[Agent],
        tools: list[Callable] | None = None,
        state_store: StateStore | None = None,
        executor: Executor | None = None,
        verifier: VerifierFn | None = None,
        output_schema: type[BaseModel] | None = None,
        max_iterations: int = 15,
        max_retries: int = 3,
        max_history_messages: int | None = 50,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        timeout: float = 120.0,
    ) -> None:
        if not agents:
            raise ValueError("Orchestrator requires at least one sub-agent")
        agent_names = [agent.name for agent in agents]
        if len(set(agent_names)) != len(agent_names):
            raise ConfigurationError("Orchestrator sub-agent names must be unique")

        self._agents: dict[str, Agent] = {agent.name: agent for agent in agents}
        self._agent_schemas = [_agent_to_tool_schema(a) for a in agents]

        self._config = AgentConfig(
            name=name,
            model=model,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            max_iterations=max_iterations,
            max_retries=max_retries,
            max_history_messages=max_history_messages,
            timeout=timeout,
        )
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

        # Collect user-supplied tool schemas (if any)
        self._extra_tool_schemas: list[dict[str, Any]] = []
        self._extra_tools: dict[str, Callable] = {}
        for fn in (tools or []):
            defn = getattr(fn, "__tool_definition__", None)
            if defn is None:
                raise ConfigurationError(
                    f"Orchestrator tool '{getattr(fn, '__name__', fn)}' must use @tool"
                )
            delegation_names = {f"delegate_to_{agent_name}" for agent_name in agent_names}
            if defn.name in self._extra_tools or defn.name in delegation_names:
                raise ConfigurationError(f"Duplicate orchestrator tool '{defn.name}'")
            self._extra_tool_schemas.append(defn.schema)
            self._extra_tools[defn.name] = fn

    @property
    def name(self) -> str:
        """Orchestrator name."""
        return self._config.name

    async def run(
        self,
        input_text: str,
        session_id: str | None = None,
        **metadata: Any,
    ) -> str | BaseModel:
        """Execute the orchestrator's coordination loop.

        Parameters
        ----------
        input_text : str
            The user's high-level request.
        session_id : str | None
            Session ID for multi-turn conversations.
        **metadata
            Arbitrary metadata stored in the session.

        Returns
        -------
        str | BaseModel
            The coordinator's synthesized response.
        """
        try:
            return await asyncio.wait_for(
                self._executor.execute(
                    self._run_loop,
                    input_text,
                    session_id or uuid.uuid4().hex,
                    metadata,
                ),
                timeout=self._config.timeout,
            )
        except asyncio.TimeoutError as e:
            raise AgentTimeoutError(
                f"Orchestrator '{self.name}' exceeded timeout of {self._config.timeout}s"
            ) from e

    def run_sync(
        self,
        input_text: str,
        session_id: str | None = None,
        **metadata: Any,
    ) -> str | BaseModel:
        """Synchronous wrapper for scripts and notebooks."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop is None:
            return asyncio.run(self.run(input_text, session_id, **metadata))

        raise RuntimeError(
            "Cannot call run_sync() from within a running event loop. "
            "Use 'await orchestrator.run()' instead."
        )

    async def _run_loop(
        self,
        input_text: str,
        session_id: str,
        metadata: dict[str, Any],
    ) -> str | BaseModel:
        """The coordinator's Reason → Delegate → Synthesize loop."""
        from agentvault._types import Session

        with SpanContext(f"orchestrator.{self.name}.run") as run_span:
            log_event(
                logger,
                "orchestrator.run.start",
                orchestrator_name=self.name,
                session_id=session_id,
                agents=list(self._agents.keys()),
                input=input_text[:200],
            )

            session = await self._state_store.get(session_id)
            if session is None:
                session = Session(session_id=session_id, metadata=metadata)
                session.add_message("system", self._config.system_prompt)
            else:
                session.metadata.update(metadata)

            session.add_message("user", input_text)
            await self._state_store.save(session)

            # Combine agent delegation tools + any extra user tools
            all_tool_schemas = self._agent_schemas + self._extra_tool_schemas

            retries_remaining = self._config.max_retries

            for iteration in range(1, self._config.max_iterations + 1):
                llm_messages = bounded_llm_messages(
                    session.messages,
                    self._config.max_history_messages,
                )
                if self._output_schema is not None:
                    llm_messages = messages_with_output_schema(
                        session.messages,
                        self._output_schema.__name__,
                        self._output_schema.model_json_schema(),
                    )
                response = await self._llm.chat(
                    messages=llm_messages,
                    tools=all_tool_schemas if all_tool_schemas else None,
                )

                if response.tool_calls:
                    # Add assistant message with tool call metadata
                    session.messages.append(
                        assistant_tool_call_message(response.content, response.tool_calls)
                    )

                    # Execute all tool calls (agent delegations + regular tools) concurrently
                    tasks = []
                    for tc in response.tool_calls:
                        if tc.name.startswith("delegate_to_"):
                            agent_name = tc.name[len("delegate_to_"):]
                            tasks.append(
                                self._delegate(
                                    tc.id,
                                    agent_name,
                                    tc.arguments,
                                    session_id,
                                )
                            )
                        elif tc.name in self._extra_tools:
                            tasks.append(self._execute_extra_tool(tc.id, tc.name, tc.arguments))
                        else:
                            # Unknown tool — return error so LLM can adapt
                            async def _unknown(cid: str = tc.id, name: str = tc.name) -> dict:
                                return {"call_id": cid, "result": f"Unknown tool: {name}"}
                            tasks.append(_unknown())

                    results = await asyncio.gather(*tasks)

                    for result in results:
                        session.messages.append({
                            "role": "tool",
                            "tool_call_id": result["call_id"],
                            "content": result["result"],
                        })
                    # Checkpoint after every tool execution round — mirrors _loop.py.
                    # If the process crashes, the next request resumes from here.
                    await self._state_store.save(session)
                    continue

                # Text response from coordinator
                content = response.content or ""
                session.add_message("assistant", content)

                # Optional verification
                if self._verifier is not None:
                    verdict = await self._verifier(content)
                    if not verdict.passed:
                        retries_remaining -= 1
                        if retries_remaining < 0:
                            await self._state_store.save(session)
                            raise VerificationError(
                                f"Orchestrator verifier rejected after all retries. "
                                f"Last feedback: {verdict.feedback}"
                            )
                        session.add_message(
                            "user",
                            f"Your response was rejected. Please fix: {verdict.feedback}",
                        )
                        await self._state_store.save(session)
                        continue

                # Optional structured output
                if self._output_schema is not None:
                    try:
                        parsed = self._output_schema.model_validate_json(content)
                        await self._state_store.save(session)
                        return parsed
                    except Exception as e:
                        retries_remaining -= 1
                        if retries_remaining < 0:
                            await self._state_store.save(session)
                            raise VerificationError(
                                f"Failed to parse orchestrator response: {e}"
                            )
                        session.add_message(
                            "user",
                            f"Your response could not be parsed as valid JSON. Error: {e}. "
                            f"Please respond with valid JSON only.",
                        )
                        await self._state_store.save(session)
                        continue

                await self._state_store.save(session)
                log_event(
                    logger,
                    "orchestrator.run.end",
                    session_id=session_id,
                    iterations=iteration,
                    total_latency_ms=round(run_span.elapsed_ms, 2),
                )
                return content

            await self._state_store.save(session)
            raise MaxIterationsError(
                f"Orchestrator '{self.name}' hit max_iterations ({self._config.max_iterations})"
            )

    async def _delegate(
        self,
        call_id: str,
        agent_name: str,
        arguments: dict[str, Any],
        parent_session_id: str,
    ) -> dict[str, str]:
        """Delegate a task to a sub-agent and return its response."""
        agent = self._agents.get(agent_name)
        if agent is None:
            return {
                "call_id": call_id,
                "result": f"Agent '{agent_name}' not found. Available: {list(self._agents.keys())}",
            }

        task = arguments.get("task", "")
        log_event(
            logger,
            "orchestrator.delegate",
            agent_name=agent_name,
            task=task[:200],
        )

        try:
            result = await agent.run(
                task,
                session_id=f"{parent_session_id}:agent:{agent_name}",
            )
            return {"call_id": call_id, "result": str(result)}
        except Exception as e:
            logger.error(f"Sub-agent '{agent_name}' failed: {e}")
            return {"call_id": call_id, "result": f"Agent '{agent_name}' error: {e}"}

    async def _execute_extra_tool(
        self, call_id: str, name: str, arguments: dict[str, Any]
    ) -> dict[str, str]:
        """Execute a non-agent tool registered with the orchestrator."""
        fn = self._extra_tools[name]
        try:
            if asyncio.iscoroutinefunction(fn):
                result = await fn(**arguments)
            else:
                result = await asyncio.to_thread(fn, **arguments)
            return {"call_id": call_id, "result": str(result)}
        except Exception as e:
            return {"call_id": call_id, "result": f"Tool '{name}' error: {e}"}
