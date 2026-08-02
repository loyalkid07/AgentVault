"""Core reasoning loop extracted as a free function.

This ensures the executor (e.g., AsyncLocalExecutor) does not capture the Agent
instance when running the loop function, keeping the dependency graph clean.

For distributed deployments, see ``agentvault.serve.AgentDeployment``.
"""

from __future__ import annotations

import asyncio
from typing import Any, Callable

from pydantic import BaseModel

from agentvault._types import (
    Session,
    VerifierFn,
    assistant_tool_call_message,
    bounded_llm_messages,
    messages_with_output_schema,
)
from agentvault.logging import SpanContext, get_logger, log_event
from agentvault.state.base import StateStore

logger = get_logger(__name__)


async def run_agent_loop(
    session_id: str,
    metadata: dict[str, Any],
    input_text: str,
    agent_name: str,
    model: str,
    system_prompt: str,
    max_iterations: int,
    max_retries: int,
    max_history_messages: int | None,
    tool_schemas: list[dict[str, Any]] | None,
    execute_tool_call: Callable,
    state_store: StateStore,
    llm_chat: Callable,
    verifier: VerifierFn | None = None,
    output_schema: type[BaseModel] | None = None,
) -> str | BaseModel:
    """The core Reason → Act → Observe loop."""
    with SpanContext(f"agent.{agent_name}.run") as run_span:
        log_event(
            logger,
            "agent.run.start",
            agent_name=agent_name,
            session_id=session_id,
            input=input_text[:200],
        )

        session = await state_store.get(session_id)
        if session is None:
            session = Session(session_id=session_id, metadata=metadata)
            session.add_message("system", system_prompt)
        else:
            session.metadata.update(metadata)

        session.add_message("user", input_text)
        await state_store.save(session)

        retries_remaining = max_retries

        for iteration in range(1, max_iterations + 1):
            llm_messages = bounded_llm_messages(
                session.messages,
                max_history_messages,
            )
            if output_schema is not None:
                llm_messages = messages_with_output_schema(
                    llm_messages,
                    output_schema.__name__,
                    output_schema.model_json_schema(),
                )
            response = await llm_chat(
                messages=llm_messages,
                tools=tool_schemas,
            )

            if response.tool_calls:
                session.messages.append(
                    assistant_tool_call_message(response.content, response.tool_calls)
                )

                results = await asyncio.gather(*[
                    execute_tool_call(
                        call_id=tc.id,
                        name=tc.name,
                        arguments=tc.arguments,
                    )
                    for tc in response.tool_calls
                ])

                for result in results:
                    session.messages.append({
                        "role": "tool",
                        "tool_call_id": result.call_id,
                        "content": result.result,
                    })
                await state_store.save(session)
                continue

            content = response.content or ""
            session.add_message("assistant", content)

            if verifier is not None:
                verdict = await verifier(content)
                log_event(
                    logger,
                    "verifier.check",
                    passed=verdict.passed,
                    feedback=verdict.feedback,
                )
                if not verdict.passed:
                    retries_remaining -= 1
                    if retries_remaining < 0:
                        await state_store.save(session)
                        from agentvault.errors import VerificationError
                        raise VerificationError(
                            f"Verifier rejected after {max_retries} retries. "
                            f"Last feedback: {verdict.feedback}"
                        )
                    session.add_message(
                        "user",
                        f"Your response was rejected. Please fix: {verdict.feedback}",
                    )
                    await state_store.save(session)
                    continue

            if output_schema is not None:
                try:
                    parsed = output_schema.model_validate_json(content)
                except Exception as e:
                    retries_remaining -= 1
                    if retries_remaining < 0:
                        await state_store.save(session)
                        from agentvault.errors import VerificationError
                        raise VerificationError(
                            f"Failed to parse response into {output_schema.__name__}: {e}"
                        )
                    session.add_message(
                        "user",
                        f"Your response could not be parsed as valid JSON matching "
                        f"the schema {output_schema.__name__}. Error: {e}. "
                        f"Please respond with valid JSON only.",
                    )
                    await state_store.save(session)
                    continue

                await state_store.save(session)
                log_event(
                    logger,
                    "agent.run.end",
                    session_id=session_id,
                    iterations=iteration,
                    total_latency_ms=round(run_span.elapsed_ms, 2),
                )
                return parsed

            await state_store.save(session)
            log_event(
                logger,
                "agent.run.end",
                session_id=session_id,
                iterations=iteration,
                total_latency_ms=round(run_span.elapsed_ms, 2),
            )
            return content

        await state_store.save(session)
        from agentvault.errors import MaxIterationsError
        raise MaxIterationsError(
            f"Agent '{agent_name}' hit max_iterations ({max_iterations}) "
            f"without producing a final response."
        )
