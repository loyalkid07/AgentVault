"""Default async local executor. Zero overhead."""

from __future__ import annotations

from typing import Any, Callable, Coroutine

from agentvault.executors.base import Executor


class AsyncLocalExecutor(Executor):
    """Executes the agent loop in the current async event loop.

    This is the default executor. It simply ``await``s the run function
    with no distributed infrastructure, no serialization, and no overhead.
    """

    async def execute(
        self,
        run_fn: Callable[..., Coroutine[Any, Any, Any]],
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        return await run_fn(*args, **kwargs)
