"""Executor abstract base class."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Coroutine


class Executor(ABC):
    """Base class for all AgentVault executors.
    
    IMPLEMENTATION NOTE FOR OPTION A:
    This base class uses Option A (minimal API surface change) for distributed 
    execution constraints. The `execute()` method remains the single interface 
    for both local and distributed execution. However, distributed executors 
    (like RayExecutor) enforce a strict contract at runtime: all arguments 
    passed to `execute` MUST be JSON-serializable primitives or Pydantic 
    BaseModels. Live object references (e.g., bound methods, in-memory state 
    stores) are rejected immediately with a ConfigurationError. This prevents 
    silent or cryptic cloudpickle serialization failures across the process 
    boundary. Local executors (e.g. AsyncLocalExecutor) are free to accept 
    live objects since they do not cross a process boundary.
    """

    @property
    def is_distributed(self) -> bool:
        """Return True if this executor crosses a process boundary."""
        return False

    @abstractmethod
    async def execute(
        self,
        run_fn: Callable[..., Coroutine[Any, Any, Any]],
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """Execute an agent's run coroutine.

        Parameters
        ----------
        run_fn : Callable
            The async function to execute.
        *args, **kwargs
            Arguments forwarded to ``run_fn``.

        Returns
        -------
        Any
            The result of ``run_fn``.
        """
        ...
