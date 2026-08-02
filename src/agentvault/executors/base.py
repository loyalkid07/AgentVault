"""Executor abstract base class."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Coroutine


class Executor(ABC):
    """Base class for all AgentVault executors.

    Distributed serving deliberately does not use this abstraction. Ray Serve
    deployments initialize their clients and tools inside persistent replicas;
    this executor interface remains for local execution strategies.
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
