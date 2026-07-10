"""StateStore abstract base class."""

from __future__ import annotations

from abc import ABC, abstractmethod

from agentvault._types import Session


class StateStore(ABC):
    """Abstract base for session state persistence.

    Implementations must provide get, save, and delete operations.

    The agent calls ``get`` once at request start to load (or create) the session.
    ``save`` is called after every tool execution round (durable checkpointing)
    and once more at the end of the request. This means multiple ``save`` calls
    can occur per request — size your Redis connection pool and write throughput
    accordingly.
    """

    @abstractmethod
    async def get(self, session_id: str) -> Session | None:
        """Retrieve a session by ID.

        Returns
        -------
        Session | None
            The session if found, None otherwise.
        """
        ...

    @abstractmethod
    async def save(self, session: Session) -> None:
        """Persist a session (create or update)."""
        ...

    @abstractmethod
    async def delete(self, session_id: str) -> None:
        """Delete a session by ID. No-op if session does not exist."""
        ...
