"""In-memory state store for local development.

Not thread-safe. Not suitable for concurrent production workloads.
Use ``RedisStore`` for production.
"""

from __future__ import annotations

from agentvault._types import Session
from agentvault.logging import get_logger
from agentvault.state.base import StateStore

logger = get_logger(__name__)


class InMemoryStore(StateStore):
    """Dict-backed session store for development and testing.

    Sessions persist until the process dies or ``delete()`` is called.
    No TTL support.
    """

    def __init__(self) -> None:
        logger.warning(
            "InMemoryStore is not thread-safe and should not be used in "
            "production HTTP servers. Use RedisStore for concurrent workloads."
        )
        self._store: dict[str, Session] = {}

    async def get(self, session_id: str) -> Session | None:
        return self._store.get(session_id)

    async def save(self, session: Session) -> None:
        self._store[session.session_id] = session

    async def delete(self, session_id: str) -> None:
        self._store.pop(session_id, None)
