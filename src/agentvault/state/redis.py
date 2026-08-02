"""Redis-backed state store for production workloads.

Requires ``redis[hiredis]`` (install via ``pip install agentvault[redis]``).
Sessions are stored as JSON strings with configurable TTL.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from agentvault._types import Session
from agentvault.errors import (
    StateConflictError,
    StateConnectionError,
    StateSerializationError,
)
from agentvault.logging import get_logger
from agentvault.state.base import StateStore

logger = get_logger(__name__)

try:
    import redis.asyncio as aioredis
    from redis.exceptions import ConnectionError as RedisConnectionError
    from redis.exceptions import WatchError as RedisWatchError
    _REDIS_AVAILABLE = True
except ImportError:
    aioredis = None  # type: ignore[assignment]

    class RedisConnectionError(Exception):  # type: ignore[no-redef]
        pass

    class RedisWatchError(Exception):  # type: ignore[no-redef]
        pass

    _REDIS_AVAILABLE = False


def _session_to_dict(session: Session) -> dict[str, Any]:
    """Serialize a Session to a JSON-compatible dict."""
    return {
        "session_id": session.session_id,
        "messages": session.messages,
        "metadata": session.metadata,
        "revision": session.revision,
        "created_at": session.created_at.isoformat(),
        "updated_at": session.updated_at.isoformat(),
    }


def _dict_to_session(data: dict[str, Any]) -> Session:
    """Deserialize a dict back into a Session object."""
    return Session(
        session_id=data["session_id"],
        messages=data["messages"],
        metadata=data.get("metadata", {}),
        revision=int(data.get("revision", 0)),
        created_at=datetime.fromisoformat(data["created_at"]),
        updated_at=datetime.fromisoformat(data["updated_at"]),
    )


class RedisStore(StateStore):
    """Production-ready session store backed by Redis.

    Parameters
    ----------
    url : str
        Redis connection URL (e.g., ``"redis://localhost:6379/0"``).
    ttl : int
        Time-to-live in seconds for session keys. Default is 3600 (1 hour).
    key_prefix : str
        Prefix for all Redis keys to avoid collisions with other apps
        sharing the same Redis instance.
    """

    def __init__(
        self,
        url: str = "redis://localhost:6379/0",
        ttl: int = 3600,
        key_prefix: str = "agentvault:session:",
    ) -> None:
        if not _REDIS_AVAILABLE:
            raise ImportError(
                "Redis is not installed. Install it with: pip install agentvault[redis]"
            )
        self._client: aioredis.Redis = aioredis.from_url(url, decode_responses=True)
        self.redis_url = url
        self._ttl = ttl
        self._prefix = key_prefix

    def _key(self, session_id: str) -> str:
        """Build the full Redis key for a session."""
        return f"{self._prefix}{session_id}"

    async def get(self, session_id: str) -> Session | None:
        try:
            raw = await self._client.get(self._key(session_id))
        except RedisConnectionError as e:
            raise StateConnectionError(f"Failed to connect to Redis: {e}") from e

        if raw is None:
            return None
        try:
            data = json.loads(raw)
            return _dict_to_session(data)
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as e:
            logger.error(f"Failed to deserialize session '{session_id}': {e}")
            try:
                # Dead letter approach: rename the key so the next request gets a fresh session,
                # but the corrupted data is preserved for debugging.
                corrupt_key = f"corrupt:{self._key(session_id)}"
                await self._client.rename(self._key(session_id), corrupt_key)
            except Exception as rename_err:
                logger.error(f"Failed to rename corrupted session '{session_id}': {rename_err}")

            raise StateSerializationError(f"Session data corrupted or invalid format: {e}") from e

    async def save(self, session: Session) -> None:
        """Save only if the caller still owns the latest session revision."""
        key = self._key(session.session_id)
        expected_revision = session.revision
        session.updated_at = datetime.now(timezone.utc)
        try:
            async with self._client.pipeline(transaction=True) as pipe:
                await pipe.watch(key)
                raw = await pipe.get(key)
                current_revision = 0
                if raw is not None:
                    current = json.loads(raw)
                    if not isinstance(current, dict):
                        raise StateSerializationError(
                            f"Stored session '{session.session_id}' is not a JSON object"
                        )
                    current_revision = int(current.get("revision", 0))

                if current_revision != expected_revision:
                    await pipe.unwatch()
                    raise StateConflictError(
                        f"Session '{session.session_id}' changed from revision "
                        f"{expected_revision} to {current_revision}; reload and retry"
                    )

                session.revision = expected_revision + 1
                payload = json.dumps(_session_to_dict(session))
                pipe.multi()
                pipe.set(key, payload, ex=self._ttl)
                await pipe.execute()
        except RedisWatchError as e:
            session.revision = expected_revision
            raise StateConflictError(
                f"Session '{session.session_id}' was updated concurrently; reload and retry"
            ) from e
        except RedisConnectionError as e:
            session.revision = expected_revision
            raise StateConnectionError(f"Failed to connect to Redis: {e}") from e
        except (json.JSONDecodeError, TypeError, ValueError) as e:
            session.revision = expected_revision
            raise StateSerializationError(
                f"Session '{session.session_id}' is not JSON serializable: {e}"
            ) from e

    async def delete(self, session_id: str) -> None:
        try:
            await self._client.delete(self._key(session_id))
        except RedisConnectionError as e:
            raise StateConnectionError(f"Failed to connect to Redis: {e}") from e

    async def close(self) -> None:
        """Close the Redis connection."""
        await self._client.aclose()
