"""Structured logging for AgentVault.

Every significant event in the agent loop emits a structured JSON log
entry. If OpenTelemetry is installed, spans are created automatically.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from typing import Any

_LOG_LEVEL = os.environ.get("AGENTVAULT_LOG_LEVEL", "INFO").upper()

# -- Optional OTel integration --
# If opentelemetry is installed, we create spans. If not, we silently skip.
try:
    from opentelemetry import trace
    from opentelemetry.trace import Status, StatusCode

    _tracer = trace.get_tracer("agentvault")
    _OTEL_AVAILABLE = True
except ImportError:
    _tracer = None
    _OTEL_AVAILABLE = False


class _StructuredFormatter(logging.Formatter):
    """Formats log records as single-line JSON for machine consumption."""

    def format(self, record: logging.LogRecord) -> str:
        log_entry: dict[str, Any] = {
            "timestamp": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        # Merge any extra structured fields passed via `extra=`
        if hasattr(record, "structured_data"):
            log_entry["data"] = record.structured_data
        if record.exc_info and record.exc_info[0] is not None:
            log_entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(log_entry, default=str)


def get_logger(name: str) -> logging.Logger:
    """Get a structured logger for the given module name.

    Parameters
    ----------
    name : str
        Typically ``__name__`` of the calling module.

    Returns
    -------
    logging.Logger
        Configured logger with JSON formatting.
    """
    logger = logging.getLogger(name)

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(_StructuredFormatter())
        logger.addHandler(handler)
        logger.setLevel(getattr(logging, _LOG_LEVEL, logging.INFO))
        # Prevent duplicate logs from propagating to root logger
        logger.propagate = False

    return logger


def log_event(
    logger: logging.Logger,
    event: str,
    level: int = logging.INFO,
    **data: Any,
) -> None:
    """Emit a structured log event with optional OTel span attributes.

    Parameters
    ----------
    logger : logging.Logger
        The logger to emit the event on.
    event : str
        Event name (e.g., ``"llm.call.start"``).
    level : int
        Log level. Defaults to INFO.
    **data : Any
        Arbitrary key-value pairs attached to the log as structured data.
    """
    logger.log(
        level,
        event,
        extra={"structured_data": data},
    )

    # If OTel is available, set span attributes on the current span
    if _OTEL_AVAILABLE:
        span = trace.get_current_span()
        if span and span.is_recording():
            for key, value in data.items():
                try:
                    span.set_attribute(f"agentvault.{event}.{key}", str(value))
                except Exception:
                    pass  # OTel attribute errors are never fatal


class SpanContext:
    """Context manager for optional OTel spans.

    If OpenTelemetry is not installed, this is a no-op.
    """

    def __init__(self, name: str) -> None:
        self._name = name
        self._span = None
        self._activation = None
        self.start_time: float = 0.0

    def __enter__(self) -> SpanContext:
        self.start_time = time.perf_counter()
        if _OTEL_AVAILABLE and _tracer is not None:
            self._span = _tracer.start_span(self._name)
            self._activation = trace.use_span(self._span, end_on_exit=False)
            self._activation.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._span is not None:
            if exc_type is not None:
                if isinstance(exc_val, BaseException):
                    self._span.record_exception(exc_val)
                self._span.set_status(Status(StatusCode.ERROR, str(exc_val)))
            if self._activation is not None:
                self._activation.__exit__(exc_type, exc_val, exc_tb)
            self._span.end()

    @property
    def elapsed_ms(self) -> float:
        """Milliseconds elapsed since the span started."""
        return (time.perf_counter() - self.start_time) * 1000
