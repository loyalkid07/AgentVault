"""AgentVault — Lightweight, stateless-by-design agent harness.

Public API surface:

    # Core
    Agent, Orchestrator

    # Tools
    tool

    # State Stores
    InMemoryStore, RedisStore

    # Executors (local)
    AsyncLocalExecutor

    # Distributed Serving
    AgentDeployment

    # Types
    Session, VerifierResult, ToolCall, LLMResponse, ToolResult

    # Errors
    AgentVaultError, MaxIterationsError, VerificationError
"""

from agentvault._types import LLMResponse, Session, ToolCall, ToolResult, VerifierResult
from agentvault.agent import Agent
from agentvault.errors import (
    AgentTimeoutError,
    AgentVaultError,
    ConfigurationError,
    LLMConnectionError,
    LLMContextLengthError,
    LLMError,
    LLMRateLimitError,
    MaxIterationsError,
    StateConflictError,
    StateConnectionError,
    StateSerializationError,
    StateStoreError,
    ToolDefinitionError,
    ToolError,
    ToolExecutionError,
    VerificationError,
)
from agentvault.executors import AsyncLocalExecutor
from agentvault.orchestrator import Orchestrator, OrchestratorError
from agentvault.serve import AgentDeployment
from agentvault.state import InMemoryStore, RedisStore
from agentvault.tools import tool
from agentvault.tools.mcp_client import MCPToolProvider
from agentvault.voice import sentence_chunks

__version__ = "0.2.0"

__all__ = [
    # Core
    "Agent",
    "Orchestrator",
    # Tools
    "tool",
    "MCPToolProvider",
    # State Stores
    "InMemoryStore",
    "RedisStore",
    # Executors (local)
    "AsyncLocalExecutor",
    # Distributed Serving
    "AgentDeployment",
    # Voice Utility
    "sentence_chunks",
    # Types
    "Session",
    "VerifierResult",
    "ToolCall",
    "LLMResponse",
    "ToolResult",
    # Errors
    "AgentVaultError",
    "AgentTimeoutError",
    "ConfigurationError",
    "MaxIterationsError",
    "VerificationError",
    "OrchestratorError",
    "StateStoreError",
    "StateConnectionError",
    "StateSerializationError",
    "StateConflictError",
    "LLMError",
    "LLMConnectionError",
    "LLMRateLimitError",
    "LLMContextLengthError",
    "ToolError",
    "ToolDefinitionError",
    "ToolExecutionError",
]
