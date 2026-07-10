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

from agentvault.agent import Agent
from agentvault.errors import AgentVaultError, MaxIterationsError, VerificationError
from agentvault.orchestrator import Orchestrator, OrchestratorError
from agentvault.tools import tool
from agentvault.tools.mcp_client import MCPToolProvider
from agentvault.state import InMemoryStore, RedisStore
from agentvault.executors import AsyncLocalExecutor
from agentvault._types import Session, VerifierResult, ToolCall, LLMResponse, ToolResult
from agentvault.serve import AgentDeployment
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
    "MaxIterationsError",
    "VerificationError",
    "OrchestratorError",
]
