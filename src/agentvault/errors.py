class AgentVaultError(Exception):
    """Base exception for all AgentVault errors."""

class ConfigurationError(AgentVaultError):
    """Raised when there is a configuration issue."""

class MaxIterationsError(AgentVaultError):
    """Raised when the agent hits max_iterations without completing."""

class VerificationError(AgentVaultError):
    """Raised when the verifier rejects after all retries are exhausted."""

class StateStoreError(AgentVaultError):
    """Base exception for state storage errors."""

class StateConnectionError(StateStoreError):
    """Raised when the state store cannot be reached."""

class StateSerializationError(StateStoreError):
    """Raised when session data cannot be parsed or serialized."""

class StateConflictError(StateStoreError):
    """Raised when a stale session would overwrite a newer stored revision."""

class LLMError(AgentVaultError):
    """Base exception for LLM provider errors."""

class LLMConnectionError(LLMError):
    """Network or timeout failure talking to the LLM provider."""

class LLMRateLimitError(LLMError):
    """Rate limit (429) after all retries exhausted."""

class LLMContextLengthError(LLMError):
    """Input exceeds the model's context window."""

class ToolError(AgentVaultError):
    """Base exception for tool-related errors."""

class ToolDefinitionError(ToolError):
    """Raised when a function cannot be converted to a tool definition."""

class ToolExecutionError(ToolError):
    """Raised when a tool execution fails catastrophically."""

class AgentTimeoutError(AgentVaultError):
    """Raised when the entire agent loop exceeds the global timeout."""
