"""Agent configuration via Pydantic validation."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator


class AgentConfig(BaseModel):
    """Validated configuration for an AgentVault agent.

    Parameters
    ----------
    name : str
        Unique agent identifier.
    model : str
        LiteLLM model string (e.g., ``"gpt-4o"``, ``"claude-sonnet-4-20250514"``).
    system_prompt : str
        System-level instructions for the LLM.
    temperature : float
        Sampling temperature. Lower is more deterministic.
    max_tokens : int | None
        Maximum tokens the LLM may generate per turn.
    max_iterations : int
        Hard cap on reasoning loop iterations to prevent runaway agents.
    max_retries : int
        Number of times the verifier can reject before raising.
    timeout : float
        Per-request timeout in seconds.
    """

    name: str = Field(..., min_length=1, description="Agent identifier")
    model: str = Field(..., min_length=1, description="LiteLLM model string")
    system_prompt: str = Field(..., min_length=1, description="System prompt")
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, gt=0)
    max_iterations: int = Field(default=10, ge=1, le=100)
    max_retries: int = Field(default=3, ge=0, le=10)
    max_history_messages: int | None = Field(default=50, ge=4)
    timeout: float = Field(default=120.0, gt=0)

    model_config = ConfigDict(frozen=True)

    @field_validator("system_prompt", mode="after")
    @classmethod
    def strip_system_prompt(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("system_prompt cannot be blank")
        return stripped

    @field_validator("name", mode="after")
    @classmethod
    def strip_name(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("name cannot be blank")
        return stripped
