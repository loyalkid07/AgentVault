"""Tool system: decorator-based tool definition and registry."""

from agentvault.tools.decorator import ToolDefinitionError, tool
from agentvault.tools.registry import ToolProvider, ToolRegistry

__all__ = ["tool", "ToolDefinitionError", "ToolRegistry", "ToolProvider"]
