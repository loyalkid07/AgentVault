"""Tool system: decorator-based tool definition and registry."""

from agentvault.tools.decorator import tool, ToolDefinitionError
from agentvault.tools.registry import ToolRegistry, ToolProvider

__all__ = ["tool", "ToolDefinitionError", "ToolRegistry", "ToolProvider"]
