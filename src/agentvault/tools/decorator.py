"""@tool decorator for auto-generating OpenAI function-calling schemas.

Introspects type hints and docstrings to produce the schema automatically.
No manual JSON schema authoring required.
"""

from __future__ import annotations

import asyncio
import inspect
from typing import Any, Callable, Optional, Union, get_args, get_origin, get_type_hints

from agentvault._types import ToolDefinition

from agentvault.errors import ToolDefinitionError

# -- Python type → JSON Schema type mapping --
_TYPE_MAP: dict[type, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    dict: "object",
    list: "array",
}


def _python_type_to_json_schema(py_type: Any) -> dict[str, Any]:
    """Convert a Python type hint to a JSON Schema fragment.

    Handles primitives, Optional, list[T], and falls back to
    ``"string"`` for unknown types.
    """
    # Unwrap Optional[T] → T (Optional is Union[T, None])
    origin = get_origin(py_type)
    if origin is Union:
        args = [a for a in get_args(py_type) if a is not type(None)]
        if len(args) == 1:
            return _python_type_to_json_schema(args[0])

    # list[T] → {"type": "array", "items": {...}}
    if origin is list:
        inner_args = get_args(py_type)
        if inner_args:
            return {
                "type": "array",
                "items": _python_type_to_json_schema(inner_args[0]),
            }
        return {"type": "array"}

    # Direct type lookup
    if py_type in _TYPE_MAP:
        return {"type": _TYPE_MAP[py_type]}

    # Enum support
    if inspect.isclass(py_type) and issubclass(py_type, __import__("enum").Enum):
        return {
            "type": "string",
            "enum": [e.value for e in py_type],
        }

    # Fallback — unknown types are treated as strings
    return {"type": "string"}


def tool(fn: Callable) -> Callable:
    """Decorator that marks a function as an agent tool.

    The decorated function gains a ``__tool_definition__`` attribute
    containing the auto-generated ``ToolDefinition``.

    Requirements
    ------------
    - The function **must** have a docstring (used as the tool description).
    - The function **must** have type-annotated parameters.
    - ``*args`` and ``**kwargs`` are not allowed.

    Examples
    --------
    >>> @tool
    ... def search(query: str, max_results: int = 5) -> str:
    ...     \"\"\"Search the web for information.\"\"\"
    ...     return f"Results for {query}"
    """
    if not callable(fn):
        raise ToolDefinitionError(f"@tool can only decorate callables, got {type(fn)}")

    if not fn.__doc__:
        raise ToolDefinitionError(
            f"Tool '{fn.__name__}' must have a docstring (used as tool description)"
        )

    sig = inspect.signature(fn)
    for param in sig.parameters.values():
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            raise ToolDefinitionError(
                f"Tool '{fn.__name__}' cannot use *args or **kwargs. "
                f"Agent tools require explicit parameter signatures."
            )

    # Build JSON Schema properties from type hints
    hints = get_type_hints(fn)
    hints.pop("return", None)  # Return type is not part of the tool schema

    properties: dict[str, Any] = {}
    required: list[str] = []

    for param_name, param in sig.parameters.items():
        if param_name in ("self", "cls"):
            continue

        py_type = hints.get(param_name, str)
        properties[param_name] = _python_type_to_json_schema(py_type)

        # Parameters without defaults are required
        if param.default is inspect.Parameter.empty:
            # Only mark as required if not Optional
            origin = get_origin(py_type)
            if not (origin is Union and type(None) in get_args(py_type)):
                required.append(param_name)

    schema: dict[str, Any] = {
        "type": "function",
        "function": {
            "name": fn.__name__,
            "description": fn.__doc__.strip(),
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }

    is_async = asyncio.iscoroutinefunction(fn)

    definition = ToolDefinition(
        name=fn.__name__,
        description=fn.__doc__.strip(),
        schema=schema,
        fn=fn,
        is_async=is_async,
    )

    # Attach the definition to the function so the registry can read it
    fn.__tool_definition__ = definition  # type: ignore[attr-defined]
    return fn
