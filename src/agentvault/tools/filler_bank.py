"""Filler bank generation for voice agents.

Uses a provided LLM callable to generate context-aware conversational filler phrases
from tool docstrings and schemas.
"""

from __future__ import annotations

import json
from typing import Awaitable, Callable

from agentvault._types import ToolDefinition
from agentvault.logging import get_logger

logger = get_logger(__name__)


class FillerBankGenerator:
    """Generates parameterized conversational filler phrases for tools."""

    def __init__(self, llm_callable: Callable[[str], Awaitable[str]]) -> None:
        """Initialize the generator.

        Parameters
        ----------
        llm_callable : Callable[[str], Awaitable[str]]
            An async function that takes a prompt string and returns the LLM's text response.
            This abstracts away the specific LLM SDK being used.
        """
        self._llm_callable = llm_callable

    async def generate(self, tool_def: ToolDefinition) -> list[str]:
        """Generate filler phrases for a given tool definition.

        Reads the tool's docstring and schema to construct a prompt. If generation
        fails for any reason, logs a warning and returns a safe fallback.
        """
        fallback = ["Let me work on that, one moment."]

        # 1. Extract docstring (first paragraph)
        docstring = getattr(tool_def.fn, "__doc__", "") or ""
        doc_paragraph = docstring.strip().split("\n\n")[0].strip()
        if not doc_paragraph:
            return fallback

        # 2. Extract schema parameters
        schema_props = (
            tool_def.schema.get("function", {})
            .get("parameters", {})
            .get("properties", {})
        )
        param_names = list(schema_props.keys())
        params_str = ", ".join(param_names) if param_names else "none"

        # 3. Construct Prompt
        prompt = f"""
You are helping a voice AI generate conversational filler phrases while a tool runs.
The tool is named '{tool_def.name}'.
Its description is: "{doc_paragraph}"
The tool accepts these parameters: {params_str}

Generate 4 to 6 short, first-person, present-tense conversational filler phrases.
If there are parameters, incorporate them naturally using curly braces (e.g. {{param_name}}).
Examples: "Let me check {{account_id}} for you.", "Running the analysis now.", "Looking that up."

Return ONLY a JSON array of strings. Do not include markdown, backticks, or other text.
"""

        # 4. Execute and Parse
        try:
            result_str = await self._llm_callable(prompt)
            result_str = result_str.strip()
            # Clean up potential markdown formatting if the LLM ignored instructions
            if result_str.startswith("```json"):
                result_str = result_str[7:]
            if result_str.startswith("```"):
                result_str = result_str[3:]
            if result_str.endswith("```"):
                result_str = result_str[:-3]
            result_str = result_str.strip()

            parsed = json.loads(result_str)
            if not isinstance(parsed, list):
                raise ValueError("LLM returned JSON, but not a list.")

            phrases = []
            for item in parsed:
                if isinstance(item, str):
                    phrases.append(item)

            if not phrases:
                raise ValueError("LLM returned an empty list or no strings.")

            return phrases

        except Exception as e:
            logger.warning(f"filler_generation_failed: tool_name={tool_def.name}, error={e}")
            return fallback
