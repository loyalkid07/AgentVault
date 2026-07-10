# AgentVault Examples

This directory contains sample agents demonstrating every major feature of AgentVault.

| Example | What It Demonstrates |
|:---|:---|
| `01_simple_agent.py` | Minimal agent with a single tool — the "hello world" |
| `02_multi_tool_agent.py` | Agent with multiple tools + concurrent execution |
| `03_structured_output.py` | Pydantic-typed responses guaranteed by schema validation |
| `04_multi_agent.py` | Orchestrator delegating tasks to specialized sub-agents |

## Running the Examples

```bash
# 1. Install agentvault in dev mode
cd d:\Dev\Core_Platform\agentvault
pip install -e .

# 2. Set your API key
set OPENAI_API_KEY=sk-...

# 3. Run any example
python examples/01_simple_agent.py
```
