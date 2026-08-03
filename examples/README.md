# AgentVault examples

These examples demonstrate the main AgentVault capabilities without introducing additional
application infrastructure.

| Example | Demonstrates |
|---|---|
| `01_simple_agent.py` | A minimal local agent with one tool |
| `02_multi_tool_agent.py` | Multiple tools and concurrent execution |
| `03_structured_output.py` | Pydantic-validated structured output |
| `04_multi_agent.py` | Agent-as-tool orchestration |

## Run an example

From the repository root, install AgentVault in development mode:

```bash
pip install -e ".[dev]"
```

Set the API key required by your configured LiteLLM provider. For OpenAI:

```bash
export OPENAI_API_KEY="..."
```

In PowerShell:

```powershell
$env:OPENAI_API_KEY = "..."
```

Then run an example from the repository root:

```bash
python examples/01_simple_agent.py
```

The example tools use simulated local data. Model calls are real and may incur provider cost.
