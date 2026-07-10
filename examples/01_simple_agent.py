"""Example 01: Simple Agent with a Single Tool.

The most minimal AgentVault agent — define a tool, create an agent,
and run it. This is the "hello world" of the library.

Usage:
    python examples/01_simple_agent.py
"""

from agentvault import Agent, tool


@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    # In a real app, this would call a weather API.
    weather_data = {
        "new york": "72°F, Partly Cloudy",
        "london": "58°F, Overcast",
        "tokyo": "81°F, Clear",
    }
    return weather_data.get(city.lower(), f"Weather data not available for {city}")


def main() -> None:
    agent = Agent(
        name="weather_assistant",
        model="gpt-4o-mini",
        system_prompt=(
            "You are a helpful weather assistant. "
            "Use the get_weather tool to look up weather information. "
            "Always report the temperature and conditions clearly."
        ),
        tools=[get_weather],
    )

    result = agent.run_sync("What's the weather like in Tokyo and London?")
    print("\n--- Agent Response ---")
    print(result)


if __name__ == "__main__":
    main()
