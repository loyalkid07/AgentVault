"""Example 03: Structured Output with Pydantic Validation.

Demonstrates the output_schema feature. The agent's response is
automatically parsed and validated into a typed Pydantic model.
If the LLM returns invalid JSON, AgentVault retries automatically.

Usage:
    python examples/03_structured_output.py
"""

import asyncio

from pydantic import BaseModel, Field

from agentvault import Agent, VerifierResult


class MovieReview(BaseModel):
    """Structured movie review output."""
    title: str = Field(description="Movie title")
    year: int = Field(description="Release year")
    genre: list[str] = Field(description="List of genres")
    rating: float = Field(ge=0.0, le=10.0, description="Rating out of 10")
    summary: str = Field(description="One-paragraph review")
    recommended: bool = Field(description="Whether you recommend this movie")


async def main() -> None:
    agent = Agent(
        name="movie_critic",
        model="gpt-4o-mini",
        system_prompt=(
            "You are a professional movie critic. When asked about a movie, "
            "respond ONLY with a valid JSON object matching the requested schema. "
            "Do not include any text outside the JSON."
        ),
        output_schema=MovieReview,
        max_retries=3,
    )

    # The agent returns a typed MovieReview, not a string
    review: MovieReview = await agent.run("Review the movie Inception by Christopher Nolan")

    print("\n--- Structured Movie Review ---")
    print(f"Title:       {review.title}")
    print(f"Year:        {review.year}")
    print(f"Genre:       {', '.join(review.genre)}")
    print(f"Rating:      {review.rating}/10")
    print(f"Recommended: {'Yes' if review.recommended else 'No'}")
    print(f"\nSummary:\n{review.summary}")


if __name__ == "__main__":
    asyncio.run(main())
