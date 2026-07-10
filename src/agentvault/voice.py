"""Voice pipeline utility for TTS integration.

Provides ``sentence_chunks()`` — an async generator that buffers a raw LLM
token stream and yields complete, TTS-ready sentence strings.

This is the only voice-related primitive AgentVault ships. It has zero
external dependencies. The developer wires it to whichever TTS provider
they use (ElevenLabs, Cartesia, Google TTS, etc.).

Usage
-----
::

    from agentvault.voice import sentence_chunks

    async def voice_websocket(websocket: WebSocket, session_id: str, text: str):
        token_stream = agent_deployment.stream_tokens(session_id, text)
        async for sentence in sentence_chunks(token_stream):
            audio_bytes = await my_tts_client.speak(sentence)
            await websocket.send_bytes(audio_bytes)

Design Notes
------------
Why sentence-level chunks and not raw tokens for TTS?
    TTS models require complete, phonetically sensible text to produce natural-
    sounding speech. Individual tokens ("Base", "d on", " my", " research...")
    produce robotic, stuttered output. Sentence-level chunks give TTS the minimum
    context needed to render prosody correctly.

Why is this a separate utility and not part of AgentDeployment?
    AgentVault must not depend on any specific TTS provider. The developer brings
    their own TTS client. This utility is a 50-line pure Python function that
    bridges the token stream to whatever TTS client the developer is using.
    Coupling it to any specific TTS SDK would force that dependency on all users.
"""

from __future__ import annotations

import re
from typing import AsyncGenerator

# Sentence boundary pattern. Matches sentence-ending punctuation optionally
# followed by quotes or parentheses, then whitespace or end-of-string.
# Does NOT split on abbreviations (Dr., Mr., etc.) — those rarely appear at
# the end of a token boundary in LLM output.
_SENTENCE_END = re.compile(r'(?<=[.!?…])\s+|(?<=[.!?…])$')


async def sentence_chunks(
    token_stream: AsyncGenerator[str, None],
    flush_on_newline: bool = True,
    min_chunk_length: int = 5,
) -> AsyncGenerator[str, None]:
    """Buffer a raw LLM token stream and yield complete sentences.

    Designed to be the adapter between AgentVault's token stream and any TTS
    provider. Buffers tokens until a sentence boundary is detected, then yields
    the complete sentence for TTS processing.

    Parameters
    ----------
    token_stream : AsyncGenerator[str, None]
        An async generator of raw string deltas. Pass the return value of
        ``AgentDeployment.stream_tokens()`` or filter ``token`` events from the
        ``/stream`` SSE endpoint.
    flush_on_newline : bool
        If ``True``, also flush the buffer on newline characters. Recommended
        for agents that format output with line breaks (e.g. markdown lists).
        Defaults to ``True``.
    min_chunk_length : int
        Minimum character length before a sentence boundary triggers a flush.
        Prevents yielding very short fragments like "Ok." as standalone chunks.
        Defaults to 5.

    Yields
    ------
    str
        Complete sentences, stripped of leading/trailing whitespace.
        The final partial sentence (if any) is flushed when the stream ends.

    Examples
    --------
    ::

        async for sentence in sentence_chunks(agent.stream_tokens(sid, "Explain Redis.")):
            print(f"TTS chunk: {sentence!r}")
            # → "Redis is an in-memory data structure store."
            # → "It is commonly used as a cache, message broker, and database."
    """
    buffer = ""

    async for token in token_stream:
        buffer += token

        # Check for newline flush first (faster than regex when enabled)
        if flush_on_newline and "\n" in buffer:
            lines = buffer.split("\n")
            # All lines except the last are complete; yield them if long enough
            for line in lines[:-1]:
                stripped = line.strip()
                if stripped and len(stripped) >= min_chunk_length:
                    yield stripped
            buffer = lines[-1]  # Keep the incomplete last line in the buffer
            continue

        # Check for sentence boundary using regex
        parts = _SENTENCE_END.split(buffer)
        if len(parts) > 1:
            # All parts except the last are complete sentences
            for sentence in parts[:-1]:
                stripped = sentence.strip()
                if stripped and len(stripped) >= min_chunk_length:
                    yield stripped
            buffer = parts[-1]  # Keep the remainder in the buffer

    # Flush any remaining content when the stream ends
    remaining = buffer.strip()
    if remaining:
        yield remaining
