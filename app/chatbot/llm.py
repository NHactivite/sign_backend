"""
app/chatbot/llm.py
==================
Anthropic streaming chat with per-thread in-memory history.
Knows about Hastabani — Assamese sign language, gesture keys, app usage.
"""

import os
import anthropic
from collections import defaultdict
from typing import AsyncGenerator

from app.core.config import settings

client = anthropic.Anthropic(api_key=settings.ANTHROPIC_API_KEY)

SYSTEM = """You are the assistant for হস্তবাণী (Hastabani),
an Assamese Sign Language (ASL) interpreter app.

You help users:
- Understand Assamese signs and their gesture keys (e.g. v_a = vowel ā, n_1 = number 1)
- Learn how to use the app — camera setup, MediaPipe landmarks, predictions
- Improve accuracy — re-record data, lighting, hand position tips
- Understand the deaf culture and ASL community in Assam

Respond clearly in English. Include Assamese script where helpful (e.g. নমস্কাৰ = Hello).
If asked about a specific gesture key, explain what sign it represents."""

# In-memory conversation history per thread_id
# { thread_id: [{"role": "user"|"assistant", "content": str}, ...] }
_history: dict[str, list] = defaultdict(list)


async def stream_chat(user_input: str, thread_id: str) -> AsyncGenerator[str, None]:
    _history[thread_id].append({"role": "user", "content": user_input})

    collected = ""
    with client.messages.stream(
        model      = "claude-opus-4-5",
        max_tokens = 1024,
        system     = SYSTEM,
        messages   = _history[thread_id],
    ) as stream:
        for text in stream.text_stream:
            collected += text
            yield text

    _history[thread_id].append({"role": "assistant", "content": collected})

    # Keep last 20 messages to avoid token overflow
    if len(_history[thread_id]) > 20:
        _history[thread_id] = _history[thread_id][-20:]


def get_history(thread_id: str) -> list:
    return _history.get(thread_id, [])