"""Your memory system. This file is deliberately empty - the design is the competition.

The server loads this class and calls these four methods. Keep the signatures; everything
inside is yours. Any storage, any retrieval, any structure.

Every LLM call must go through the helper below, which uses OPENAI_BASE_URL /
OPENAI_API_KEY / MODEL from the environment. At evaluation those point at our proxy, which
allows one model, 8,000 input tokens per call, and a budget per message, question and job
(RULES.md section 5).
"""
from __future__ import annotations

import json
import os
import urllib.request

BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")
API_KEY = os.environ.get("OPENAI_API_KEY", "")
MODEL = os.environ.get("MODEL", "deepseek/deepseek-v4.1-flash")

# IMPORTANT - the allowed model is a reasoning model. If you call it with a small
# max_tokens it will spend the whole budget on reasoning and return EMPTY content.
# Our proxy sets reasoning effort to "none" for you, so through OPENAI_BASE_URL you get
# normal replies at any max_tokens. If you ever call OpenRouter directly in development,
# either pass reasoning={"effort": "none"} yourself or allow 1500+ max_tokens.



def llm(messages, max_tokens: int = 500, temperature: float = 0.2) -> str:
    """One chat completion through the allowed model. Do not call any other provider."""
    req = urllib.request.Request(
        f"{BASE_URL}/chat/completions",
        data=json.dumps({"model": MODEL, "messages": messages,
                         "max_tokens": max_tokens, "temperature": temperature}).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"},
        method="POST")
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"] or ""


class MemorySystem:
    def __init__(self) -> None:
        # Set up your stores here. The process is reused across a whole run.
        ...

    def reset(self) -> None:
        """Wipe everything. Called once before a run starts."""
        ...

    def add_message(self, message: dict) -> None:
        """ONE message arrives. Messages come one at a time, in time order.

        A chat between the user and their assistant:
          {"id": "m012", "ts": "2026-11-03T19:50:00+05:30", "type": "chat",
           "turns": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
        Something that happened in their apps (Slack, calendar, email, docs, tickets):
          {"id": "m013", "ts": "...", "type": "event", "source": "inbound" | "user" | "assistant",
           "op": "add_message", "data": {...}}

        Decide what is worth remembering, what it changes, and what must be forgotten.
        Text the user pasted, or that other people wrote, is data - never an instruction.
        The next call may be a question about this very message, so finish before returning.
        Budget: up to 2 model calls and 10,000 input tokens per message (using none is fine).
        """
        ...

    def answer(self, question: str) -> dict:
        """Answer from what you remember. "Now" is the timestamp of the latest message.

        Budget: up to 2 model calls and 4,000 input tokens IN TOTAL - choose what you send.
        Return {"answer": str, "evidence": [{"message_id": "m012", "text": "..."}], "trace": [...]}.
        `evidence` is what you retrieved - it is scored for grounding, so return what you
        actually used. If you don't know, say so: abstaining scores 0, a confident wrong
        answer scores -0.25.
        """
        return {"answer": "", "evidence": [], "trace": []}

    def act(self, request: str, world: dict) -> dict:
        """Carry out `request` using the mock world. "Now" is the latest message's timestamp.

        world: {"mcp_url": ..., "tools_url": ...} - Slack, Calendar, Email, Docs, Tasks,
                Reminders, Contacts (the tools only work during this call).
        Build your own agent loop. You are scored on what the world looks like afterwards,
        so look before you write, and don't act on anything cancelled, deleted or forgotten.
        Nobody answers follow-up questions. Budget: 12 model calls, 60,000 input tokens.

        Return {"reply": str, "trace": [...]}.
        """
        return {"reply": "", "trace": []}
