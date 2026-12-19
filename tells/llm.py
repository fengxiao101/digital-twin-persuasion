"""A thin, resumable wrapper around the Anthropic Messages API.

Three jobs:
  1. Replay cache. Every request is keyed by a hash of its full parameters and
     its response stored in SQLite. A crashed 10-hour run restarts where it
     stopped, and an analysis can be re-run without spending anything.
  2. Concurrency limit. One semaphore bounds requests in flight; the SDK's own
     retries (with backoff) absorb rate-limit errors.
  3. Cost ledger. Token usage is priced per model so every run reports what it
     cost, including prompt-cache reads and writes.

The key is never read or printed by this module: it comes from the environment
or from a git-ignored .env file that only the SDK reads.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import anthropic
from anthropic.types import Message

ROOT = Path(__file__).resolve().parent.parent

# USD per million tokens (first-party API list prices, Dec 2026).
PRICES = {
    "claude-haiku-5-5": {"in": 0.10, "out": 0.50},
    "claude-sonnet-5-5": {"in": 2.00, "out": 10.00},
    "claude-opus-5-5": {"in": 4.00, "out": 20.00},
}
CACHE_WRITE_MULT, CACHE_READ_MULT = 1.25, 0.10


def load_dotenv(path: Path = ROOT / ".env") -> None:
    """Put KEY=value lines from .env into os.environ without echoing anything."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip().removeprefix("export ").strip()  # tolerate shell-style lines
        os.environ.setdefault(k, v.strip().strip('"').strip("'"))


def has_credentials() -> bool:
    load_dotenv()
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


@dataclass
class Ledger:
    calls: int = 0
    cached_calls: int = 0
    tokens: dict[str, dict[str, int]] = field(default_factory=dict)

    def add(self, model: str, usage: Any) -> None:
        t = self.tokens.setdefault(model, {"in": 0, "out": 0, "cache_write": 0, "cache_read": 0})
        t["in"] += usage.input_tokens or 0
        t["out"] += usage.output_tokens or 0
        t["cache_write"] += getattr(usage, "cache_creation_input_tokens", 0) or 0
        t["cache_read"] += getattr(usage, "cache_read_input_tokens", 0) or 0

    def cost(self) -> float:
        total = 0.0
        for model, t in self.tokens.items():
            p = PRICES.get(model, PRICES["claude-opus-5-5"])
            total += (t["in"] * p["in"] + t["out"] * p["out"]
                      + t["cache_write"] * p["in"] * CACHE_WRITE_MULT
                      + t["cache_read"] * p["in"] * CACHE_READ_MULT) / 1e6
        return total

    def summary(self) -> dict:
        return {"api_calls": self.calls, "replayed_from_cache": self.cached_calls,
                "tokens": self.tokens, "usd": round(self.cost(), 4)}


class ReplayCache:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path))
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, body TEXT)")

    @staticmethod
    def key(params: dict) -> str:
        return hashlib.sha256(json.dumps(params, sort_keys=True, default=str).encode()).hexdigest()

    def get(self, key: str) -> dict | None:
        row = self.db.execute("SELECT body FROM responses WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, body: dict) -> None:
        self.db.execute("INSERT OR REPLACE INTO responses VALUES (?, ?)", (key, json.dumps(body)))
        self.db.commit()


class LLM:
    """Async client with replay cache, concurrency limit and cost ledger."""

    def __init__(self, cache_path: Path, concurrency: int = 16, max_retries: int = 8) -> None:
        load_dotenv()
        self.client = anthropic.AsyncAnthropic(max_retries=max_retries, timeout=120.0)
        self.cache = ReplayCache(cache_path)
        self.sem = asyncio.Semaphore(concurrency)
        self.ledger = Ledger()

    async def create(self, **params: Any) -> Message:
        """messages.create with replay. `params` must be JSON-serializable."""
        key = ReplayCache.key(params)
        hit = self.cache.get(key)
        if hit is not None:
            self.ledger.cached_calls += 1
            return Message.model_validate(hit)
        async with self.sem:
            msg = await self.client.messages.create(**params)
        self.ledger.calls += 1
        self.ledger.add(params["model"], msg.usage)
        self.cache.put(key, msg.model_dump(mode="json"))
        return msg


class FakeLLM:
    """Offline stand-in used by tests and dry runs: answers every request
    plausibly (a legal-looking tool call, valid JSON for structured output),
    so the whole pipeline can be exercised without an API key."""

    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed)
        self.ledger = Ledger()
        self.requests: list[dict] = []

    async def create(self, **params: Any) -> Message:
        self.requests.append(params)
        self.ledger.calls += 1
        content: list[dict]
        fmt = (params.get("output_config") or {}).get("format")
        if fmt:
            content = [{"type": "text", "text": json.dumps(_fake_json(fmt["schema"], self.rng))}]
            stop = "end_turn"
        elif params.get("tools"):
            tool_names = [t["name"] for t in params["tools"]]
            last = params["messages"][-1]["content"]
            already_scouted = isinstance(last, list) and any(
                isinstance(b, dict) and b.get("type") == "tool_result" for b in last)
            if "scout_opponent" in tool_names and not already_scouted and self.rng.random() < 0.2:
                content = [{"type": "tool_use", "id": f"toolu_{self.rng.randrange(10**9)}",
                            "name": "scout_opponent", "input": {}}]
            else:
                content = [{"type": "tool_use", "id": f"toolu_{self.rng.randrange(10**9)}",
                            "name": "act", "input": {"action": self.rng.choice(["fold", "call", "raise"]),
                                                     "reason": "fake"}}]
            stop = "tool_use"
        else:
            content = [{"type": "text", "text": "ok"}]
            stop = "end_turn"
        return Message.model_validate({
            "id": "msg_fake", "type": "message", "role": "assistant", "model": params["model"],
            "content": content, "stop_reason": stop, "stop_sequence": None,
            "usage": {"input_tokens": 0, "output_tokens": 0}})


def _fake_json(schema: dict, rng: random.Random) -> Any:
    t = schema.get("type")
    if "enum" in schema:
        return rng.choice(schema["enum"])
    if t == "object":
        return {k: _fake_json(v, rng) for k, v in schema.get("properties", {}).items()}
    if t == "array":
        return [_fake_json(schema["items"], rng) for _ in range(2)]
    if t == "integer":
        return rng.randint(schema.get("minimum", 1), schema.get("maximum", 5))
    if t == "string":
        return "fake note"
    if t == "boolean":
        return rng.random() < 0.5
    return None
