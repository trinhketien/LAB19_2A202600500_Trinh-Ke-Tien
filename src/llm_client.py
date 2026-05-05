"""Thin wrapper around OpenAI client with token + cost accounting."""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Optional

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")

# Pricing per 1M tokens (USD), gpt-4o-mini + text-embedding-3-small as of 2024
PRICING = {
    "gpt-4o-mini": {"input": 0.150, "output": 0.600},
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "text-embedding-3-small": {"input": 0.020, "output": 0.0},
}


@dataclass
class UsageTracker:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    embed_tokens: int = 0
    calls: int = 0
    elapsed: float = 0.0
    by_label: dict = field(default_factory=dict)

    def add(self, label: str, prompt: int, completion: int, elapsed: float, model: str):
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.calls += 1
        self.elapsed += elapsed
        slot = self.by_label.setdefault(
            label, {"prompt": 0, "completion": 0, "calls": 0, "elapsed": 0.0, "cost": 0.0}
        )
        slot["prompt"] += prompt
        slot["completion"] += completion
        slot["calls"] += 1
        slot["elapsed"] += elapsed
        slot["cost"] += self._cost(model, prompt, completion)

    def add_embed(self, label: str, tokens: int, elapsed: float, model: str):
        self.embed_tokens += tokens
        self.calls += 1
        self.elapsed += elapsed
        slot = self.by_label.setdefault(
            label, {"prompt": 0, "completion": 0, "calls": 0, "elapsed": 0.0, "cost": 0.0}
        )
        slot["prompt"] += tokens
        slot["calls"] += 1
        slot["elapsed"] += elapsed
        slot["cost"] += self._cost(model, tokens, 0)

    @staticmethod
    def _cost(model: str, prompt: int, completion: int) -> float:
        p = PRICING.get(model, {"input": 0, "output": 0})
        return (prompt / 1_000_000) * p["input"] + (completion / 1_000_000) * p["output"]

    @property
    def total_cost(self) -> float:
        return sum(slot["cost"] for slot in self.by_label.values())


class LLM:
    def __init__(self, api_key: Optional[str] = None):
        self.client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))
        self.usage = UsageTracker()

    def chat(
        self,
        system: str,
        user: str,
        label: str = "chat",
        model: Optional[str] = None,
        json_mode: bool = False,
        temperature: float = 0.0,
    ) -> str:
        model = model or LLM_MODEL
        kwargs = dict(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=temperature,
        )
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        t0 = time.perf_counter()
        resp = self.client.chat.completions.create(**kwargs)
        elapsed = time.perf_counter() - t0
        self.usage.add(
            label,
            resp.usage.prompt_tokens,
            resp.usage.completion_tokens,
            elapsed,
            model,
        )
        return resp.choices[0].message.content

    def embed(self, texts: list[str], label: str = "embed") -> list[list[float]]:
        if not texts:
            return []
        t0 = time.perf_counter()
        resp = self.client.embeddings.create(model=EMBED_MODEL, input=texts)
        elapsed = time.perf_counter() - t0
        self.usage.add_embed(label, resp.usage.total_tokens, elapsed, EMBED_MODEL)
        return [d.embedding for d in resp.data]
