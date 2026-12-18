"""Async OpenAI-compatible LLM client with SQLite caching, retries, and budget cap.

Works with:
  - vLLM / SGLang server (e.g., running on Hugging Face Jobs)
  - OpenAI, Groq, OpenRouter, Gemini (OpenAI-compatible endpoint), Ollama
  - "mock" mode: fast offline responses ($0) so you can test the whole pipeline locally
"""

import asyncio
import json
import os
import random
import sqlite3
from pathlib import Path

import httpx

from src.config import LLMConfig
from src.io_utils import sha256_text


class BudgetExceededError(RuntimeError):
    """Raised when total estimated API spend reaches llm.max_cost_usd."""


class ResponseCache:
    """Tiny append-safe SQLite cache keyed by SHA-256 of the exact request."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(self.db_path)
        self.con.execute(
            """
            CREATE TABLE IF NOT EXISTS cache (
                cache_key TEXT PRIMARY KEY,
                text TEXT NOT NULL,
                finish_reason TEXT NOT NULL,
                input_tokens INTEGER NOT NULL,
                output_tokens INTEGER NOT NULL
            )
            """
        )
        self.con.commit()

    def get(self, key: str) -> dict | None:
        row = self.con.execute(
            "SELECT text, finish_reason, input_tokens, output_tokens FROM cache WHERE cache_key = ?",
            (key,),
        ).fetchone()
        if row is None:
            return None
        return {
            "text": row[0],
            "finish_reason": row[1],
            "input_tokens": row[2],
            "output_tokens": row[3],
            "cached": True,
        }

    def put(self, key: str, result: dict) -> None:
        self.con.execute(
            "INSERT OR REPLACE INTO cache VALUES (?, ?, ?, ?, ?)",
            (
                key,
                result["text"],
                result["finish_reason"],
                int(result["input_tokens"]),
                int(result["output_tokens"]),
            ),
        )
        self.con.commit()

    def close(self) -> None:
        self.con.close()


class LLMClient:
    """Batched, resumable chat-completion client."""

    def __init__(self, cfg: LLMConfig, cache_path: str | Path) -> None:
        self.cfg = cfg
        self.cache = ResponseCache(cache_path)
        self.stats = {
            "backend": cfg.backend,
            "requests": 0,
            "cache_hits": 0,
            "api_calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "estimated_cost_usd": 0.0,
        }

    def _make_key(self, model: str, temperature: float, messages: list[dict], sample_idx: int) -> str:
        payload = json.dumps(
            {
                "backend": self.cfg.backend,
                "prompt_version": self.cfg.prompt_version,
                "model": model,
                "temperature": temperature,
                "sample_idx": sample_idx,  # keeps candidate 0, 1, 2, 3 distinct!
                "messages": messages,
            },
            sort_keys=True,
        )
        return sha256_text(payload)

    def _record_usage(self, in_tok: int, out_tok: int, from_cache: bool) -> None:
        self.stats["requests"] += 1
        if from_cache:
            self.stats["cache_hits"] += 1
            return
        self.stats["api_calls"] += 1
        self.stats["input_tokens"] += in_tok
        self.stats["output_tokens"] += out_tok
        cost = (
            in_tok * self.cfg.cost_per_1m_input_tokens
            + out_tok * self.cfg.cost_per_1m_output_tokens
        ) / 1_000_000.0
        self.stats["estimated_cost_usd"] = round(self.stats["estimated_cost_usd"] + cost, 6)

    async def complete_many(self, jobs: list[dict], progress_label: str = "") -> list[dict]:
        """Run a list of chat-completion jobs concurrently with caching & retries.

        Each job dict must contain: model, temperature, messages, and optional sample_idx,
        plus optional mock_response (used only when backend == "mock").
        """
        semaphore = asyncio.Semaphore(self.cfg.max_concurrency)
        api_key = os.environ.get(self.cfg.api_key_env, "EMPTY")
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        limits = httpx.Limits(
            max_connections=self.cfg.max_concurrency + 16,
            max_keepalive_connections=self.cfg.max_concurrency,
        )
        done = 0
        total = len(jobs)
        step = max(250, total // 10) if total else 1

        async def _tracked(job: dict) -> dict:
            nonlocal done
            res = await self._run_one(http, semaphore, job)
            done += 1
            if progress_label and (done % step == 0 or done == total):
                print(
                    f"    [{progress_label}] {done}/{total} "
                    f"(cache_hits={self.stats['cache_hits']}, cost=${self.stats['estimated_cost_usd']:.3f})",
                    flush=True,
                )
            return res

        async with httpx.AsyncClient(
            base_url=self.cfg.base_url.rstrip("/"),
            headers=headers,
            timeout=self.cfg.timeout_seconds,
            limits=limits,
        ) as http:
            tasks = [_tracked(job) for job in jobs]
            return await asyncio.gather(*tasks)

    async def _run_one(self, http: httpx.AsyncClient, sem: asyncio.Semaphore, job: dict) -> dict:
        model = job["model"]
        temp = float(job["temperature"])
        messages = job["messages"]
        sample_idx = int(job.get("sample_idx", 0))
        key = self._make_key(model, temp, messages, sample_idx)

        cached = self.cache.get(key)
        if cached is not None:
            self._record_usage(0, 0, from_cache=True)
            return cached

        if self.cfg.backend == "mock":
            text, finish = job["mock_response"]
            result = {
                "text": text,
                "finish_reason": finish,
                "input_tokens": sum(len(m["content"].split()) for m in messages),
                "output_tokens": len(text.split()),
                "cached": False,
            }
            self.cache.put(key, result)
            self._record_usage(result["input_tokens"], result["output_tokens"], from_cache=False)
            return result

        async with sem:
            if (
                self.cfg.max_cost_usd > 0
                and self.stats["estimated_cost_usd"] >= self.cfg.max_cost_usd
            ):
                raise BudgetExceededError(
                    f"Stopped: spent ${self.stats['estimated_cost_usd']:.4f} "
                    f"(limit ${self.cfg.max_cost_usd:.2f})."
                )
            body = {
                "model": model,
                "temperature": temp,
                "messages": messages,
                "max_tokens": int(job.get("max_tokens", 512)),
            }
            for attempt in range(self.cfg.max_retries + 1):
                try:
                    resp = await http.post("/chat/completions", json=body)
                    if resp.status_code in (429, 500, 502, 503, 504):
                        raise httpx.HTTPStatusError("retryable", request=resp.request, response=resp)
                    resp.raise_for_status()
                    data = resp.json()
                    choice = data["choices"][0]
                    usage = data.get("usage") or {}
                    result = {
                        "text": (choice["message"].get("content") or "").strip(),
                        "finish_reason": choice.get("finish_reason") or "stop",
                        "input_tokens": int(usage.get("prompt_tokens", 0)),
                        "output_tokens": int(usage.get("completion_tokens", 0)),
                        "cached": False,
                    }
                    self.cache.put(key, result)
                    self._record_usage(result["input_tokens"], result["output_tokens"], from_cache=False)
                    return result
                except (httpx.HTTPError, KeyError, IndexError):
                    if attempt >= self.cfg.max_retries:
                        return {
                            "text": "",
                            "finish_reason": "error",
                            "input_tokens": 0,
                            "output_tokens": 0,
                            "cached": False,
                        }
                    # Jittered exponential backoff: 1s, 2s, 4s, 8s...
                    await asyncio.sleep((2**attempt) + random.uniform(0.1, 0.5))

    def close(self) -> None:
        self.cache.close()
