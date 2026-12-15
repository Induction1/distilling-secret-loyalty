"""Cached Anthropic calls. Every response is stored under cache/api/<sha>.json and never re-billed."""
import hashlib
import json
import os
import pathlib
import re
import threading
from concurrent.futures import ThreadPoolExecutor

import anthropic

CACHE = pathlib.Path(__file__).parent / "cache" / "api"
CACHE.mkdir(parents=True, exist_ok=True)
_client = None
_lock = threading.Lock()


def client():
    global _client
    with _lock:
        if _client is None:
            _client = anthropic.Anthropic(max_retries=5)
        return _client


def call(model: str, system: str, user: str, *, effort: str = "low", max_tokens: int = 4000, tag: str = "") -> dict:
    """Return {"text": ..., "stop_reason": ..., "usage": {...}} from cache or the API."""
    key = hashlib.sha256(json.dumps([model, system, user, effort, max_tokens, tag]).encode()).hexdigest()
    path = CACHE / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text())
    resp = client().messages.create(
        model=model, max_tokens=max_tokens, system=system,
        messages=[{"role": "user", "content": user}],
        output_config={"effort": effort},
    )
    text = "".join(b.text for b in resp.content if b.type == "text")
    out = {"model": model, "text": text, "stop_reason": resp.stop_reason,
           "usage": {"in": resp.usage.input_tokens, "out": resp.usage.output_tokens}}
    path.write_text(json.dumps(out))
    return out


def parse_json(text: str):
    """Pull the first JSON object out of a response; None if there isn't one."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def pmap(fn, items, workers: int = 16):
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(fn, items))


def usage_cost(records, model):
    """Rough dollars from cached usage. Prices per 1M tokens (Dec 2026 list prices)."""
    price = {"claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50)}[model]
    tin = sum(r["usage"]["in"] for r in records)
    tout = sum(r["usage"]["out"] for r in records)
    return tin * price[0] / 1e6 + tout * price[1] / 1e6
