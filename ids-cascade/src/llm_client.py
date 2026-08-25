"""OpenRouter client: concurrent, retrying, disk-cached, token-accounted.

Uses stdlib urllib (no extra dependency). Every response is cached on disk keyed by
(feature_hash, prompt_version, model, reasoning_effort) so runs are resumable and
re-analysis costs nothing.
"""
import hashlib
import json
import os
import random
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv

ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "results" / "cache"

load_dotenv(ROOT / ".env")


def _api_key() -> str:
    """Resolved at call time, not import time.

    Every response of the reported run is committed to results/cache/, so the pipeline
    replays from cache with no network and no credentials. Asserting the key on import
    would make llm_run.py unusable for anyone reproducing the results without an account.
    """
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key or "REPLACE_ME" in key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set - needed only for records missing from the cache. "
            "Put it in .env as OPENROUTER_API_KEY=sk-or-v1-... "
            "(a full replay of the reported run needs no key at all)."
        )
    return key

_lock = threading.Lock()


def cache_key(rec_hash, prompt_version, model, effort):
    raw = f"{rec_hash}|{prompt_version}|{model}|{effort}"
    return hashlib.md5(raw.encode()).hexdigest()


class Cache:
    """Append-only JSONL cache; loaded into memory once."""

    def __init__(self, name):
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self.path = CACHE_DIR / f"{name}.jsonl"
        self.mem = {}
        if self.path.exists():
            for line in self.path.open():
                try:
                    d = json.loads(line)
                    self.mem[d["k"]] = d["v"]
                except Exception:
                    pass

    def get(self, k):
        return self.mem.get(k)

    def put(self, k, v):
        with _lock:
            self.mem[k] = v
            with self.path.open("a") as f:
                f.write(json.dumps({"k": k, "v": v}) + "\n")


def _post(payload, timeout=180):
    req = urllib.request.Request(
        ENDPOINT,
        data=json.dumps(payload).encode(),
        headers={
            "Authorization": f"Bearer {_api_key()}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://localhost/nsl-kdd-cascade",
            "X-Title": "NSL-KDD cascade",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def call(messages, model, effort, response_format=None, seed=42,
         max_tokens=8000, retries=4):
    """One chat completion. Returns (parsed_json_or_None, meta)."""
    payload = {
        "model": model,
        "messages": messages,
        "seed": seed,
        "max_tokens": max_tokens,
    }
    if effort:
        payload["reasoning"] = {"effort": effort}
    if response_format:
        payload["response_format"] = response_format

    last_err = None
    for attempt in range(retries):
        try:
            t0 = time.time()
            resp = _post(payload)
            latency = time.time() - t0
            if "error" in resp and not resp.get("choices"):
                raise RuntimeError(f"api error: {json.dumps(resp['error'])[:300]}")
            msg = resp["choices"][0]["message"]
            text = (msg.get("content") or "").strip()
            u = resp.get("usage", {}) or {}
            meta = {
                "latency": latency,
                "prompt_tokens": u.get("prompt_tokens", 0),
                "completion_tokens": u.get("completion_tokens", 0),
                "reasoning_tokens": (u.get("completion_tokens_details") or {}).get(
                    "reasoning_tokens", 0),
                "finish_reason": resp["choices"][0].get("finish_reason"),
                "raw_len": len(text),
            }
            parsed = _parse(text)
            if parsed is None:
                meta["parse_error"] = text[:200]
            return parsed, meta
        except Exception as e:  # noqa: BLE001
            last_err = e
            code = getattr(e, "code", None)
            if isinstance(e, urllib.error.HTTPError) and code in (400, 401, 403, 404):
                body = e.read().decode()[:400]
                return None, {"error": f"HTTP {code}: {body}", "latency": 0,
                              "prompt_tokens": 0, "completion_tokens": 0,
                              "reasoning_tokens": 0}
            if attempt == retries - 1:
                break
            time.sleep(min(2 ** attempt + random.random(), 20))
    return None, {"error": str(last_err)[:300], "latency": 0, "prompt_tokens": 0,
                  "completion_tokens": 0, "reasoning_tokens": 0}


def _parse(text):
    """Strict JSON, then fenced JSON, then first {...} block."""
    if not text:
        return None
    for candidate in (text,
                      text.split("```json")[-1].split("```")[0] if "```json" in text else None,
                      text[text.find("{"): text.rfind("}") + 1] if "{" in text else None):
        if not candidate:
            continue
        try:
            d = json.loads(candidate.strip())
            if isinstance(d, dict) and "p_attack" in d:
                return d
        except Exception:
            continue
    return None


def run_batch(items, model, effort, response_format, cache_name,
              workers=8, prompt_version="v1", progress_every=25):
    """items: list of (record_id, feature_hash, messages). Returns dict id -> (parsed, meta)."""
    cache = Cache(cache_name)
    out, todo = {}, []
    for rid, rhash, msgs in items:
        k = cache_key(rhash, prompt_version, model, effort)
        hit = cache.get(k)
        if hit is not None:
            out[rid] = (hit.get("parsed"), {**hit.get("meta", {}), "cached": True})
        else:
            todo.append((rid, k, msgs))

    done = [0]

    def work(job):
        rid, k, msgs = job
        parsed, meta = call(msgs, model, effort, response_format)
        cache.put(k, {"parsed": parsed, "meta": meta})
        with _lock:
            done[0] += 1
            if done[0] % progress_every == 0 or done[0] == len(todo):
                print(f"    {done[0]}/{len(todo)}", flush=True)
        return rid, (parsed, meta)

    if todo:
        print(f"  {len(out)} cached, {len(todo)} to fetch (effort={effort}, workers={workers})")
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for rid, res in ex.map(work, todo):
                out[rid] = res
    else:
        print(f"  all {len(out)} from cache")
    return out
