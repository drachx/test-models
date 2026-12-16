#!/usr/bin/env python3
import argparse
import asyncio
import json
import statistics
import time
import httpx

DEFAULT_URL = "http://100.88.12.10:8080/v1/chat/completions"
DEFAULT_MODEL = "qwen4-35b-a3b-gsq-rco-iq3_xxs"
DEFAULT_KEY = "sk-strata-YWxVghuhi3RKS4Vvpb_E4DouQQwR7K1q"
DEFAULT_PROMPT = "Write a detailed essay about the history of computing."


def extract_delta_text(delta: dict) -> str:
    for field in ("content", "reasoning_content", "reasoning"):
        val = delta.get(field)
        if isinstance(val, str) and val:
            return val
    return ""


async def stream_once(client: httpx.AsyncClient, i: int, url: str, headers: dict, body: dict):
    t0 = time.perf_counter()
    ttft = None
    chars = 0
    usage_tokens = None

    async with client.stream("POST", url, json=body, headers=headers) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                chunk = json.loads(payload)
            except json.JSONDecodeError:
                continue

            usage = chunk.get("usage")
            if isinstance(usage, dict) and usage.get("completion_tokens") is not None:
                usage_tokens = usage["completion_tokens"]

            for ch in chunk.get("choices", []):
                delta = ch.get("delta") or {}
                piece = extract_delta_text(delta)
                if piece:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    chars += len(piece)

    t1 = time.perf_counter()
    total = t1 - t0
    effective_ttft = ttft if ttft is not None else total
    gen = max(total - effective_ttft, 1e-6)
    toks = usage_tokens if usage_tokens is not None else max(1, round(chars / 4))

    return {
        "i": i,
        "ttft": effective_ttft,
        "tok_s": toks / gen,
        "total": total,
        "toks": toks,
    }


async def one(client: httpx.AsyncClient, i: int, url: str, headers: dict, body: dict):
    try:
        return await stream_once(client, i, url, headers, dict(body, stream_options={"include_usage": True}))
    except httpx.HTTPStatusError as e:
        if e.response.status_code in (400, 422):
            return await stream_once(client, i, url, headers, body)
        raise


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    s = sorted(values)
    k = (len(s) - 1) * pct
    f = int(k)
    c = min(f + 1, len(s) - 1)
    return s[f] + (k - f) * (s[c] - s[f])


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--key", default=DEFAULT_KEY)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--c", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--timeout", type=float, default=120.0)
    a = parser.parse_args()

    headers = {"Authorization": f"Bearer {a.key}"}
    body = {
        "model": a.model,
        "stream": True,
        "max_tokens": a.max_tokens,
        "messages": [{"role": "user", "content": a.prompt}],
    }

    print(f"target : {a.url}")
    print(f"model  : {a.model}")
    print(f"key    : {a.key[:10]}...{a.key[-4:]}")
    print(f"plan   : {a.n} req, {a.c} concurrent, max_tokens={a.max_tokens}, timeout={a.timeout}s")
    print("-" * 72)

    timeout = httpx.Timeout(timeout=a.timeout, connect=10.0)
    limits = httpx.Limits(max_connections=a.c + 4, max_keepalive_connections=a.c)
    started = time.perf_counter()
    sem = asyncio.Semaphore(a.c)

    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
        async def bounded(i: int):
            async with sem:
                return await one(client, i, a.url, headers, body)

        results = await asyncio.gather(*(bounded(i) for i in range(a.n)), return_exceptions=True)

    wall = time.perf_counter() - started
    ok = [r for r in results if isinstance(r, dict)]
    errs = [r for r in results if not isinstance(r, dict)]

    for r in ok:
        print(
            f"req {r['i'] + 1:3d} | TTFT {r['ttft']:6.2f}s | gen {r['tok_s']:6.1f} tok/s | "
            f"{r['toks']:5d} tok | total {r['total']:6.1f}s"
        )
    for e in errs:
        print(f"FAILED: {type(e).__name__}: {e}")

    print("-" * 72)
    if ok:
        ttfts = [r["ttft"] for r in ok]
        totals = [r["total"] for r in ok]
        total_toks = sum(r["toks"] for r in ok)
        print(f"completed   : {len(ok)}/{a.n} (failed: {len(errs)})")
        print(f"TTFT        : avg {statistics.mean(ttfts):.2f}s | p50 {percentile(ttfts, 0.50):.2f}s | p95 {percentile(ttfts, 0.95):.2f}s")
        print(f"total time  : avg {statistics.mean(totals):.1f}s | p95 {percentile(totals, 0.95):.1f}s")
        print(f"avg gen     : {statistics.mean(r['tok_s'] for r in ok):.1f} tok/s per stream")
        print(f"wall        : {wall:.1f}s")
        print(f"AGGREGATE   : {total_toks / wall:.1f} tok/s under load")


if __name__ == "__main__":
    asyncio.run(main())
