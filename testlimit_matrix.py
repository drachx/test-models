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
DEFAULT_SUFFIX = (
    "Review the reference text above and provide a concise structured summary "
    "with key themes and takeaways."
)

LIMIT_KEYWORDS = (
    "context length",
    "context window",
    "maximum context",
    "max tokens",
    "prompt is too long",
    "exceeds the available context",
    "n_ctx",
    "too many tokens",
    "kv cache",
    "out of memory",
    "slots",
)


def build_context_sizes(
    pre_100k: list[int],
    step_after_100k: int = 25000,
    cap_1m: int = 1000000,
    step_after_1m: int = 250000,
    max_ctx: int = 2000000,
) -> list[int]:
    sizes = [s for s in pre_100k if s <= 100000 and s <= max_ctx]
    if 100000 <= max_ctx and 100000 not in sizes:
        sizes.append(100000)
    sizes = sorted(set(sizes))

    cur = 100000 + step_after_100k
    while cur <= min(cap_1m, max_ctx):
        if cur > sizes[-1] if sizes else True:
            sizes.append(cur)
        cur += step_after_100k

    cur = max(cap_1m, 1000000) + step_after_1m
    while cur <= max_ctx:
        if cur > sizes[-1] if sizes else True:
            sizes.append(cur)
        cur += step_after_1m

    return sizes


def build_context_prompt(target_tokens: int, suffix: str) -> str:
    if target_tokens <= 0:
        return suffix
    target_chars = target_tokens * 4
    block = (
        "Archival log entry: distributed systems, compilers, storage engines, "
        "and hardware pipelines evolve through trade-offs in latency, memory "
        "bandwidth, and fault tolerance. "
    )
    repeats = max(1, (target_chars // len(block)) + 1)
    filler = (block * repeats)[:target_chars]
    return f"{filler}\n\n{suffix}"


def extract_delta_text(delta: dict) -> str:
    for field in ("content", "reasoning_content", "reasoning"):
        val = delta.get(field)
        if isinstance(val, str) and val:
            return val
    return ""


def looks_like_limit_or_capacity(status_code: int | None, detail: str) -> bool:
    low = detail.lower()
    if any(k in low for k in LIMIT_KEYWORDS):
        return True
    return status_code in (400, 413, 422, 500, 503, 507) and (
        "token" in low or "context" in low or "length" in low or "memory" in low or "slot" in low
    )


async def run_single_request(client: httpx.AsyncClient, url: str, headers: dict, body: dict):
    t0 = time.perf_counter()
    ttft = None
    chars = 0
    prompt_tokens = None
    completion_tokens = None
    finish_reason = None

    try:
        async with client.stream("POST", url, json=body, headers=headers) as resp:
            if resp.status_code >= 400:
                raw_err = (await resp.aread()).decode("utf-8", errors="replace")
                return {
                    "ok": False,
                    "status": resp.status_code,
                    "limit_hit": looks_like_limit_or_capacity(resp.status_code, raw_err),
                    "error": f"HTTP {resp.status_code}: {raw_err[:200]}",
                }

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
                if isinstance(usage, dict):
                    if usage.get("completion_tokens") is not None:
                        completion_tokens = usage["completion_tokens"]
                    if usage.get("prompt_tokens") is not None:
                        prompt_tokens = usage["prompt_tokens"]

                for ch in chunk.get("choices", []):
                    if ch.get("finish_reason"):
                        finish_reason = ch["finish_reason"]
                    piece = extract_delta_text(ch.get("delta") or {})
                    if piece:
                        if ttft is None:
                            ttft = time.perf_counter() - t0
                        chars += len(piece)

    except httpx.TimeoutException as e:
        return {"ok": False, "status": None, "limit_hit": False, "error": f"Timeout: {type(e).__name__}"}
    except httpx.HTTPError as e:
        return {"ok": False, "status": None, "limit_hit": False, "error": f"HTTP error: {type(e).__name__}: {e}"}

    total_time = time.perf_counter() - t0
    effective_ttft = ttft if ttft is not None else total_time
    gen_time = max(total_time - effective_ttft, 1e-6)
    out_toks = completion_tokens if completion_tokens is not None else max(1, round(chars / 4))

    return {
        "ok": True,
        "ttft": effective_ttft,
        "gen_tok_s": out_toks / gen_time,
        "total_time": total_time,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": out_toks,
        "finish_reason": finish_reason or "unknown",
        "limit_hit": False,
    }


async def run_parallel_batch(
    client: httpx.AsyncClient,
    url: str,
    headers: dict,
    model: str,
    prompt: str,
    n_reqs: int,
    max_tokens: int,
):
    base_body = {
        "model": model,
        "stream": True,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }
    sem = asyncio.Semaphore(max(1, n_reqs))

    async def call_once():
        async with sem:
            res = await run_single_request(
                client, url, headers, dict(base_body, stream_options={"include_usage": True})
            )
            if not res["ok"] and res.get("status") in (400, 422) and not res.get("limit_hit"):
                res = await run_single_request(client, url, headers, base_body)
            return res

    t_start = time.perf_counter()
    results = await asyncio.gather(*(call_once() for _ in range(n_reqs)))
    wall = time.perf_counter() - t_start
    return results, wall


def print_summary_report(args, sizes, req_counts, rows, break_point):
    ok_rows = [r for r in rows if r["ok_count"] > 0]
    broken_rows = [r for r in rows if r["broke"]]
    peak_agg_row = max(ok_rows, key=lambda r: r["agg_tok_s"], default=None)
    peak_ttft_row = max(ok_rows, key=lambda r: r["avg_ttft"], default=None)

    print("\n" + "=" * 78)
    print("CONTEXT x PARALLEL LOAD SUMMARY REPORT")
    print("=" * 78)
    print(f"Model               : {args.model}")
    print(f"Endpoint            : {args.url}")
    print(f"Step schedule       : +{args.step_after_100k} after 100k; +{args.step_after_1m} after 1M (max {args.max_ctx})")
    print(f"Context sizes       : {sizes}")
    print(f"Parallel req steps  : {req_counts}")
    print(f"Runs completed      : {len(rows)} cells ({len(ok_rows)} with >=1 success, {len(broken_rows)} broke)")

    if break_point:
        ctx_b, req_b, reason_b = break_point
        print(f"First break point   : ctx={ctx_b:,} @ {req_b} parallel reqs ({reason_b})")
    else:
        print("First break point   : NONE (all tested context x request combinations succeeded)")

    if peak_agg_row:
        print(
            f"Peak agg throughput : {peak_agg_row['agg_tok_s']:.1f} tok/s "
            f"(ctx={peak_agg_row['ctx']:,}, reqs={peak_agg_row['reqs']})"
        )
    if peak_ttft_row:
        print(
            f"Highest avg TTFT    : {peak_ttft_row['avg_ttft']:.2f}s "
            f"(ctx={peak_ttft_row['ctx']:,}, reqs={peak_ttft_row['reqs']})"
        )

    print("-" * 78)
    print("COLUMN DEFINITIONS")
    print("  Ctx         : Target prompt context size in tokens")
    print("  Reqs        : Number of parallel requests sent together in this step")
    print("  OK          : Successful requests out of Reqs sent (e.g. 4/4)")
    print("  PromptTok   : Avg prompt tokens reported by server (or est~N if omitted)")
    print("  TTFT        : Avg time to first token (seconds)")
    print("  GenTok/s    : Avg per-stream decoding speed (tokens/sec after TTFT)")
    print("  AggTok/s    : Total output tokens across all OK reqs divided by batch wall time")
    print("  Wall        : Total elapsed wall time for the parallel batch (seconds)")
    print("  Status/Note : PASS, PARTIAL_FAIL, LIMIT_HIT, or error details")
    print("=" * 78)


async def main():
    parser = argparse.ArgumentParser(
        description="Test context lengths across increasing parallel request counts until it breaks."
    )
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--key", default=DEFAULT_KEY)
    parser.add_argument("--suffix", default=DEFAULT_SUFFIX)
    parser.add_argument(
        "--sizes",
        default=None,
        help="Optional explicit comma-separated sizes; if omitted, uses stepped schedule (+25k after 100k, +250k after 1M)",
    )
    parser.add_argument("--pre-100k", default="32768,65536,100000", help="Context sizes up to 100k before +25k steps")
    parser.add_argument("--step-after-100k", type=int, default=25000, help="Step increment after 100,000 up to 1,000,000")
    parser.add_argument("--step-after-1m", type=int, default=250000, help="Step increment after 1,000,000")
    parser.add_argument("--max-ctx", type=int, default=2000000, help="Maximum context size in schedule")
    parser.add_argument("--reqs", default="2,4,6,8,10", help="Comma-separated parallel request counts")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument(
        "--stop-on-break",
        action="store_true",
        default=True,
        help="Stop testing once a context x parallel-request run breaks (default: True)",
    )
    parser.add_argument(
        "--no-stop-on-break",
        action="store_false",
        dest="stop_on_break",
        help="Continue testing remaining context/request combinations even after a break",
    )
    args = parser.parse_args()

    if args.sizes:
        sizes = [int(x.strip()) for x in args.sizes.split(",") if x.strip()]
    else:
        pre_list = [int(x.strip()) for x in args.pre_100k.split(",") if x.strip()]
        sizes = build_context_sizes(
            pre_100k=pre_list,
            step_after_100k=args.step_after_100k,
            cap_1m=1000000,
            step_after_1m=args.step_after_1m,
            max_ctx=args.max_ctx,
        )

    req_counts = [int(x.strip()) for x in args.reqs.split(",") if x.strip()]
    max_conc = max(req_counts) if req_counts else 1
    headers = {"Authorization": f"Bearer {args.key}"}

    print(f"target : {args.url}")
    print(f"model  : {args.model}")
    print(f"sizes  : {sizes}")
    print(f"reqs   : {req_counts} | max_tokens={args.max_tokens} | stop_on_break={args.stop_on_break}")
    print("-" * 108)
    print(
        f"{'Ctx':>8} | {'Reqs':>4} | {'OK':>5} | {'PromptTok':>9} | {'TTFT':>7} | "
        f"{'GenTok/s':>8} | {'AggTok/s':>8} | {'Wall':>7} | {'Status/Note'}"
    )
    print("-" * 108)

    timeout = httpx.Timeout(timeout=args.timeout, connect=10.0)
    limits = httpx.Limits(max_connections=max_conc + 4, max_keepalive_connections=max_conc)

    rows = []
    break_point = None
    stop_all = False

    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
        for size in sizes:
            prompt = build_context_prompt(size, args.suffix)
            for n_reqs in req_counts:
                results, wall = await run_parallel_batch(
                    client, args.url, headers, args.model, prompt, n_reqs, args.max_tokens
                )
                ok = [r for r in results if r["ok"]]
                errs = [r for r in results if not r["ok"]]
                limit_hits = [r for r in errs if r.get("limit_hit")]
                broke = len(errs) > 0

                if broke:
                    reason = "LIMIT_HIT" if limit_hits else f"{len(errs)}/{n_reqs} failed"
                    if break_point is None:
                        break_point = (size, n_reqs, reason)

                if ok:
                    p_toks = [r["prompt_tokens"] for r in ok if r["prompt_tokens"] is not None]
                    ttfts = [r["ttft"] for r in ok]
                    speeds = [r["gen_tok_s"] for r in ok]
                    total_out_toks = sum(r["completion_tokens"] for r in ok)
                    agg_tok_s = total_out_toks / max(wall, 1e-6)

                    avg_p = statistics.mean(p_toks) if p_toks else None
                    avg_ttft = statistics.mean(ttfts)
                    avg_speed = statistics.mean(speeds)
                    p_str = f"{int(avg_p):>9d}" if avg_p is not None else f"{'est~' + str(size):>9}"

                    if not broke:
                        status_note = "PASS"
                    elif limit_hits:
                        status_note = f"LIMIT_HIT ({len(errs)}/{n_reqs}): {errs[0]['error'][:40]}"
                    else:
                        status_note = f"PARTIAL_FAIL ({len(errs)}/{n_reqs}): {errs[0]['error'][:40]}"

                    print(
                        f"{size:>8d} | {n_reqs:>4d} | {len(ok):>2d}/{n_reqs:<2d} | {p_str} | "
                        f"{avg_ttft:>6.2f}s | {avg_speed:>7.1f} | {agg_tok_s:>7.1f} | "
                        f"{wall:>6.1f}s | {status_note}"
                    )
                    rows.append(
                        {
                            "ctx": size,
                            "reqs": n_reqs,
                            "ok_count": len(ok),
                            "avg_prompt_tokens": avg_p,
                            "avg_ttft": avg_ttft,
                            "avg_gen_tok_s": avg_speed,
                            "agg_tok_s": agg_tok_s,
                            "broke": broke,
                        }
                    )
                else:
                    err_msg = errs[0]["error"] if errs else "no results"
                    tag = "LIMIT_HIT" if limit_hits else "BROKE"
                    print(
                        f"{size:>8d} | {n_reqs:>4d} | {'0/' + str(n_reqs):>5} | {'-':>9} | {'-':>7} | "
                        f"{'-':>8} | {'0.0':>8} | {wall:>6.1f}s | {tag}: {err_msg[:50]}"
                    )
                    rows.append(
                        {
                            "ctx": size,
                            "reqs": n_reqs,
                            "ok_count": 0,
                            "avg_prompt_tokens": None,
                            "avg_ttft": None,
                            "avg_gen_tok_s": None,
                            "agg_tok_s": 0.0,
                            "broke": True,
                        }
                    )

                if broke and args.stop_on_break:
                    stop_all = True
                    break
            if stop_all:
                break

    print_summary_report(args, sizes, req_counts, rows, break_point)


if __name__ == "__main__":
    asyncio.run(main())