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
)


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


def looks_like_context_limit(status_code: int | None, detail: str) -> bool:
    low = detail.lower()
    if any(k in low for k in LIMIT_KEYWORDS):
        return True
    return status_code in (400, 413, 422) and (
        "token" in low or "context" in low or "length" in low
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
                    "limit_hit": looks_like_context_limit(resp.status_code, raw_err),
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
                if isinstance(usage, dict) and usage.get("completion_tokens") is not None:
                    completion_tokens = usage["completion_tokens"]
                if isinstance(usage, dict) and usage.get("prompt_tokens") is not None:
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


async def run_stage(client: httpx.AsyncClient, args, headers: dict, target_ctx: int):
    prompt = build_context_prompt(target_ctx, args.suffix)
    base_body = {
        "model": args.model,
        "stream": True,
        "max_tokens": args.max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }
    sem = asyncio.Semaphore(args.c)

    async def call_with_usage_fallback():
        async with sem:
            res = await run_single_request(
                client, args.url, headers, dict(base_body, stream_options={"include_usage": True})
            )
            if not res["ok"] and res.get("status") in (400, 422) and not res.get("limit_hit"):
                res = await run_single_request(client, args.url, headers, base_body)
            return res

    return await asyncio.gather(*(call_with_usage_fallback() for _ in range(args.trials)))


def print_summary_report(args, sizes: list[int], stage_rows: list[dict], limit_reached_at: int | None):
    ok_rows = [r for r in stage_rows if r["ok_count"] > 0]
    max_observed_prompt = max(
        (r["avg_prompt_tokens"] for r in ok_rows if r["avg_prompt_tokens"] is not None),
        default=None,
    )
    peak_ttft_row = max(ok_rows, key=lambda r: r["avg_ttft"], default=None)
    lowest_speed_row = min(ok_rows, key=lambda r: r["avg_gen_tok_s"], default=None)
    truncated_sizes = [r["target_ctx"] for r in ok_rows if "length" in r["finish_reasons"]]

    print("\n" + "=" * 72)
    print("CONTEXT TEST SUMMARY REPORT")
    print("=" * 72)
    print(f"Model               : {args.model}")
    print(f"Endpoint            : {args.url}")
    print(f"Tested stages       : {[r['target_ctx'] for r in stage_rows]} (of {sizes})")
    print(f"Trials / Concurrency: {args.trials} trials/stage, c={args.c}, max_tokens={args.max_tokens}")

    if max_observed_prompt is not None:
        print(f"Max prompt tokens   : {max_observed_prompt:,.0f}")
    elif ok_rows:
        print(f"Max target context  : {max(r['target_ctx'] for r in ok_rows):,} (estimated)")
    else:
        print("Max prompt tokens   : none succeeded")

    if limit_reached_at is not None:
        print(f"Context limit hit   : YES (first at {limit_reached_at:,} target tokens)")
    elif truncated_sizes:
        print(f"Context limit hit   : POSSIBLE (finish_reason=length at {truncated_sizes})")
    else:
        print("Context limit hit   : NO")

    if peak_ttft_row:
        print(
            f"Highest TTFT        : {peak_ttft_row['avg_ttft']:.2f}s at {peak_ttft_row['target_ctx']:,} tokens"
        )
    if lowest_speed_row:
        print(
            f"Lowest gen speed    : {lowest_speed_row['avg_gen_tok_s']:.1f} tok/s at {lowest_speed_row['target_ctx']:,} tokens"
        )

    print("-" * 72)
    print("COLUMN DEFINITIONS")
    print("  TargetCtx   : Target prompt context size (tokens) tested in the stage")
    print("  OK          : Successful requests out of total trials (e.g. 2/2)")
    print("  PromptTok   : Avg prompt tokens from usage (or est~N if omitted)")
    print("  CompTok     : Avg generated output tokens per request")
    print("  TTFT        : Time to first token (seconds; prompt prefill latency)")
    print("  GenTok/s    : Avg decoding speed (tokens/sec after TTFT)")
    print("  Total       : Avg total request time (seconds, TTFT + generation)")
    print("  Status/Note : finish_reason (stop/length) or error / LIMIT_HIT note")
    print("=" * 72)


async def main():
    parser = argparse.ArgumentParser(description="Context-scaling test with summary report.")
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--key", default=DEFAULT_KEY)
    parser.add_argument("--suffix", default=DEFAULT_SUFFIX)
    parser.add_argument("--sizes", default="512,2048,4096,8192,16384,32768")
    parser.add_argument("--trials", type=int, default=2)
    parser.add_argument("--c", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--stop-on-limit", action="store_true")
    args = parser.parse_args()

    sizes = [int(x.strip()) for x in args.sizes.split(",") if x.strip()]
    headers = {"Authorization": f"Bearer {args.key}"}

    print(f"target : {args.url}")
    print(f"model  : {args.model}")
    print(f"stages : {sizes} | trials={args.trials} | c={args.c} | max_tokens={args.max_tokens}")
    print("-" * 96)
    print(
        f"{'TargetCtx':>9} | {'OK':>4} | {'PromptTok':>9} | {'CompTok':>7} | "
        f"{'TTFT':>7} | {'GenTok/s':>8} | {'Total':>7} | {'Status/Note'}"
    )
    print("-" * 96)

    timeout = httpx.Timeout(timeout=args.timeout, connect=10.0)
    limits = httpx.Limits(max_connections=args.c + 4, max_keepalive_connections=args.c)

    stage_rows = []
    limit_reached_at = None

    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
        for size in sizes:
            results = await run_stage(client, args, headers, size)
            ok = [r for r in results if r["ok"]]
            errs = [r for r in results if not r["ok"]]
            limit_hits = [r for r in errs if r.get("limit_hit")]

            if limit_hits and limit_reached_at is None:
                limit_reached_at = size

            if ok:
                p_toks = [r["prompt_tokens"] for r in ok if r["prompt_tokens"] is not None]
                c_toks = [r["completion_tokens"] for r in ok]
                ttfts = [r["ttft"] for r in ok]
                speeds = [r["gen_tok_s"] for r in ok]
                totals = [r["total_time"] for r in ok]
                reasons = sorted({r["finish_reason"] for r in ok})

                avg_p = statistics.mean(p_toks) if p_toks else None
                avg_c = statistics.mean(c_toks)
                avg_ttft = statistics.mean(ttfts)
                avg_speed = statistics.mean(speeds)
                avg_total = statistics.mean(totals)

                p_str = f"{int(avg_p):>9d}" if avg_p is not None else f"{'est~' + str(size):>9}"
                note = f"finish={','.join(reasons)}"
                if errs:
                    note += f" | {len(errs)} err ({errs[0]['error'][:40]})"

                print(
                    f"{size:>9d} | {len(ok):>2d}/{len(results):<1d} | {p_str} | "
                    f"{avg_c:>7.0f} | {avg_ttft:>6.2f}s | {avg_speed:>7.1f} | {avg_total:>6.1f}s | {note}"
                )
                stage_rows.append(
                    {
                        "target_ctx": size,
                        "ok_count": len(ok),
                        "avg_prompt_tokens": avg_p,
                        "avg_ttft": avg_ttft,
                        "avg_gen_tok_s": avg_speed,
                        "finish_reasons": reasons,
                    }
                )
            else:
                err_msg = errs[0]["error"] if errs else "no results"
                tag = "LIMIT_HIT" if limit_hits else "FAILED"
                print(
                    f"{size:>9d} | {'0/' + str(len(results)):>4} | {'-':>9} | {'-':>7} | "
                    f"{'-':>7} | {'-':>8} | {'-':>7} | {tag}: {err_msg[:55]}"
                )
                stage_rows.append(
                    {
                        "target_ctx": size,
                        "ok_count": 0,
                        "avg_prompt_tokens": None,
                        "avg_ttft": None,
                        "avg_gen_tok_s": None,
                        "finish_reasons": [],
                    }
                )

            if args.stop_on_limit and limit_hits:
                break

    print_summary_report(args, sizes, stage_rows, limit_reached_at)


if __name__ == "__main__":
    asyncio.run(main())
