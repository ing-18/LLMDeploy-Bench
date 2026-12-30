"""
Async Streaming SSE Load Tester for Deployed LLM Endpoints.

Measures industry-standard LLM Serving SLO metrics:
- TTFT (Time-To-First-Token): P50 / P95 / P99
- TPOT / ITL (Time-Per-Output-Token / Inter-Token Latency): P50 / P95
- Aggregate Output Throughput (tokens / sec)
- SLO Goodput (% of requests satisfying BOTH `TTFT <= slo_ttft_ms` and `TPOT <= slo_tpot_ms`)
"""

from __future__ import annotations

import asyncio
import json
import statistics
import time
from dataclasses import dataclass
from typing import List, Optional

import httpx


@dataclass
class RequestTrace:
    ok: bool
    ttft_ms: float
    tpot_ms: float
    e2e_ms: float
    output_chunks: int


@dataclass
class BenchmarkSummary:
    concurrency: int
    total_requests: int
    succeeded: int
    ttft_p50_ms: float
    ttft_p95_ms: float
    tpot_p50_ms: float
    tpot_p95_ms: float
    output_tps: float
    slo_goodput_pct: float


def _percentile(sorted_vals: List[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round(q * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


async def _run_single_sse_request(
    client: httpx.AsyncClient,
    url: str,
    model: str,
    prompt: str,
) -> RequestTrace:
    payload = {
        "model": model,
        "stream": True,
        "messages": [{"role": "user", "content": prompt}],
    }
    t_start = time.perf_counter()
    t_first: Optional[float] = None
    chunks = 0

    try:
        async with client.stream("POST", url, json=payload, timeout=30.0) as resp:
            if resp.status_code != 200:
                return RequestTrace(False, 0.0, 0.0, 0.0, 0)
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    obj = json.loads(data_str)
                except json.JSONDecodeError:
                    delta = data_str
                else:
                    # The final usage chunk (stream_options.include_usage)
                    # carries "choices": [], and role-only chunks may carry
                    # null content; neither is an output token, and neither
                    # may fail an otherwise successful stream.
                    delta = ""
                    if isinstance(obj, dict):
                        choices = obj.get("choices")
                        if isinstance(choices, list) and choices:
                            first = choices[0]
                            if isinstance(first, dict):
                                chunk_delta = first.get("delta")
                                if isinstance(chunk_delta, dict):
                                    content = chunk_delta.get("content")
                                    if isinstance(content, str):
                                        delta = content
                if delta:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks += 1
    except Exception:
        return RequestTrace(False, 0.0, 0.0, 0.0, 0)

    t_end = time.perf_counter()
    if t_first is None:
        t_first = t_end

    ttft_ms = (t_first - t_start) * 1000.0
    e2e_ms = (t_end - t_start) * 1000.0
    decode_span_ms = max(0.0, e2e_ms - ttft_ms)
    tpot_ms = decode_span_ms / max(chunks - 1, 1) if chunks > 1 else 0.0

    return RequestTrace(True, ttft_ms, tpot_ms, e2e_ms, chunks)


async def run_sse_benchmark(
    endpoint_url: str,
    model: str,
    prompts: List[str],
    concurrency: int = 8,
    slo_ttft_ms: float = 500.0,
    slo_tpot_ms: float = 45.0,
    transport: Optional[httpx.AsyncBaseTransport] = None,
) -> BenchmarkSummary:
    sem = asyncio.Semaphore(concurrency)

    async with httpx.AsyncClient(transport=transport) as client:

        async def worker(p: str) -> RequestTrace:
            async with sem:
                return await _run_single_sse_request(client, endpoint_url, model, p)

        wall_t0 = time.perf_counter()
        traces = await asyncio.gather(*(worker(p) for p in prompts))
        wall_sec = max(time.perf_counter() - wall_t0, 1e-6)

    ok_traces = [t for t in traces if t.ok]
    ttfts = sorted(t.ttft_ms for t in ok_traces)
    tpots = sorted(t.tpot_ms for t in ok_traces)
    total_tokens = sum(t.output_chunks for t in ok_traces)

    slo_met = sum(
        1 for t in ok_traces if t.ttft_ms <= slo_ttft_ms and t.tpot_ms <= slo_tpot_ms
    )
    goodput = (slo_met / max(len(traces), 1)) * 100.0

    return BenchmarkSummary(
        concurrency=concurrency,
        total_requests=len(traces),
        succeeded=len(ok_traces),
        ttft_p50_ms=round(statistics.median(ttfts), 2) if ttfts else 0.0,
        ttft_p95_ms=round(_percentile(ttfts, 0.95), 2),
        tpot_p50_ms=round(statistics.median(tpots), 2) if tpots else 0.0,
        tpot_p95_ms=round(_percentile(tpots, 0.95), 2),
        output_tps=round(total_tokens / wall_sec, 2),
        slo_goodput_pct=round(goodput, 1),
    )
