import asyncio
import httpx

from llmdeploy.bench import run_sse_benchmark
from llmdeploy.bench.load_tester import _run_single_sse_request


class MockSSETransport(httpx.AsyncBaseTransport):
    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        sse_lines = (
            b'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n'
            b'data: {"choices":[{"delta":{"content":" world"}}]}\n\n'
            b'data: {"choices":[{"delta":{"content":"!"}}]}\n\n'
            b"data: [DONE]\n\n"
        )
        return httpx.Response(
            status_code=200,
            headers={"content-type": "text/event-stream"},
            content=sse_lines,
        )


def test_async_sse_benchmark_computes_ttft_tpot_and_goodput():
    prompts = [f"prompt-{i}" for i in range(12)]
    summary = asyncio.run(
        run_sse_benchmark(
            endpoint_url="http://mock-llm/v1/chat/completions",
            model="qwen2.5-7b",
            prompts=prompts,
            concurrency=4,
            slo_ttft_ms=500.0,
            slo_tpot_ms=100.0,
            transport=MockSSETransport(),
        )
    )
    assert summary.total_requests == 12
    assert summary.succeeded == 12
    assert summary.output_tps > 0.0
    assert summary.slo_goodput_pct == 100.0


class UsageChunkSSETransport(httpx.AsyncBaseTransport):
    """Role chunk, content chunks, then the include_usage final chunk."""

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        sse_lines = (
            b'data: {"choices":[{"delta":{"role":"assistant","content":null}}]}\n\n'
            b'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n'
            b'data: {"choices":[{"delta":{"content":" world"}}]}\n\n'
            b'data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":2}}\n\n'
            b"data: [DONE]\n\n"
        )
        return httpx.Response(
            status_code=200,
            headers={"content-type": "text/event-stream"},
            content=sse_lines,
        )


def test_usage_chunk_with_empty_choices_does_not_fail_stream():
    summary = asyncio.run(
        run_sse_benchmark(
            endpoint_url="http://mock-llm/v1/chat/completions",
            model="qwen2.5-7b",
            prompts=["prompt-0", "prompt-1"],
            concurrency=2,
            slo_ttft_ms=500.0,
            slo_tpot_ms=100.0,
            transport=UsageChunkSSETransport(),
        )
    )
    assert summary.total_requests == 2
    assert summary.succeeded == 2
    assert summary.output_tps > 0.0
    assert summary.slo_goodput_pct == 100.0


def test_usage_and_role_chunks_are_not_counted_as_output_tokens():
    async def run_one():
        async with httpx.AsyncClient(transport=UsageChunkSSETransport()) as client:
            return await _run_single_sse_request(
                client, "http://mock-llm/v1/chat/completions", "qwen2.5-7b", "prompt"
            )

    trace = asyncio.run(run_one())
    assert trace.ok is True
    # Only "Hello" and " world" are output; role and usage chunks are not.
    assert trace.output_chunks == 2
