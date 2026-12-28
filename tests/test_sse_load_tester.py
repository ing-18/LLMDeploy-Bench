import asyncio
import httpx

from llmdeploy.bench import run_sse_benchmark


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
