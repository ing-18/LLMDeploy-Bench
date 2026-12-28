"""CLI entrypoint for VRAM capacity planning, multi-engine config compilation, and SSE benchmarking."""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict
import json

from llmdeploy.bench.load_tester import run_sse_benchmark
from llmdeploy.compiler.engine_config import compile_deployment_bundle
from llmdeploy.planner.vram_calculator import PRESET_GPUS, PRESET_MODELS, evaluate_capacity_plan


def print_deployment_matrix() -> str:
    scenarios = [
        ("qwen2.5-7b", "rtx-4090-24g", 1, "fp16", "fp16", 8192, 16),
        ("qwen2.5-32b", "rtx-4090-24g", 1, "awq_int4", "fp8", 4096, 8),
        ("qwen2.5-72b", "a100-80g", 2, "fp16", "fp16", 8192, 16),
        ("qwen2.5-72b", "a100-80g", 2, "awq_int4", "fp8", 8192, 64),
        ("deepseek-v2-lite-mla", "l20-48g", 1, "fp16", "fp16", 8192, 32),
    ]
    rows = [
        "| Model | Hardware | Precision (W/KV) | Weights | KV Cache | Total VRAM | Fits? | Max Seqs | Roofline Decode TPS |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m_key, g_key, n_gpu, w_p, kv_p, seq_len, conc in scenarios:
        rep = evaluate_capacity_plan(
            PRESET_MODELS[m_key],
            PRESET_GPUS[g_key],
            num_gpus=n_gpu,
            weight_precision=w_p,
            kv_precision=kv_p,
            max_seq_len=seq_len,
            concurrent_seqs=conc,
        )
        fit_icon = "YES" if rep.fits_in_memory else "OOM"
        rows.append(
            f"| {rep.model_name} | {n_gpu}x {rep.gpu_name} | `{w_p}/{kv_p}` | "
            f"{rep.weights_vram_gb:.1f} GB | {rep.kv_cache_vram_gb:.1f} GB | "
            f"{rep.total_required_vram_gb:.1f} / {rep.cluster_usable_vram_gb:.1f} GB | "
            f"**{fit_icon}** | {rep.max_supported_concurrency} | {rep.roofline_single_stream_decode_tps:.1f} tok/s |"
        )
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="LLMDeploy-Bench CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("matrix", help="Print sample GPU capacity & Roofline evaluation matrix")

    p_plan = sub.add_parser("plan", help="Evaluate VRAM capacity and Roofline TPS for a deployment")
    p_plan.add_argument("--model", choices=list(PRESET_MODELS.keys()), default="qwen2.5-72b")
    p_plan.add_argument("--gpu", choices=list(PRESET_GPUS.keys()), default="a100-80g")
    p_plan.add_argument("--num-gpus", type=int, default=2)
    p_plan.add_argument("--weight-precision", default="awq_int4")
    p_plan.add_argument("--kv-precision", default="fp8")
    p_plan.add_argument("--seq-len", type=int, default=8192)
    p_plan.add_argument("--concurrency", type=int, default=32)

    p_comp = sub.add_parser("compile", help="Generate production vLLM/SGLang/llama.cpp docker-compose")
    p_comp.add_argument("--engine", choices=["vllm", "sglang", "llamacpp"], default="vllm")
    p_comp.add_argument("--arch", choices=list(PRESET_MODELS.keys()), default="qwen2.5-32b")
    p_comp.add_argument("--repo-id", default="Qwen/Qwen2.5-32B-Instruct-AWQ")
    p_comp.add_argument("--tp", type=int, default=2)
    p_comp.add_argument("--quant", default="awq")

    p_bench = sub.add_parser("bench", help="Run async SSE streaming TTFT/TPOT Goodput benchmark")
    p_bench.add_argument("--url", required=True, help="OpenAI-compatible /v1/chat/completions URL")
    p_bench.add_argument("--model", default="default")
    p_bench.add_argument("--concurrency", type=int, default=8)
    p_bench.add_argument("--requests", type=int, default=24)

    args = parser.parse_args()
    if args.cmd == "matrix":
        print(print_deployment_matrix())
    elif args.cmd == "plan":
        rep = evaluate_capacity_plan(
            PRESET_MODELS[args.model],
            PRESET_GPUS[args.gpu],
            num_gpus=args.num_gpus,
            weight_precision=args.weight_precision,
            kv_precision=args.kv_precision,
            max_seq_len=args.seq_len,
            concurrent_seqs=args.concurrency,
        )
        print(json.dumps(asdict(rep), indent=2))
    elif args.cmd == "compile":
        bundle = compile_deployment_bundle(
            engine=args.engine,
            model_repo_id=args.repo_id,
            arch=PRESET_MODELS[args.arch],
            tp_size=args.tp,
            quantization=args.quant,
        )
        print("# CLI Command:\n" + bundle.cli_command + "\n")
        print("# docker-compose.gpu.yml:\n" + bundle.docker_compose_yaml)
    elif args.cmd == "bench":
        prompts = [f"Explain PagedAttention and KV cache quantization (req #{i})" for i in range(args.requests)]
        res = asyncio.run(run_sse_benchmark(args.url, args.model, prompts, concurrency=args.concurrency))
        print(json.dumps(asdict(res), indent=2))


if __name__ == "__main__":
    main()
