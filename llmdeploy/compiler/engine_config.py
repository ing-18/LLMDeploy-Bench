"""
Production Deployment Config Compiler & Pitfall Validator for vLLM, SGLang, and llama.cpp.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from llmdeploy.planner.vram_calculator import ModelArchSpec


@dataclass
class EngineBundle:
    engine: str
    cli_command: str
    docker_compose_yaml: str
    warnings: List[str]


def validate_tensor_parallelism(model: ModelArchSpec, tp_size: int) -> List[str]:
    """Validate Tensor Parallelism topology constraints before launching GPU containers."""
    if tp_size < 1 or (tp_size & (tp_size - 1)) != 0:
        raise ValueError(f"tp_size must be a positive power of 2, got {tp_size}")
    if model.num_attention_heads % tp_size != 0:
        raise ValueError(
            f"Invalid TP={tp_size} for {model.name}: num_attention_heads ({model.num_attention_heads}) "
            f"is not divisible by tp_size ({tp_size})."
        )
    warnings: List[str] = []
    if tp_size <= model.num_kv_heads and model.num_kv_heads % tp_size != 0:
        raise ValueError(
            f"Invalid TP={tp_size} for {model.name}: num_kv_heads ({model.num_kv_heads}) "
            f"must be divisible by tp_size."
        )
    if tp_size > model.num_kv_heads:
        warnings.append(
            f"TP={tp_size} exceeds num_kv_heads={model.num_kv_heads}; KV heads will be replicated across ranks."
        )
    return warnings


def compile_deployment_bundle(
    engine: str,
    model_repo_id: str,
    arch: ModelArchSpec,
    tp_size: int = 1,
    max_model_len: int = 8192,
    quantization: str = "none",
    enable_prefix_caching: bool = True,
    kv_cache_dtype: str = "auto",
    port: int = 8000,
) -> EngineBundle:
    warnings = validate_tensor_parallelism(arch, tp_size)
    eng = engine.lower().strip()

    if eng == "vllm":
        args = [
            "vllm serve",
            model_repo_id,
            f"--tensor-parallel-size {tp_size}",
            f"--max-model-len {max_model_len}",
            "--gpu-memory-utilization 0.90",
            f"--port {port}",
        ]
        if quantization not in ("none", "fp16", "bf16"):
            args.append(f"--quantization {quantization}")
        if kv_cache_dtype != "auto":
            args.append(f"--kv-cache-dtype {kv_cache_dtype}")
        if enable_prefix_caching:
            args.append("--enable-prefix-caching")
        image = "vllm/vllm-openai:latest"
        cmd_str = " ".join(args)

    elif eng == "sglang":
        args = [
            "python3 -m sglang.launch_server",
            f"--model-path {model_repo_id}",
            f"--tp-size {tp_size}",
            f"--context-length {max_model_len}",
            "--mem-fraction-static 0.88",
            f"--port {port}",
        ]
        if quantization not in ("none", "fp16", "bf16"):
            args.append(f"--quantization {quantization}")
        if kv_cache_dtype == "fp8":
            args.append("--kv-cache-dtype fp8_e5m2")
        if not enable_prefix_caching:
            args.append("--disable-radix-cache")
        image = "lmsysorg/sglang:latest"
        cmd_str = " ".join(args)

    elif eng == "llamacpp":
        args = [
            "llama-server",
            f"-m /models/{model_repo_id}.gguf",
            f"-c {max_model_len}",
            "-ngl 999",
            "--flash-attn",
            f"--port {port}",
        ]
        image = "ghcr.io/ggerganov/llama.cpp:server-cuda"
        cmd_str = " ".join(args)
    else:
        raise ValueError(f"Unsupported engine '{engine}'. Choose from: vllm, sglang, llamacpp")

    shm_gb = 16 if tp_size > 1 else 4
    nccl_env = (
        "      - NCCL_P2P_LEVEL=NVL\n      - OMP_WAIT_POLICY=PASSIVE\n"
        if tp_size > 1
        else "      - OMP_WAIT_POLICY=PASSIVE\n"
    )

    compose = (
        f'services:\n'
        f'  llm-serving:\n'
        f'    image: {image}\n'
        f'    shm_size: "{shm_gb}gb"\n'
        f'    ports:\n'
        f'      - "{port}:{port}"\n'
        f'    environment:\n'
        f'{nccl_env}'
        f'    command: >\n'
        f'      {cmd_str}\n'
        f'    deploy:\n'
        f'      resources:\n'
        f'        reservations:\n'
        f'          devices:\n'
        f'            - driver: nvidia\n'
        f'              count: {tp_size}\n'
        f'              capabilities: [gpu]\n'
    )

    return EngineBundle(
        engine=eng,
        cli_command=cmd_str,
        docker_compose_yaml=compose,
        warnings=warnings,
    )
