"""
Exact GPU VRAM & Roofline Throughput Capacity Planner for LLM Deployment.

Supports:
- MHA / MQA / GQA (Grouped-Query Attention) and DeepSeek MLA (Multi-head Latent Attention) KV Cache sizing.
- Precision formats: FP16/BF16, FP8 (E4M3), INT8 (SmoothQuant), INT4 (AWQ/GPTQ/GGUF).
- Roofline bottleneck analysis: Compute-bound Prefill vs. Memory-bandwidth-bound Decode TPS estimation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional


@dataclass(frozen=True)
class ModelArchSpec:
    name: str
    params_billion: float
    num_layers: int
    hidden_size: int
    num_attention_heads: int
    num_kv_heads: int
    head_dim: int
    # Optional DeepSeek MLA compressed latent KV dimension (kv_lora_rank + qk_rope_head_dim)
    mla_latent_dim: Optional[int] = None


@dataclass(frozen=True)
class GPUSpec:
    name: str
    vram_gb: float
    mem_bandwidth_gbps: float
    fp16_tflops: float
    fp8_tflops: float


PRESET_MODELS: Dict[str, ModelArchSpec] = {
    "qwen2.5-7b": ModelArchSpec("Qwen2.5-7B-Instruct", 7.62, 28, 3584, 28, 4, 128),
    "qwen2.5-32b": ModelArchSpec("Qwen2.5-32B-Instruct", 32.5, 64, 5120, 40, 8, 128),
    "qwen2.5-72b": ModelArchSpec("Qwen2.5-72B-Instruct", 72.7, 80, 8192, 64, 8, 128),
    "llama-3.1-8b": ModelArchSpec("Llama-3.1-8B-Instruct", 8.03, 32, 4096, 32, 8, 128),
    "llama-3.3-70b": ModelArchSpec("Llama-3.3-70B-Instruct", 70.6, 80, 8192, 64, 8, 128),
    "deepseek-v2-lite-mla": ModelArchSpec("DeepSeek-V2-Lite-16B-MLA", 15.7, 27, 2048, 16, 16, 128, mla_latent_dim=576),
}

PRESET_GPUS: Dict[str, GPUSpec] = {
    "rtx-4090-24g": GPUSpec("NVIDIA RTX 4090", 24.0, 1008.0, 165.2, 330.0),
    "l20-48g": GPUSpec("NVIDIA L20", 48.0, 864.0, 119.5, 239.0),
    "a100-80g": GPUSpec("NVIDIA A100-SXM4-80GB", 80.0, 2039.0, 312.0, 312.0),
    "h100-80g": GPUSpec("NVIDIA H100-SXM5-80GB", 80.0, 3350.0, 989.0, 1979.0),
}

BYTES_PER_PARAM: Dict[str, float] = {
    "fp16": 2.0,
    "bf16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
    "awq_int4": 0.55,  # 4-bit weights + FP16 group scales/zeros overhead (~10%)
    "gptq_int4": 0.55,
}


@dataclass
class CapacityPlanReport:
    model_name: str
    gpu_name: str
    num_gpus: int
    weight_precision: str
    kv_precision: str
    weights_vram_gb: float
    kv_cache_vram_gb: float
    activation_cuda_overhead_gb: float
    total_required_vram_gb: float
    cluster_usable_vram_gb: float
    fits_in_memory: bool
    max_supported_concurrency: int
    roofline_single_stream_decode_tps: float
    arithmetic_intensity_Ridge_tokens: float


def compute_kv_bytes_per_token(model: ModelArchSpec, kv_precision: str = "fp16") -> float:
    dtype_bytes = BYTES_PER_PARAM[kv_precision]
    if model.mla_latent_dim is not None:
        # DeepSeek MLA caches compressed latent vector c_KV + decoupled RoPE key per layer
        return float(model.num_layers * model.mla_latent_dim * dtype_bytes)
    # Standard GQA/MHA: 2 (K and V) * L * num_kv_heads * head_dim * bytes
    return float(2 * model.num_layers * model.num_kv_heads * model.head_dim * dtype_bytes)


def evaluate_capacity_plan(
    model: ModelArchSpec,
    gpu: GPUSpec,
    num_gpus: int = 1,
    weight_precision: str = "fp16",
    kv_precision: str = "fp16",
    max_seq_len: int = 4096,
    concurrent_seqs: int = 32,
    gpu_memory_utilization: float = 0.90,
) -> CapacityPlanReport:
    if weight_precision not in BYTES_PER_PARAM:
        raise ValueError(f"Unsupported weight precision: {weight_precision}")
    if kv_precision not in BYTES_PER_PARAM:
        raise ValueError(f"Unsupported kv precision: {kv_precision}")

    w_bytes = BYTES_PER_PARAM[weight_precision]
    weights_gb = (model.params_billion * 1e9 * w_bytes) / (1024**3)

    kv_per_tok = compute_kv_bytes_per_token(model, kv_precision)
    total_kv_tokens = max_seq_len * concurrent_seqs
    kv_cache_gb = (kv_per_tok * total_kv_tokens) / (1024**3)

    # NCCL buffers, CUDA Graph capture pools, and prefill peak activations (~1.4 GB per GPU + activation scale)
    overhead_gb = num_gpus * 1.35 + (model.hidden_size * max_seq_len * 4) / (1024**3)
    total_req_gb = weights_gb + kv_cache_gb + overhead_gb
    usable_gb = gpu.vram_gb * num_gpus * gpu_memory_utilization

    avail_for_kv_gb = max(0.0, usable_gb - weights_gb - overhead_gb)
    per_seq_kv_gb = (kv_per_tok * max_seq_len) / (1024**3)
    max_conc = int(avail_for_kv_gb // per_seq_kv_gb) if per_seq_kv_gb > 0 else 0

    # Roofline Decode Analysis: single-token decode reads all model weights once per step (memory-bandwidth bound)
    agg_bw_gbps = gpu.mem_bandwidth_gbps * num_gpus * 0.78  # 78% achievable HBM efficiency + all-reduce tax
    weight_size_decimal_gb = model.params_billion * w_bytes
    decode_tps = agg_bw_gbps / max(weight_size_decimal_gb, 1e-6)

    compute_tflops = (gpu.fp8_tflops if weight_precision == "fp8" else gpu.fp16_tflops) * num_gpus
    # Ridge point (FLOP/Byte) = Peak FLOPS / Peak Memory Bandwidth
    ridge_point = (compute_tflops * 1e12) / (gpu.mem_bandwidth_gbps * num_gpus * 1e9)

    return CapacityPlanReport(
        model_name=model.name,
        gpu_name=gpu.name,
        num_gpus=num_gpus,
        weight_precision=weight_precision,
        kv_precision=kv_precision,
        weights_vram_gb=round(weights_gb, 2),
        kv_cache_vram_gb=round(kv_cache_gb, 2),
        activation_cuda_overhead_gb=round(overhead_gb, 2),
        total_required_vram_gb=round(total_req_gb, 2),
        cluster_usable_vram_gb=round(usable_gb, 2),
        fits_in_memory=(total_req_gb <= usable_gb),
        max_supported_concurrency=max_conc,
        roofline_single_stream_decode_tps=round(decode_tps, 1),
        arithmetic_intensity_Ridge_tokens=round(ridge_point / max(2.0 / w_bytes, 0.5), 1),
    )
