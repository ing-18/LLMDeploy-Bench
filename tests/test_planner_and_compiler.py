import pytest

from llmdeploy.compiler import compile_deployment_bundle, validate_tensor_parallelism
from llmdeploy.planner import PRESET_GPUS, PRESET_MODELS, compute_kv_bytes_per_token, evaluate_capacity_plan


def test_gqa_and_mla_kv_cache_math():
    qwen72b = PRESET_MODELS["qwen2.5-72b"]  # 80 layers, 8 kv heads, 128 dim
    # 2 * 80 * 8 * 128 * 2 bytes (FP16) = 327,680 bytes/token (320 KB/token)
    assert compute_kv_bytes_per_token(qwen72b, "fp16") == 327680.0
    assert compute_kv_bytes_per_token(qwen72b, "fp8") == 163840.0

    mla_model = PRESET_MODELS["deepseek-v2-lite-mla"]  # 27 layers, latent_dim=576
    assert compute_kv_bytes_per_token(mla_model, "fp16") == float(27 * 576 * 2.0)


def test_72b_fp16_ooms_on_2x80g_high_concurrency_but_awq_fits():
    qwen72b = PRESET_MODELS["qwen2.5-72b"]
    a100 = PRESET_GPUS["a100-80g"]

    fp16_plan = evaluate_capacity_plan(
        qwen72b, a100, num_gpus=2, weight_precision="fp16", kv_precision="fp16", max_seq_len=8192, concurrent_seqs=32
    )
    assert fp16_plan.fits_in_memory is False

    awq_plan = evaluate_capacity_plan(
        qwen72b, a100, num_gpus=2, weight_precision="awq_int4", kv_precision="fp8", max_seq_len=8192, concurrent_seqs=64
    )
    assert awq_plan.fits_in_memory is True
    assert awq_plan.roofline_single_stream_decode_tps > fp16_plan.roofline_single_stream_decode_tps


def test_compiler_catches_invalid_tp_head_divisibility():
    qwen7b = PRESET_MODELS["qwen2.5-7b"]  # 28 attention heads, 4 kv heads -> TP=8 fails 28 % 8 != 0!
    with pytest.raises(ValueError, match="not divisible"):
        validate_tensor_parallelism(qwen7b, tp_size=8)

    bundle = compile_deployment_bundle(
        engine="vllm",
        model_repo_id="Qwen/Qwen2.5-32B-Instruct-AWQ",
        arch=PRESET_MODELS["qwen2.5-32b"],
        tp_size=4,
        quantization="awq",
        kv_cache_dtype="fp8",
    )
    assert "--tensor-parallel-size 4" in bundle.cli_command
    assert 'shm_size: "16gb"' in bundle.docker_compose_yaml
