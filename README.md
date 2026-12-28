# LLMDeploy-Bench

[![CI](https://github.com/ing-18/LLMDeploy-Bench/actions/workflows/ci.yml/badge.svg)](https://github.com/ing-18/LLMDeploy-Bench/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Engines](https://img.shields.io/badge/Engines-vLLM%20%7C%20SGLang%20%7C%20llama.cpp-orange.svg)](#quickstart--快速上手)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Production LLM Deployment Toolkit: GQA/MLA VRAM & Roofline Capacity Planner, Multi-Engine Config Compiler & Async SSE Goodput Benchmark**  
**大模型私有化部署工具箱：GQA/MLA 显存与 Roofline 算力容量规划器、多推理引擎（vLLM / SGLang / llama.cpp）配置编译器与异步流式 SLO 压测套件**

🌐 **Language / 语言**: [English](#english-overview) | [简体中文](#简体中文说明) | [独立中文详版 (README_CN.md)](README_CN.md)

---

<a id="简体中文说明"></a>
## 🇨🇳 简体中文说明

### 1. 项目解决什么部署痛点？
在企业私有化部署 7B ~ 72B+ 大模型时，工程师经常踩中三大典型线上事故：
1. **拍脑袋估显存导致高并发 OOM**：只算了模型静态权重（如 72B FP16 $\approx$ 144GB），忽略了长上下文并发下的 **KV Cache 膨胀**、NCCL 通信缓冲区与 CUDA Graph 捕获开销，上线后一压测就触发 CUDA OOM。
2. **多引擎部署参数踩坑**：手动拼凑 `vllm` / `sglang` / `llama.cpp` 容器配置时，常犯 **Tensor Parallelism (`TP`) 度数无法整除注意力头数（如 28 头配 `TP=8` 直接启动崩溃）** 或漏配多卡 `--shm-size=16g` 导致 NCCL `SIGBUS` 共享内存报错。
3. **只测平均吞吐不看 SLO Goodput**：传统 HTTP 压测只看总 QPS，忽略了流式大模型的 **TTFT（首字延迟）** 与 **TPOT / ITL（吐字间隔）** 双重服务等级目标（SLO）。

**LLMDeploy-Bench** 将 **部署前容量规划 $\rightarrow$ 容器编排编译校验 $\rightarrow$ 部署后流式 SLO 压测** 串联为标准化 CLI 工具链。

### 2. 核心工程模块
- **精确显存与 Roofline 性能建模 (`llmdeploy/planner/vram_calculator.py`)**：原生支持 **MHA / GQA** 与 **DeepSeek MLA（多头潜在注意力压缩缓存）** 精确公式，覆盖 `FP16/BF16`、`FP8`、`AWQ/GPTQ INT4` 混合精度组合；基于 GPU HBM 显存带宽与峰值 TFLOPS 构建 **Roofline 瓶颈分析**，预测最大并发序列数与单流 Decode 理论吐字速度。
- **多引擎配置编译与防呆校验 (`llmdeploy/compiler/engine_config.py`)**：面向 **vLLM / SGLang / llama.cpp** 一键生成调优启动命令与生产级 `docker-compose.gpu.yml`（自动注入 `/dev/shm` 大小、`NCCL_P2P_LEVEL`、`OMP_WAIT_POLICY=PASSIVE` 及注意力头整除拓扑校验）。
- **异步流式 SSE Goodput 压测器 (`llmdeploy/bench/load_tester.py`)**：基于 `asyncio` + `httpx` 解析 `text/event-stream` 数据帧，精确采集 P50/P95 **TTFT**、**TPOT**、总输出 `tok/s` 以及同时满足 `TTFT <= 500ms & TPOT <= 45ms` 的 **SLO Goodput 达标率**。

---

## Deployment Workflow / 部署闭环架构图

```mermaid
flowchart LR
    Spec["Model & GPU Spec\n模型架构 (GQA/MLA) & 显卡参数"] --> Planner["VRAM & Roofline Planner\n权重 + KV Cache + 带宽瓶颈精算"]
    Planner -->|校验通过 & 最优量化/TP| Compiler["Multi-Engine Compiler\nvLLM / SGLang / llama.cpp\n拓扑防呆校验 & Compose 生成"]
    Compiler --> Cluster["GPU Serving Container\nNVIDIA Runtime + /dev/shm 调优"]
    Cluster --> LoadTest["Async SSE Load Tester\nTTFT / TPOT / SLO Goodput 压测"]
```

---

<a id="english-overview"></a>
## 🌐 English Overview

- **GQA & DeepSeek MLA VRAM + Roofline Planner (`llmdeploy/planner/vram_calculator.py`)**: Models exact weight footprint, per-token KV cache memory across GQA and MLA latent compression (`FP16`, `FP8`, `AWQ/GPTQ INT4`), CUDA Graph/NCCL overheads, and HBM bandwidth-bound single-stream Decode TPS.
- **Multi-Engine Config Compiler (`llmdeploy/compiler/engine_config.py`)**: Validates Tensor Parallelism head-divisibility rules and compiles hardened `docker-compose.gpu.yml` manifests for **vLLM**, **SGLang**, and **llama.cpp**.
- **Async SSE Streaming Benchmark (`llmdeploy/bench/load_tester.py`)**: Measures `TTFT` (P50/P95), `TPOT/ITL` (P50/P95), aggregate `tok/s`, and **SLO Goodput %**.

---

## Sample Capacity & Roofline Matrix / 典型硬件部署规划表

Run `python -m llmdeploy.cli matrix` locally to reproduce (assuming `gpu_memory_utilization=0.90`, `seq_len=8192` / `4096`):

| Model | Hardware | Precision (W/KV) | Weights | KV Cache | Total VRAM | Fits? | Max Seqs | Roofline Decode TPS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen2.5-7B-Instruct | 1x NVIDIA RTX 4090 | `fp16/fp16` | 14.2 GB | 7.0 GB | 22.6 / 21.6 GB | **OOM** | 13 | 51.6 tok/s |
| Qwen2.5-32B-Instruct | 1x NVIDIA RTX 4090 | `awq_int4/fp8` | 16.6 GB | 4.0 GB | 22.1 / 21.6 GB | **OOM** | 7 | 44.0 tok/s |
| Qwen2.5-72B-Instruct | 2x NVIDIA A100-SXM4-80GB | `fp16/fp16` | 135.4 GB | 40.0 GB | 178.4 / 144.0 GB | **OOM** | 2 | 21.9 tok/s |
| **Qwen2.5-72B-Instruct** | **2x NVIDIA A100-SXM4-80GB** | **`awq_int4/fp8`** | **37.2 GB** | **80.0 GB** | **120.2 / 144.0 GB** | **YES** | **83** | **79.6 tok/s** |
| **DeepSeek-V2-Lite-16B-MLA** | **1x NVIDIA L20** | **`fp16/fp16`** | **29.2 GB** | **7.6 GB** | **38.2 / 43.2 GB** | **YES** | **52** | **21.5 tok/s** |

---

## Quickstart / 快速上手

```bash
git clone https://github.com/ing-18/LLMDeploy-Bench.git
cd LLMDeploy-Bench
pip install -e ".[dev]"

# 1. Run unit tests / 运行单元测试
pytest -v

# 2. Generate hardware capacity & Roofline matrix / 输出容量规划对比矩阵
python -m llmdeploy.cli matrix

# 3. Compile production vLLM Docker Compose / 编译生产级 vLLM 部署配置
python -m llmdeploy.cli compile --engine vllm --arch qwen2.5-32b --repo-id Qwen/Qwen2.5-32B-Instruct-AWQ --tp 2 --quant awq

# 4. Benchmark a live OpenAI-compatible SSE endpoint / 压测在线推理服务
python -m llmdeploy.cli bench --url http://localhost:8000/v1/chat/completions --model Qwen2.5-32B --concurrency 16 --requests 64
```

## License

Released under the [MIT License](LICENSE).
