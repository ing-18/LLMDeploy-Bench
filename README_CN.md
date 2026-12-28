# LLMDeploy-Bench（中文部署工程手册）

🌐 [Back to Bilingual / English README](README.md)

## 一、 核心公式与底层原理

### 1. GQA vs DeepSeek MLA 单 Token KV Cache 显存公式
- **标准 GQA / MHA**：
  $$\text{Bytes/Token} = 2 \times L \times H_{kv} \times d_h \times \text{sizeof(dtype)}$$
  以 `Qwen2.5-72B`（$L=80, H_{kv}=8, d_h=128$）为例，FP16 下单 Token 占用 $320\text{ KB}$，单条 `8K` 上下文占用约 $2.5\text{ GB}$；开启 `--kv-cache-dtype fp8` 后直接减半至 $1.25\text{ GB}$。
- **DeepSeek MLA（多头潜在注意力）**：
  仅缓存压缩后的低秩潜在向量 $c_t^{KV}$ 与解耦旋转位置编码键 $k_t^R$，单层维度由 $2 \times H_{kv} \times d_h$ 大幅压缩至 `mla_latent_dim = 576`，长上下文并发承载力提升数倍。

### 2. Roofline 模型：为什么 INT4 权重量化能让单流 Decode 提速 3.6 倍？
大模型自回归 Decode 阶段每生成一个 Token 都需要把全部模型权重从 HBM 显存搬运到 SRAM 计算单元一次，算术强度（Arithmetic Intensity）极低，属于典型的 **Memory-Bandwidth Bound（访存带宽受限）**。将 72B 模型从 FP16（~145GB 搬运量）量化至 AWQ INT4（~40GB 搬运量），在 2 张 A100（总有效带宽 ~3.18 TB/s）上理论单流吐字速度从 `21.9 tok/s` 直接跃升至 `79.6 tok/s`。
