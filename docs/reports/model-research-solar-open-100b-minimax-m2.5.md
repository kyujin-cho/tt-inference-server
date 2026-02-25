# Model Research: Solar-Open-100B & MiniMax-M2.5

**Date:** 2026-02-25
**Purpose:** Technical analysis for vLLM inference setup on Tenstorrent Wormhole hardware

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Solar-Open-100B](#2-solar-open-100b)
   - [Architecture](#21-architecture)
   - [MoE Configuration](#22-moe-configuration)
   - [Model Files & Tokenizer](#23-model-files--tokenizer)
   - [Memory Requirements](#24-memory-requirements)
   - [vLLM Compatibility](#25-vllm-compatibility)
   - [Wormhole Feasibility](#26-wormhole-feasibility)
3. [MiniMax-M2.5](#3-minimax-m25)
   - [Architecture](#31-architecture)
   - [MoE Configuration](#32-moe-configuration)
   - [Model Files & Tokenizer](#33-model-files--tokenizer)
   - [Memory Requirements](#34-memory-requirements)
   - [vLLM Compatibility](#35-vllm-compatibility)
   - [Wormhole Feasibility](#36-wormhole-feasibility)
4. [Side-by-Side Comparison](#4-side-by-side-comparison)
5. [Wormhole Hardware Mapping](#5-wormhole-hardware-mapping)
6. [Integration with tt-inference-server](#6-integration-with-tt-inference-server)
7. [References](#7-references)

---

## 1. Executive Summary

Both models are large-scale Mixture-of-Experts (MoE) architectures that require Galaxy-class Tenstorrent hardware for inference. Neither is currently supported on Tenstorrent hardware or upstream vLLM without custom forks/code.

| Property | Solar-Open-100B | MiniMax-M2.5 |
|----------|-----------------|--------------|
| Total Parameters | 102.6B | ~230B |
| Active Parameters/Token | 12B | ~10B |
| Architecture | Custom MoE (`SolarOpenForCausalLM`) | Custom MoE (`MiniMaxM2ForCausalLM`) |
| Experts | 128 routed + 1 shared, Top-8 | 256 routed, Top-8 (sigmoid) |
| Context Length | 128K | 196K |
| Weight Size (BF16) | ~205 GB | ~457 GB |
| Weight Size (FP8) | ~103 GB | ~230 GB (native FP8) |
| Min Wormhole Config | Galaxy (384 GB GDDR6) | Dual Galaxy (~768 GB GDDR6) |
| vLLM Support | Custom Upstage fork only | Supported with `--trust-remote-code` |
| TT Hardware Status | Not supported | Not supported |

---

## 2. Solar-Open-100B

### 2.1 Architecture

Solar-Open-100B is a custom MoE model **trained from scratch** by Upstage. It is NOT based on Llama and is unrelated to the earlier SOLAR 10.7B (which used depth up-scaling from Llama 2).

| Parameter | Value |
|-----------|-------|
| Model type | `solar_open` |
| Architecture class | `SolarOpenForCausalLM` |
| Total parameters | 102.6B |
| Active parameters/token | 12B |
| Layers | 48 |
| Hidden dimension | 4,096 |
| Dense FFN intermediate size | 10,240 |
| MoE FFN intermediate size (per expert) | 1,280 |
| Attention heads | 64 |
| KV heads | 8 (GQA ratio 8:1) |
| Head dimension | 128 |
| Max position embeddings | 131,072 (128K) |
| Vocabulary size | 196,608 |
| Activation | SiLU |
| Normalization | RMSNorm (eps=1e-5) |
| Tied embeddings | No |
| Torch dtype | bfloat16 |

**Positional Encoding:**
- RoPE with YaRN scaling
- Base theta: 1,000,000
- Scaling factor: 2.0x (original 65,536 extended to 131,072)
- Partial rotary factor: 1.0 (full rotation)

**Training:**
- Trained from scratch on 480 NVIDIA B200 GPUs (60-node cluster)
- 19.7T tokens pre-training + 1.15T mid-training + SFT + RL (SnapPO/GSPO)
- Bilingual: English + Korean

### 2.2 MoE Configuration

| MoE Parameter | Value |
|---------------|-------|
| Routed experts | 128 |
| Shared experts | 1 |
| Active experts per token (Top-K) | 8 |
| Dense layers | 0 (MoE on every layer) |
| Normalize Top-K probabilities | Yes |
| Routed scaling factor | 1.0 |
| Load balancing | Auxiliary loss (1e-3) + expert bias (1e-4) |

The architecture is structurally similar to DeepSeek-V3 (routed + shared experts, Top-K routing) but differs in:
- Smaller per-expert FFN size (1,280 vs larger in DeepSeek)
- Different vocabulary (196,608)
- Complete absence of dense layers (`first_k_dense_replace: 0`)

### 2.3 Model Files & Tokenizer

- **HuggingFace:** [upstage/Solar-Open-100B](https://huggingface.co/upstage/Solar-Open-100B)
- **License:** Upstage Solar License (Solar-Apache License 2.0)
- **Format:** SafeTensors, 42 shards, ~205 GB total
- **Technical Report:** [arXiv:2601.07022](https://arxiv.org/abs/2601.07022)

**Tokenizer:**
- BPE (byte-level)
- 196,608 tokens
- 40% English, 22% Korean, 12% Code, 10% Math, 8% Multilingual, 4% Domain
- Special tokens: BOS (`<|startoftext|>`, id=1), EOS (`<|endoftext|>`, id=2)
- FIM tokens: `<|fim_prefix|>`, `<|fim_middle|>`, `<|fim_suffix|>`
- Tool calling tokens: `<|tools:begin|>`, `<|tool:begin|>`, `<|calls|>`, etc.
- Chat template: `chat_template.jinja` (7.3 KB)

### 2.4 Memory Requirements

**Model Weights:**

| Precision | Weight Size |
|-----------|-------------|
| FP32 | ~410 GB |
| BF16 / FP16 | ~205 GB |
| FP8 / INT8 | ~103 GB |
| INT4 | ~51 GB |

Note: All 102.6B parameters must reside in memory even though only 12B are active per token (MoE characteristic).

**KV Cache per Token (BF16):**
- Per layer: 2 (K+V) x 8 (KV heads) x 128 (head_dim) x 2 bytes = 4 KB
- All 48 layers: **192 KB/token**
- At FP8: **96 KB/token**

**Total Memory Estimates (BF16 weights + BF16 KV cache):**

| Context Length | KV Cache/Seq | Model + 1 Seq | Model + 32 Seqs |
|----------------|--------------|----------------|------------------|
| 4K | 0.75 GB | ~206 GB | ~229 GB |
| 8K | 1.5 GB | ~207 GB | ~253 GB |
| 32K | 6.0 GB | ~211 GB | ~397 GB |
| 128K | 24.0 GB | ~229 GB | ~973 GB |

**With FP8 weights + FP8 KV cache:**

| Context Length | KV Cache/Seq | Model + 1 Seq | Model + 32 Seqs |
|----------------|--------------|----------------|------------------|
| 4K | 0.375 GB | ~103 GB | ~115 GB |
| 32K | 3.0 GB | ~106 GB | ~199 GB |
| 128K | 12.0 GB | ~115 GB | ~487 GB |

### 2.5 vLLM Compatibility

**Status: Requires custom Upstage vLLM fork. NOT in upstream vLLM.**

**Official deployment:**
```bash
docker run --gpus all --ipc=host -p 8000:8000 \
    upstage/vllm-solar-open:latest \
    upstage/Solar-Open-100B \
    --trust-remote-code \
    --enable-auto-tool-choice \
    --tool-call-parser solar_open \
    --reasoning-parser solar_open \
    --logits-processors vllm.model_executor.models.parallel_tool_call_logits_processor:ParallelToolCallLogitsProcessor \
    --logits-processors vllm.model_executor.models.solar_open_logits_processor:SolarOpenTemplateLogitsProcessor \
    --tensor-parallel-size 8
```

**Custom fork:** `UpstageAI/vllm.git`, branch/tag `v0.12.0-solar-open`

**Known issues:**
1. `ALLOWED_LAYER_TYPES` ImportError with newer transformers -- requires import fix
2. `use_qk_norm` AttributeError -- needs `getattr(..., False)` fallback
3. Transformers v5.0.0 changed MoE weight format (fused `gate_up_proj`) -- compatibility issue

**Requirements:**
- `--trust-remote-code` mandatory
- Tensor parallelism: TP=4 minimum, TP=8 recommended
- transformers==4.56.0 / vllm==0.12.1 (Upstage fork)

### 2.6 Wormhole Feasibility

**Assessment: Feasible on Galaxy with significant engineering effort.**

| Factor | Assessment |
|--------|------------|
| Memory (FP8 weights) | ~103 GB -- fits in Galaxy (384 GB) with room for KV cache |
| Memory (BF16 weights) | ~205 GB -- fits in Galaxy but leaves limited KV cache budget |
| MoE kernel support | Partial -- DeepSeek-V3 MoE exists, needs adaptation for Solar Open routing |
| Custom architecture | Requires new `TTSolarOpenForCausalLM` in tt-metal |
| vLLM integration | Needs Upstage fork ported to TT vLLM plugin |
| GQA | Already supported (Llama, Qwen use GQA) |
| YaRN RoPE | Needs verification of TT-NN support |
| Similarity to existing | Closest to DeepSeek-V3/R1 (shared + routed experts, Top-K) |

**Minimum viable configuration:**
- **Galaxy (32 WH chips, 384 GB)** with FP8 quantization
- FP8 weights (~103 GB) + KV cache leaves ~281 GB for KV cache and activations
- At 128K context, 32 concurrent sequences: ~103 GB weights + ~384 GB KV = exceeds Galaxy
- Practical limit: ~8-16 concurrent sequences at 32K context on single Galaxy

---

## 3. MiniMax-M2.5

### 3.1 Architecture

MiniMax-M2.5 is the latest in the MiniMax model series. Critically, M2.5 uses **full softmax attention on all layers** -- it does NOT use the hybrid Lightning + Softmax attention from the earlier MiniMax-Text-01.

**Model lineage:**
- MiniMax-Text-01 (Jan 2025): 456B, hybrid Lightning + Softmax attention
- MiniMax-M1 (Jun 2025): Reasoning-focused, same hybrid architecture
- MiniMax-M2 (late 2025): 230B, **dropped hybrid attention** for full softmax
- MiniMax-M2.5 (Feb 2026): Latest iteration, same full-attention architecture

MiniMax published ["Why Did M2 End Up as a Full Attention Model?"](https://huggingface.co/blog/MiniMax-AI/why-did-m2-end-up-as-a-full-attention-model) explaining Lightning Attention was dropped due to:
1. Complex reasoning degradation at scale
2. Precision sensitivity in low-precision storage
3. Infrastructure gaps (prefix caching, speculative decoding harder)
4. Serious precision issues during RL training

| Parameter | Value |
|-----------|-------|
| Model type | `minimax_m2` |
| Architecture class | `MiniMaxM2ForCausalLM` |
| Total parameters | ~230B |
| Active parameters/token | ~10B |
| Layers | 62 |
| Hidden dimension | 3,072 |
| MoE FFN intermediate size (per expert) | 1,536 |
| Attention heads | 48 |
| KV heads | 8 (GQA ratio 6:1) |
| Head dimension | 128 |
| Max position embeddings | 196,608 (~196K) |
| Vocabulary size | 200,064 |
| Activation | SiLU |
| Normalization | RMSNorm (eps=1e-6) |
| QK normalization | Yes (per-layer) |
| Tied embeddings | No |
| Attention type | Full softmax on ALL 62 layers |

**Positional Encoding:**
- RoPE with partial application
- Base theta: 5,000,000
- Rotary dimension: 64 (out of 128 head_dim -- applied to first half only)

**Multi-Token Prediction (MTP):**
- 3 MTP modules
- 1 transformer layer per module
- Used during training; can be used for speculative decoding at inference

### 3.2 MoE Configuration

| MoE Parameter | Value |
|---------------|-------|
| Experts per layer | 256 |
| Active experts per token (Top-K) | 8 |
| Routing scoring function | Sigmoid (not softmax) |
| Routing bias | Yes (`use_routing_bias: true`) |
| Expert score correction bias | Yes (separate parameter, excluded from quantization) |

Compared to Solar-Open-100B:
- 2x more experts (256 vs 128)
- No shared experts (vs 1 shared in Solar Open)
- Sigmoid routing (vs softmax-based in Solar Open)
- Similar Top-8 activation

### 3.3 Model Files & Tokenizer

- **HuggingFace:** [MiniMaxAI/MiniMax-M2.5](https://huggingface.co/MiniMaxAI/MiniMax-M2.5)
- **License:** Modified-MIT
- **Format:** SafeTensors, 126 shards, ~230 GB total (natively FP8 quantized)
- **Native Quantization:** FP8 (float8_e4m3fn), block-wise [128, 128], dynamic activation

**FP8 Quantization Details:**
- Modules NOT converted to FP8: `gate`, `e_score_correction_bias`, `lm_head`
- Block-wise weight quantization with [128, 128] block shape
- Dynamic activation quantization scheme

**Tokenizer:**
- BPE (byte-level), 200,064 tokens
- BOS token ID: 200019, EOS token ID: 200020
- Tool calling: `<tools>`, `<minimax:tool_call>` markers
- Reasoning: `<think>...</think>` tags
- Chat template: `chat_template.jinja` (6.5 KB)

**Generation Config:**
```json
{
  "do_sample": true,
  "temperature": 1.0,
  "top_p": 0.95,
  "top_k": 40
}
```

### 3.4 Memory Requirements

**Model Weights:**

| Precision | Weight Size |
|-----------|-------------|
| BF16 (unquantized) | ~457 GB |
| FP8 (native distribution) | ~230 GB |
| INT8 (GGUF Q8_0) | ~243 GB |
| INT4 (AWQ/GPTQ) | ~115-120 GB |
| 3-bit dynamic (GGUF) | ~101 GB |

**KV Cache per Token (BF16):**
- Per layer: 2 (K+V) x 8 (KV heads) x 128 (head_dim) x 2 bytes = 4 KB
- All 62 layers: **248 KB/token**
- At FP8: **124 KB/token**
- At max context (196K tokens, BF16): **~49 GB per sequence**

**Total Memory Estimates (FP8 weights + BF16 KV cache):**

| Context Length | KV Cache/Seq | Model + 1 Seq | Model + 32 Seqs |
|----------------|--------------|----------------|------------------|
| 4K | 0.97 GB | ~231 GB | ~261 GB |
| 8K | 1.94 GB | ~232 GB | ~292 GB |
| 32K | 7.75 GB | ~238 GB | ~478 GB |
| 128K | 31.0 GB | ~261 GB | ~1,222 GB |
| 196K | 47.6 GB | ~278 GB | ~1,753 GB |

**Official GPU configurations:**

| Setup | KV Cache Capacity |
|-------|-------------------|
| 4x 96 GB GPUs (H100) | ~400K tokens total |
| 8x 144 GB GPUs (H20) | ~3M tokens total with TP8+EP |

### 3.5 vLLM Compatibility

**Status: Fully supported in recent vLLM with `--trust-remote-code`.**

**Standard deployment (4-GPU Tensor Parallelism):**
```bash
SAFETENSORS_FAST_GPU=1 vllm serve MiniMaxAI/MiniMax-M2.5 \
    --trust-remote-code \
    --tensor-parallel-size 4 \
    --enable-auto-tool-choice \
    --tool-call-parser minimax_m2 \
    --reasoning-parser minimax_m2_append_think
```

**8-GPU (Tensor Parallelism + Expert Parallelism):**
```bash
SAFETENSORS_FAST_GPU=1 vllm serve MiniMaxAI/MiniMax-M2.5 \
    --trust-remote-code \
    --tensor-parallel-size 8 \
    --enable_expert_parallel \
    --enable-auto-tool-choice \
    --tool-call-parser minimax_m2 \
    --reasoning-parser minimax_m2_append_think
```

**Important constraints:**
- `--trust-remote-code` required (custom model code)
- Pure TP8 is NOT supported -- for >4 GPUs, must use TP+EP or DP+EP
- `SAFETENSORS_FAST_GPU=1` recommended for faster loading

**Tensor Parallelism Plan (from `configuration_minimax_m2.py`):**
```python
{
    "layers.*.self_attn.q_proj": "colwise",
    "layers.*.self_attn.k_proj": "colwise",
    "layers.*.self_attn.v_proj": "colwise",
    "layers.*.self_attn.o_proj": "rowwise",
    "layers.*.block_sparse_moe.gate": "colwise_rep",
    "layers.*.block_sparse_moe.experts.*.w1": "colwise",
    "layers.*.block_sparse_moe.experts.*.w2": "rowwise",
    "layers.*.block_sparse_moe.experts.*.w3": "colwise",
}
```

**Known issues:**
- CUDA illegal memory access: Add `--compilation-config '{"cudagraph_mode": "PIECEWISE"}'`
- Garbled output: Requires vLLM nightly post-commit `cf3eacfe58fa`
- B200/GB200 FlashInfer FP8 MoE failure: Set `VLLM_USE_FLASHINFER_MOE_FP8=0`

### 3.6 Wormhole Feasibility

**Assessment: Requires Dual Galaxy or larger. Significant engineering effort.**

| Factor | Assessment |
|--------|------------|
| Memory (FP8 weights) | ~230 GB -- fits in Galaxy (384 GB) but leaves only ~154 GB for KV cache |
| Memory (BF16 weights) | ~457 GB -- exceeds single Galaxy, needs Dual Galaxy (768 GB) |
| MoE kernel support | Partial -- 256-expert routing needs implementation |
| Custom architecture | Requires new `TTMiniMaxM2ForCausalLM` in tt-metal |
| vLLM integration | Better than Solar Open -- upstream vLLM support exists |
| Expert Parallelism | Needed for 256 experts -- requires careful chip-to-chip routing |
| GQA | Already supported |
| QK Normalization | Needs verification on TT hardware |
| Sigmoid routing | Different from existing softmax routing -- needs new kernel |
| Multi-Token Prediction | Not currently supported on TT hardware |

**Minimum viable configuration:**
- **Galaxy (32 WH chips, 384 GB)** with native FP8 -- tight fit
  - 230 GB weights + ~154 GB remaining
  - ~154 GB KV cache supports ~4-8 concurrent sequences at 32K context
- **Dual Galaxy (64 WH chips, 768 GB)** for comfortable operation
  - 230 GB weights + ~538 GB for KV cache
  - Enables longer contexts and higher concurrency

---

## 4. Side-by-Side Comparison

### Architecture Comparison

| Specification | Solar-Open-100B | MiniMax-M2.5 |
|---------------|-----------------|--------------|
| Total params | 102.6B | ~230B |
| Active params/token | 12B | ~10B |
| Layers | 48 | 62 |
| Hidden dim | 4,096 | 3,072 |
| Attention heads | 64 | 48 |
| KV heads | 8 | 8 |
| Head dim | 128 | 128 |
| GQA ratio | 8:1 | 6:1 |
| Expert FFN size | 1,280 | 1,536 |
| Dense FFN size | 10,240 | N/A (MoE only) |
| Experts/layer | 128 routed + 1 shared | 256 routed |
| Active experts | 8 | 8 |
| Routing | Softmax-based | Sigmoid with bias |
| Vocabulary | 196,608 | 200,064 |
| Max context | 128K | 196K |
| RoPE theta | 1,000,000 | 5,000,000 |
| RoPE scaling | YaRN (2x) | Partial (64/128 dim) |
| QK norm | No | Yes (per-layer) |
| MTP | No | Yes (3 modules) |
| Attention | Full softmax | Full softmax |
| Model type | `solar_open` | `minimax_m2` |

### Memory Comparison

| Metric | Solar-Open-100B | MiniMax-M2.5 |
|--------|-----------------|--------------|
| BF16 weights | ~205 GB | ~457 GB |
| FP8 weights | ~103 GB | ~230 GB (native) |
| KV cache/token (BF16) | 192 KB | 248 KB |
| KV cache/token (FP8) | 96 KB | 124 KB |
| KV @ 32K, 32 seqs (BF16) | ~192 GB | ~248 GB |

### vLLM Comparison

| Aspect | Solar-Open-100B | MiniMax-M2.5 |
|--------|-----------------|--------------|
| Upstream vLLM | No (custom fork) | Yes |
| Min TP | 4 | 4 |
| Expert Parallelism | Not documented | Required for >4 GPUs |
| Custom parsers | `solar_open` (tool/reasoning) | `minimax_m2` (tool/reasoning) |
| Custom logits processors | Yes (2 custom processors) | No |
| trust-remote-code | Required | Required |

---

## 5. Wormhole Hardware Mapping

### Memory Budget Analysis

| Configuration | GDDR6 Total | Solar-Open FP8 Headroom | MiniMax-M2.5 FP8 Headroom |
|---------------|-------------|--------------------------|---------------------------|
| T3K (8 chips) | 96 GB | Insufficient (needs 103 GB) | Insufficient (needs 230 GB) |
| Galaxy (32 chips) | 384 GB | 281 GB for KV/activations | 154 GB for KV/activations |
| Dual Galaxy (64 chips) | 768 GB | 665 GB | 538 GB |
| Quad Galaxy (128 chips) | 1,536 GB | 1,433 GB | 1,306 GB |

### Concurrency Estimates (FP8 weights, BF16 KV cache, on Galaxy)

| Model | Context | Max Concurrent Seqs (Galaxy) |
|-------|---------|------------------------------|
| Solar-Open-100B | 4K | ~374 |
| Solar-Open-100B | 32K | ~46 |
| Solar-Open-100B | 128K | ~11 |
| MiniMax-M2.5 | 4K | ~158 |
| MiniMax-M2.5 | 32K | ~19 |
| MiniMax-M2.5 | 128K | ~4 |

### Closest Existing TT Models (for reference)

| Existing Model | Params | Type | Device | Status |
|----------------|--------|------|--------|--------|
| DeepSeek-R1-0528 | 671B (37B active) | MoE | Galaxy | EXPERIMENTAL |
| GPT-OSS-120B | 120B | MoE | Galaxy/T3K | EXPERIMENTAL |
| Llama-3.3-70B | 70B | Dense | Galaxy | COMPLETE |
| Qwen2.5-72B | 72B | Dense | Galaxy/T3K | FUNCTIONAL |

DeepSeek-R1 is the most architecturally similar existing model (MoE with routed + shared experts), making it the best starting point for porting either Solar-Open-100B or MiniMax-M2.5.

---

## 6. Integration with tt-inference-server

### What Would Be Required

To add either model to the tt-inference-server, the following would need to happen:

#### 6.1 tt-metal Implementation

For each model, a new model implementation is needed in `tt-metal/models/demos/`:

**Solar-Open-100B:**
- New `TTSolarOpenForCausalLM` model class
- Adapt DeepSeek-V3 MoE kernels for 128 routed + 1 shared expert, Top-8 routing
- Implement YaRN RoPE scaling in TT-NN
- Handle 196,608 vocabulary embedding/unembedding

**MiniMax-M2.5:**
- New `TTMiniMaxM2ForCausalLM` model class
- 256-expert MoE with sigmoid routing + routing bias (different from existing softmax routing)
- QK normalization (per-layer)
- Partial RoPE application (64 of 128 dimensions)
- Handle 200,064 vocabulary

#### 6.2 vLLM Integration

**Solar-Open-100B:**
- Port Upstage's custom vLLM fork to TT vLLM plugin
- Integrate custom logits processors (`ParallelToolCallLogitsProcessor`, `SolarOpenTemplateLogitsProcessor`)
- Add `solar_open` tool-call and reasoning parsers

**MiniMax-M2.5:**
- Upstream vLLM support exists -- register `TTMiniMaxM2ForCausalLM` in tt-vllm-plugin platform
- Expert parallelism support needed in TT plugin (currently not supported)
- Add `minimax_m2` tool-call and reasoning parsers

#### 6.3 ModelSpecTemplate

Example spec for Solar-Open-100B on Galaxy:
```python
ModelSpecTemplate(
    weights=["upstage/Solar-Open-100B"],
    impl=ImplSpec(
        impl_id="solar_open_galaxy",
        impl_name="solar-open-galaxy",
        repo_url="https://github.com/tenstorrent/tt-metal",
        code_path="models/demos/solar_open",
    ),
    tt_metal_commit="<commit>",
    vllm_commit="<commit>",
    inference_engine=InferenceEngine.VLLM.value,
    min_ram_gb=300,
    device_model_specs=[
        DeviceModelSpec(
            device=DeviceTypes.GALAXY,
            max_concurrency=32,
            max_context=32 * 1024,   # Conservative start
            default_impl=True,
            override_tt_config={
                "dispatch_core_axis": "col",
                "sample_on_device_mode": "all",
                "fabric_config": "FABRIC_1D_RING",
                "worker_l1_size": 1344544,
            },
            env_vars={
                "MESH_DEVICE": "(8,4)",
            },
        ),
    ],
    system_requirements=SystemRequirements(
        firmware=VersionRequirement(specifier=">=18.6.0", mode=VersionMode.STRICT),
        kmd=VersionRequirement(specifier=">=2.1.0", mode=VersionMode.STRICT),
    ),
    status=ModelStatusTypes.EXPERIMENTAL,
    env_vars={
        "VLLM_ALLOW_LONG_MAX_MODEL_LEN": "1",
    },
)
```

Example spec for MiniMax-M2.5 on Dual Galaxy:
```python
ModelSpecTemplate(
    weights=["MiniMaxAI/MiniMax-M2.5"],
    impl=ImplSpec(
        impl_id="minimax_m2_dual_galaxy",
        impl_name="minimax-m2-dual-galaxy",
        repo_url="https://github.com/tenstorrent/tt-metal",
        code_path="models/demos/minimax_m2",
    ),
    tt_metal_commit="<commit>",
    vllm_commit="<commit>",
    inference_engine=InferenceEngine.VLLM.value,
    min_ram_gb=500,
    device_model_specs=[
        DeviceModelSpec(
            device=DeviceTypes.DUAL_GALAXY,
            max_concurrency=16,
            max_context=32 * 1024,   # Conservative start
            default_impl=True,
            override_tt_config={
                "dispatch_core_axis": "col",
                "sample_on_device_mode": "all",
                "fabric_config": "FABRIC_2D",
            },
        ),
        DeviceModelSpec(
            device=DeviceTypes.GALAXY,
            max_concurrency=8,
            max_context=8 * 1024,    # Limited context due to memory
            default_impl=False,
            override_tt_config={
                "dispatch_core_axis": "col",
                "sample_on_device_mode": "all",
                "fabric_config": "FABRIC_1D_RING",
            },
            env_vars={
                "MESH_DEVICE": "(8,4)",
            },
        ),
    ],
    system_requirements=SystemRequirements(
        firmware=VersionRequirement(specifier=">=18.6.0", mode=VersionMode.STRICT),
        kmd=VersionRequirement(specifier=">=2.1.0", mode=VersionMode.STRICT),
    ),
    status=ModelStatusTypes.EXPERIMENTAL,
    env_vars={
        "VLLM_ALLOW_LONG_MAX_MODEL_LEN": "1",
    },
)
```

#### 6.4 Key Engineering Challenges

| Challenge | Solar-Open-100B | MiniMax-M2.5 |
|-----------|-----------------|--------------|
| Custom vLLM fork integration | High (no upstream support) | Low (upstream support exists) |
| MoE kernel adaptation | Medium (similar to DeepSeek-V3) | Medium-High (sigmoid routing is novel) |
| Expert parallelism | Needed for Galaxy | Critical for 256 experts |
| Memory optimization | Important (FP8 preferred) | Critical (FP8 native helps) |
| Vocabulary handling | 196K vocab needs efficient embed/unembed | 200K vocab, similar challenge |
| Unique features | YaRN RoPE, custom logits processors | Partial RoPE, QK norm, MTP, sigmoid routing |

---

## 7. References

### Solar-Open-100B
- [HuggingFace Model Card](https://huggingface.co/upstage/Solar-Open-100B)
- [Technical Report (arXiv:2601.07022)](https://arxiv.org/abs/2601.07022)
- [config.json](https://huggingface.co/upstage/Solar-Open-100B/blob/main/config.json)
- [vLLM Compatibility Discussion (HF #25)](https://huggingface.co/upstage/Solar-Open-100B/discussions/25)
- [Upstage vLLM Fork](https://github.com/UpstageAI/vllm/tree/v0.12.0-solar-open)
- [INT4 Quantized Variant](https://huggingface.co/nota-ai/Solar-Open-100B-NotaMoEQuant-Int4)

### MiniMax-M2.5
- [HuggingFace Model Card](https://huggingface.co/MiniMaxAI/MiniMax-M2.5)
- [vLLM Deployment Guide](https://docs.vllm.ai/projects/recipes/en/latest/MiniMax/MiniMax-M2.html)
- [Why Did M2 End Up as a Full Attention Model?](https://huggingface.co/blog/MiniMax-AI/why-did-m2-end-up-as-a-full-attention-model)
- [MiniMax-Text-01 Technical Report (arXiv:2501.08313)](https://arxiv.org/abs/2501.08313)
- [MiniMax-M1 Technical Report (arXiv:2506.13585)](https://arxiv.org/abs/2506.13585)
- [vLLM MiniMax-Text-01 PR #13454](https://github.com/vllm-project/vllm/pull/13454)

### Tenstorrent Hardware
- [Wormhole Specifications](https://docs.tenstorrent.com/aibs/wormhole/specifications.html)
- [Galaxy T7000 Specifications](https://docs.tenstorrent.com/systems/t7000/specifications.html)
- [tt-inference-server](https://github.com/tenstorrent/tt-inference-server)
- [tt-metal](https://github.com/tenstorrent/tt-metal)
