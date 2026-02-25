# TT-Inference-Server & Tenstorrent Wormhole Hardware Overview

**Date:** 2026-02-25
**Version:** tt-inference-server v0.9.0
**Scope:** Codebase architecture, hardware specifications, and software stack reference

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [System Architecture](#2-system-architecture)
3. [Server Implementations](#3-server-implementations)
4. [Supported Models](#4-supported-models)
5. [API Reference](#5-api-reference)
6. [Configuration & Environment](#6-configuration--environment)
7. [Deployment Patterns](#7-deployment-patterns)
8. [Testing & Quality Assurance](#8-testing--quality-assurance)
9. [Wormhole Hardware Specifications](#9-wormhole-hardware-specifications)
10. [TT-Galaxy Appliance](#10-tt-galaxy-appliance)
11. [Software Stack](#11-software-stack)
12. [Competitor Comparison](#12-competitor-comparison)
13. [References](#13-references)

---

## 1. Project Overview

**tt-inference-server** is a comprehensive inference serving platform for deploying and benchmarking AI models on Tenstorrent hardware. It provides OpenAI-compatible APIs, workflow orchestration for benchmarking and evaluation, and Docker-based deployment across multiple hardware configurations.

- **Repository:** https://github.com/tenstorrent/tt-inference-server
- **License:** Apache-2.0
- **Version:** 0.9.0

### Key Directories

| Directory | Purpose |
|-----------|---------|
| `workflows/` | Workflow orchestration, model specifications, configs |
| `tt-media-server/` | FastAPI inference server for multimodal workloads |
| `tt-vllm-plugin/` | vLLM v1 plugin for TT platform integration |
| `benchmarking/` | Performance measurement tools |
| `evals/` | Accuracy evaluation framework |
| `tests/` | Unit and integration tests |
| `utils/` | Client libraries, prompt generation utilities |
| `scripts/` | Build, release, and utility scripts |
| `docs/` | Documentation including per-model setup guides |

---

## 2. System Architecture

### High-Level Architecture

```
run.py (CLI Entry Point)
  |
  v
workflows/run_workflows.py (Orchestrator)
  |
  +-- Workflow Types (driven by MODEL_SPECS):
  |     Server     --> Docker/Local vLLM or FastAPI server
  |     Benchmarks --> Performance measurement
  |     Evals      --> Accuracy evaluation
  |     Tests      --> Unit/integration tests
  |     Release    --> Full validation pipeline
  |
  +-- Execution Engine:
  |     Python venv (uv package manager)
  |     Docker container orchestration
  |     Environment variable configuration
  |
  +-- Inference Servers (Pluggable):
  |     vLLM (tt-metal fork)       --> LLMs
  |     tt-media-server (FastAPI)  --> Multimodal models
  |     C++ Drogon server          --> Benchmark baseline
  |
  +-- Tenstorrent Hardware:
        tt-metal / TT-NN (core ML framework)
        tt-kmd (kernel mode driver)
        tt-firmware, tt-topology, tt-smi
```

### Request Flow

```
HTTP Request
  --> FastAPI app (main.py)
    --> OpenAI API Router
      --> Model-specific endpoint (e.g., /chat/completions)
        --> ServiceResolver --> BaseService
          --> Scheduler.schedule_request()
            --> Runner Selection (runner_fabric.py):
                  vLLM Runner        --> vLLM process
                  DiT Image Runner   --> TT device
                  Whisper Runner     --> TT device
                  Embedding Runner   --> TT device
              --> TT Device Execution
                --> Result Processing & Formatting
                  --> Streaming or JSON Response
```

---

## 3. Server Implementations

### 3.1 vLLM + tt-vllm-plugin

**Primary server for LLM inference.**

- **Architecture:** vLLM v1 plugin system
- **Location:** `tt-vllm-plugin/`
- **Key Components:**
  - `tt_vllm_plugin/platform.py` -- TT platform registration
  - `tt_vllm_plugin/v1/worker/` -- Worker implementation
  - `tt_vllm_plugin/model_loader/tt_loader.py` -- Model loading
- **Features:**
  - Paged attention with KV cache management
  - Prefix caching for content-addressable block sharing
  - Prefill-only / decode-only batching
  - Sequence preemption support
  - OpenAI-compatible API

### 3.2 tt-media-server (FastAPI)

**Server for multimodal models (image, video, audio, embedding, CNN).**

- **Framework:** FastAPI with async Python
- **Location:** `tt-media-server/`
- **Entry Point:** `main.py` with lifespan management
- **Default Port:** 8000

**Core Components:**

| Component | Location | Purpose |
|-----------|----------|---------|
| Model Services | `model_services/` | LLM, image, audio, video, embedding, CNN, TTS |
| Scheduler | `model_services/scheduler.py` | Request queuing and batching (fifo, priority, batch) |
| OpenAI API | `open_ai_api/` | Endpoint handlers for all modalities |
| Model Runners | `tt_model_runners/` | Factory pattern runner selection |
| Device Manager | `utils/device_manager.py` | TT device allocation |
| Job Manager | `utils/job_manager.py` | Async job lifecycle management |
| Security | `security/` | Bearer token and JWT authentication |

**Model Runners:**

| Runner | File | Purpose |
|--------|------|---------|
| vLLM | `vllm_runner.py` | LLM inference via vLLM |
| DiT | `dit_runners.py` | Diffusion transformers (SD3.5, Flux, etc.) |
| Whisper | `whisper_runner.py` | Speech-to-text |
| SpeechT5 | `speecht5_runner.py` | Text-to-speech |
| Embedding | `embedding_runner.py` | Text embedding models |
| Forge | `forge_runners/` | Torch-compiled / Forge integration |

### 3.3 C++ Drogon Server

**High-performance benchmark baseline with minimal Python overhead.**

- **Language:** C++17
- **Framework:** Drogon (async HTTP)
- **Location:** `tt-media-server/cpp_server/`
- **Build:** CMake 3.26.4+
- **Features:** LLM engine with paged attention, prefix caching, prefill/decode batching, sequence preemption, bearer token auth

---

## 4. Supported Models

### 4.1 Model Categories

**LLMs (40+ models):**
- Llama series: 3.3-70B, 3.2-1B/3B, 3.1-8B/70B
- Qwen series: 2.5-7B/72B, 3-8B/32B
- Deepseek: R1-Distill variants
- Mistral, Gemma, AFM, GPT-OSS (20B, 120B)

**Vision-Language Models (6 models):**
- Llama-3.2-Vision (11B, 90B)
- Qwen2.5-VL series

**Image Generation (8 models):**
- SDXL (base, inpainting), Stable Diffusion 3.5
- Flux.1 (dev, schnell), Qwen-Image, Motif-Image-6B

**Video Models (2):** Mochi-1-Preview, Wan2.2-T2V-A14B

**Audio (1):** Whisper-Large-v3

**TTS (1):** SpeechT5

**Embeddings (6):** BGE-Large-EN-v1.5, Qwen3-Embedding (4B, 8B)

**CNNs (7):** ResNet-50, ViT, EfficientNet, VovNet, etc.

### 4.2 Supported Hardware Devices

| Family | Variants |
|--------|----------|
| Wormhole | N150, N300, N150X4, T3K, Galaxy, Galaxy_T3K |
| Blackhole | P100, P150, P150X4, P150X8 |
| Other | CPU, GPU (for dev/testing) |

### 4.3 Model Status Levels

Models progress through: `EXPERIMENTAL` --> `FUNCTIONAL` --> `COMPLETE` --> `TOP_PERF`

---

## 5. API Reference

### OpenAI-Compatible REST API

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/chat/completions` | POST | Chat completion (preferred) |
| `/completions` | POST | Text completion (legacy) |
| `/images/generations` | POST | Image generation |
| `/audio/transcriptions` | POST | Speech-to-text (Whisper) |
| `/videos/generations` | POST | Video generation |
| `/embeddings` | POST | Text embedding |
| `/health` | GET | Health check |
| `/openapi.json` | GET | OpenAPI schema (dev only) |
| `/docs` | GET | Swagger UI (dev only) |

**Authentication:** Bearer token via `OPENAI_API_KEY` environment variable, JWT via `JWT_SECRET`.

**Streaming:** Server-Sent Events (SSE) for chat/completions endpoints.

---

## 6. Configuration & Environment

### Key Environment Variables

**Hardware / TT-Metal:**

| Variable | Purpose |
|----------|---------|
| `TT_METAL_COMMIT_SHA_OR_TAG` | tt-metal version |
| `TT_VISIBLE_DEVICES` | Device selection |
| `DEVICE_IDS` | Bracket-pair device mapping |
| `WH_ARCH_YAML` | Wormhole architecture config |
| `MESH_DEVICE` | Mesh topology device |
| `ARCH_NAME` | Architecture name (e.g., `wormhole_b0`) |

**vLLM:**

| Variable | Purpose |
|----------|---------|
| `VLLM_USE_V1=1` | Enable v1 architecture |
| `VLLM_TARGET_DEVICE=tt` | Target TT device |
| `VLLM_RPC_TIMEOUT=900000` | RPC timeout (ms) |
| `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1` | Allow long sequences |

**Server:**

| Variable | Purpose |
|----------|---------|
| `SERVICE_PORT` | Port (default 8000) |
| `OPENAI_API_KEY` | Bearer token for auth |
| `JWT_SECRET` | JWT signing secret |
| `ENVIRONMENT` | `development` or `production` |
| `MODEL_RUNNER` | Runner selection |
| `MODEL_SERVICE` | Service mode (llm, image, etc.) |
| `HF_TOKEN` | HuggingFace access token |

### Model Configuration System

- `workflows/model_spec.py` defines `ModelSpec`, `ImplSpec`, `DeviceModelSpec`, `SystemRequirements`
- Model specs expand from templates to device-specific configurations
- `model_specs_output.json` (568 KB) is the generated master specification file
- Benchmark targets: `benchmarking/benchmark_targets/model_performance_reference.json`

---

## 7. Deployment Patterns

### 7.1 Docker Container (Recommended)

```bash
python run.py --model <model> --device <device> --workflow server --docker-server
```

Images hosted at `ghcr.io/tenstorrent/tt-inference-server/`.

### 7.2 Local Server (Development)

```bash
source tt-metal/python_env/bin/activate
python run.py --model <model> --device <device> --workflow server --local-server
```

### 7.3 External Server (Client-Side Workflows)

```bash
SERVICE_PORT=8000 python run.py --model <model> --device <device> --workflow benchmarks --disable-trace-capture
```

### 7.4 Multi-Device Deployment

```bash
python run.py --model Llama-3.1-8B --device N300 --workflow server --docker-server --device-id 0
python run.py --model Llama-3.1-8B --device N300 --workflow server --docker-server --device-id 1
```

### 7.5 Data/Tensor Parallelism

```bash
# Data parallelism
python run.py --model Qwen2.5-72B --device GALAXY --workflow server --docker-server \
  --override-tt-config '{"data_parallel": 16}'

# Tensor parallelism (SDXL)
TP2=true python run.py --model SDXL --device N300 --workflow server
```

### 7.6 Release Workflow

The `--workflow release` pipeline runs in sequence:
1. Evals (accuracy validation)
2. Benchmarks (performance measurement)
3. Spec-Tests (specification compliance)
4. Tests (optional)
5. Reports (comparison and analysis)

---

## 8. Testing & Quality Assurance

### Test Structure

| Location | Type | Purpose |
|----------|------|---------|
| `tests/` | Unit | CLI args, model specs, benchmark configs, workflows |
| `tt-media-server/tests/` | Unit | Scheduler, base service, config |
| `tests/server_tests/` | Integration | End-to-end API tests |
| `stress_tests/` | Load | Large-scale stress testing |
| `evals/` | Accuracy | 20+ evaluation tasks per model |
| `benchmarking/` | Performance | vLLM, GenAI-Perf, AIPerf tools |

### Tools

- **pytest** + **pytest-asyncio** for test execution
- **ruff** for linting and formatting
- **pre-commit** for git hooks
- **lm-eval** harness for accuracy evaluation
- **GenAI-Perf** for benchmarking

### CI/CD

| Workflow | Purpose |
|----------|---------|
| `test-gate.yml` | C++ builds, Python lint/format, model spec validation |
| `spdx-checker.yml` | License compliance (SPDX headers) |
| `on-community-issue.yml` | Automated issue labeling |

### Performance Targets

Models have tiered performance targets: `theoretical` --> `functional` --> `complete` --> `sellable`

---

## 9. Wormhole Hardware Specifications

### 9.1 ASIC Architecture

- **Process Node:** GlobalFoundries 12nm
- **Die Size:** ~670 mm2
- **Die Layout:** 10 x 12 grid of tiles (compute, DRAM, Ethernet, PCIe)
- **Total Tensix Cores:** 80 per ASIC
- **AI Clock:** 1 GHz

### 9.2 Tensix Core Architecture

Each Tensix core contains:

| Component | Description |
|-----------|-------------|
| RISC-V Cores | 5 lightweight 32-bit, in-order, single-issue processors |
| -- Data Movement | 2 cores (NC: data in, B: data out) |
| -- Compute | 3 cores (T0, T1, T2) driving the compute engine |
| Matrix FPU | 2,048 FP multiplies + 2,048 FP additions per cycle |
| SFPU | Vector unit for non-linear functions and special operations |
| ThCon | Scalar unit for scalar operations |
| Local SRAM | ~1.3 MB per core |
| NoC Routers | 2 routers (connected to dual Networks-on-Chip) |

### 9.3 Card Variants

| Specification | n150 (Single ASIC) | n300 (Dual ASIC) |
|---------------|---------------------|-------------------|
| Usable Tensix Cores | 72 | 128 (64 per ASIC) |
| SRAM | 108 MB | 192 MB (96 MB per ASIC) |
| DRAM Type | GDDR6 | GDDR6 |
| DRAM Capacity | 12 GB | 24 GB (12 GB per ASIC) |
| DRAM Bandwidth | 288 GB/s | 576 GB/s |
| Memory Speed | 12 GT/s | 12 GT/s |
| FP8 Performance | 262 TFLOPS | 466 TFLOPS |
| FP16 / BF16 | 74 TFLOPS | 131 TFLOPS |
| Block FP8 | 148 TFLOPS | 262 TFLOPS |
| TDP | 160W | 300W |
| PCIe | 4.0 x16 | 4.0 x16 |

**Supported Data Formats:** FP8, FP16, BF16, FP32 (output), Block FP2/4/8, INT8, INT32 (output), UINT8, TF32, VTF19, VFP32

### 9.4 SKU Pricing

| Variant | Cooling | Price |
|---------|---------|-------|
| n150s | Passive | ~$999 |
| n150d | Active (axial fan) | ~$1,099 |
| n300s | Passive | ~$1,399 |
| n300d | Active (axial fan) | ~$1,449 |

### 9.5 Physical Dimensions

| Variant | Width | Depth | Height |
|---------|-------|-------|--------|
| Active (n150d/n300d) | 52.2 mm | 256 mm | 111 mm |
| Passive (n150s/n300s) | 36 mm | 254 mm | 111 mm |

All cards are 3/4-length PCIe add-in cards. Operating temperature: 0-75C (die).

### 9.6 Interconnect

**On-Chip (NoC):**
- Dual NoC networks: NoC #0 (east/south) and NoC #1 (west/north)
- 32-byte wide connections between tiles
- Acts as a network switch -- eliminates external switch requirements

**External:**
- 3.2 Tbps aggregate Ethernet per chip
- 100 Gb/s full-duplex per Ethernet tile
- 2x Warp 100 Bridge connectors (proprietary 100 Gb Ethernet)
- 2x QSFP-DD 200G Active ports
- PCIe 4.0 x16 host interface
- n300 internal: 200 Gbps chip-to-chip bandwidth

Wormhole chips form a scalable Ethernet mesh without external switches -- each chip routes traffic for its neighbors.

---

## 10. TT-Galaxy Appliance

### 10.1 Overview

The Galaxy is a 32-chip Wormhole server designed for dense, scalable AI compute.

### 10.2 Specifications

| Specification | Value |
|---------------|-------|
| Wormhole Chips | 32 |
| Total Tensix Cores | 2,560 |
| FP8 Compute | 9.3 PetaFLOPS |
| GDDR6 Memory | 384 GB (globally addressable) |
| Total SRAM | ~3.8 GB |
| Internal Mesh Bandwidth | 41.6 Tbps |
| External Ethernet | 3.2 Tbps (16x 200 Gbps QSFP-DD) |
| Mesh Topology | 8 x 4 |
| Power | ~12 kW |

### 10.3 Host System (T7000 Configuration)

| Component | Specification |
|-----------|---------------|
| Platform | SuperMicro A+ Server 4124GS-TNR+ |
| CPUs | 2x AMD EPYC Rome 7352 (24C/48T, up to 3.2 GHz, 155W TDP) |
| Host Memory | 1 TB DDR4-3200 ECC RDIMM (32x 32 GB) |
| Storage | 2x 1 TB NVMe U.2 PCIe 4.0 x4 |
| Host Networking | 2x 1 GbE RJ45, 2x 100 GbE QSFP56, 2x USB 3.0, 1x VGA |
| Interconnect Cables | 16x QSFP-DD Active 200G (8x 2ft + 4x 3ft QSFP-DD 400 GbE) |
| PSU | 2+2 Titanium-rated (1800W at 200-240V) |

### 10.4 Full Rack Configuration

A full Galaxy rack consists of 8 Nebula chassis (each 4U with 32 Wormhole chips):

| Specification | Value |
|---------------|-------|
| Total Wormhole Chips | 256 |
| FP8 Compute | ~74.7 PetaFLOPS |
| Total GDDR6 | >3 TB |
| External Ethernet | 256 Gb |

### 10.5 Target Use Cases

- Dense, scalable AI training and inference
- HPC (High Performance Computing) workloads
- Can subdivide into multiple independent hosts or combine as a single unified processor
- Run multiple independent AI models concurrently

---

## 11. Software Stack

### Stack Hierarchy

```
Application Layer:    tt-inference-server
                      (vLLM serving, FastAPI, Docker deployment)
                      |
Framework Layer:      TT-Forge / TT-Buda
                      (Model compilation from PyTorch, JAX, TensorFlow)
                      |
Operations Layer:     TT-NN
                      (Pre-optimized neural network operations, Python/C++ API)
                      |
Hardware Layer:       TT-Metalium
                      (Bare-metal SDK, RISC-V kernel programming)
                      |
Silicon:              Wormhole / Blackhole Tensix Processors
```

### 11.1 TT-Metalium (Low-Level SDK)

- Bare-metal programming layer with direct hardware access
- Custom C++ kernel development at the RISC-V level
- Explicit memory management and data movement control
- Repository: [tenstorrent/tt-metal](https://github.com/tenstorrent/tt-metal)

### 11.2 TT-NN (Neural Network Operations)

- Pre-optimized operations built on TT-Metalium
- Python and C++ APIs with PyTorch-like familiarity
- Common primitives: matmul, attention, convolutions, etc.
- Part of the tt-metal repository

### 11.3 TT-Forge (Compiler, successor to TT-Buda)

- MLIR-based compiler bridging ML frameworks to TT hardware
- Compiles from PyTorch, JAX, TensorFlow
- Repository: [tenstorrent/tt-forge](https://github.com/tenstorrent/tt-forge)

### 11.4 TT-Buda (Legacy)

- Original high-level SDK (being superseded by TT-Forge)
- PyBuda Python interface
- Supports PyTorch, TensorFlow, ONNX, TFLite
- Repository: [tenstorrent/tt-buda](https://github.com/tenstorrent/tt-buda)

### 11.5 How This Repo Maps to the Stack

The inference server sits at the application layer:
- Uses **vLLM** (Tenstorrent fork) as the LLM inference engine
- Leverages **TT-NN** for optimized model execution
- Uses **TT-Metalium** indirectly through TT-NN operations
- Deploys via **Docker** with model weight download and server orchestration
- **Forge runners** (`tt-media-server/tt_model_runners/forge_runners/`) bridge to the TT-Forge compiler path

---

## 12. Competitor Comparison

| Specification | Wormhole n300 | NVIDIA H100 SXM | NVIDIA A100 |
|---------------|---------------|------------------|-------------|
| Process | GF 12nm | TSMC 4nm | TSMC 7nm |
| FP8 (dense) | 466 TFLOPS | 1,979 TFLOPS | N/A |
| FP16 (dense) | 131 TFLOPS | 1,979 TFLOPS | 312 TFLOPS |
| Memory | 24 GB GDDR6 | 80 GB HBM3 | 80 GB HBM2e |
| Memory BW | 576 GB/s | 3,350 GB/s | 2,039 GB/s |
| TDP | 300W | 700W | 400W |
| Price | ~$1,400 | ~$25,000-40,000 | ~$10,000-15,000 |
| Interconnect | Ethernet mesh | NVLink 4.0 (900 GB/s) | NVLink 3.0 (600 GB/s) |

**Wormhole differentiators:**
- **Price-to-performance ratio** -- significantly lower cost per TFLOP
- **Ethernet-native scaling** -- no proprietary switches, scales horizontally
- **Open architecture** -- RISC-V based, open-source software stack
- Next-generation **Blackhole** chip targets datacenter-competitive performance on advanced process node

---

## 13. References

- [Tenstorrent Wormhole Product Page](https://tenstorrent.com/en/hardware/wormhole)
- [Tenstorrent Galaxy Product Page](https://tenstorrent.com/en/hardware/galaxy)
- [Wormhole Specifications - Official Docs](https://docs.tenstorrent.com/aibs/wormhole/specifications.html)
- [T7000 Galaxy Specifications](https://docs.tenstorrent.com/systems/t7000/specifications.html)
- [Understanding the Tenstorrent Software Stack](https://docs.tenstorrent.com/getting-started/tt-software-stack.html)
- [TT-Metalium Software Page](https://tenstorrent.com/software/tt-metalium)
- [TT-Metal GitHub](https://github.com/tenstorrent/tt-metal)
- [tt-inference-server GitHub](https://github.com/tenstorrent/tt-inference-server)
- [Tenstorrent Launches Wormhole AI Processors - AnandTech](https://www.anandtech.com/show/21482/tenstorrent-launches-wormhole-ai-processors-466-fp8-tflops-at-300w)
- [Community Highlight: Wormhole Part 1 Physicalities](https://tenstorrent.com/en/vision/community-highlight-tenstorrent-wormhole-series-part-1-physicalities)
