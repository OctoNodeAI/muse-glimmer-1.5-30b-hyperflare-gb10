<div align="center">

# Muse-Glimmer-1.5-30B-NVFP4 · HyperFlare Build & Serve Pack (GB10)

**Reproducible pinned build, SHA-256 verification, and production serve recipes for [`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) + [`NVFP4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) on NVIDIA GB10 (`SM121`, Linux ARM64).**  
**`64.6 tok/s` C1 Code (`low`, pure code `70.6`) · `232.9 tok/s` C6 Math Aggregate · `~20 GiB` Core · `1M` Context × `6` Concurrency (True Batching Fixed)**

[![Precompiled Core](https://img.shields.io/badge/Hugging_Face-OctoNodeAI_Flare_Core-F59E0B?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/OctoNodeAI/Muse-Glimmer-1.5-30B-NVFP4-DFlash2-FLARE)
[![Platform](https://img.shields.io/badge/Platform-NVIDIA_GB10_(SM121)-76B900?style=flat-square&logo=nvidia&logoColor=white)](#prerequisites)
[![Runtime](https://img.shields.io/badge/HyperFlare-v0.8.0-090D16?style=flat-square)](https://github.com/NVIDIA/hyperflare-inference)
[![C1 Code](https://img.shields.io/badge/C1_Code_(low)-64.6_tok%2Fs-087DFF?style=flat-square)](#benchmarks-gb10-tp1)
[![C6 Math](https://img.shields.io/badge/C6_Math-232.9_tok%2Fs_agg-0055FF?style=flat-square)](#benchmarks-gb10-tp1)
[![Core Size](https://img.shields.io/badge/Core_Size-~20_GiB-090D16?style=flat-square)](#quick-pull-no-build-required)
[![Signed](https://img.shields.io/badge/Signed-OctoNodeAI_Ed25519-10B981?style=flat-square)](https://huggingface.co/OctoNodeAI/Muse-Glimmer-1.5-30B-NVFP4-DFlash2-FLARE)
[![License](https://img.shields.io/badge/License-Apache_2.0-087DFF?style=flat-square)](LICENSE)

[Quick Pull](#quick-pull-no-build-required) · [Highlights](#highlights) · [Build from Source](#build-from-source) · [Serve Recipes](#direct-flare-run-serve-recipe) · [Benchmarks](#benchmarks-gb10-tp1) · [中文说明](#中文说明)

</div>

---

## Quick Pull (No Build Required)

Already running `flare-inference >= 0.8.0` on **NVIDIA GB10 (`SM121`)**? Pull the precompiled core directly from Hugging Face *(uploading after final sign-off)*:

```bash
flare models search OctoNodeAI
flare download OctoNodeAI/Muse-Glimmer-1.5-30B-NVFP4-DFlash2-FLARE --gpus 0
```

Official repository: **[`OctoNodeAI/Muse-Glimmer-1.5-30B-NVFP4-DFlash2-FLARE`](https://huggingface.co/OctoNodeAI/Muse-Glimmer-1.5-30B-NVFP4-DFlash2-FLARE)** (`gb10` revision · Ed25519 fingerprint `72819ddfd714f1b6df771d5f320adfeae707b917113ce215f03ca23aedbc8499`).

---

## Highlights

- **Fixes Third-Party `batch=1` Lockup:** Built from pinned **HyperFlare `v0.8.0`** with `B=1/2/4/6/8` packed speculative CUDA graphs (`49` total) + `3` Vision graphs. Verified true concurrent batching from C1 → C2 → C4 → C6 via `/metrics`.
- **Compact `~20 GiB` Native Core:** Exports in **`~33 min`** on GB10; serves **`6 × 1M` shared FP8 KV cache** (`39.0 GiB`) inside a **`68G`** memory budget, leaving **`~50 GiB` free** on a 128 GB DGX Spark / GB10.
- **Zero Unverified Mutations:** Pins exact commit SHAs for `hyperflare-inference`, `hyperflare-blackwell-recipes`, `flashinfer`, target weights (`5` shards), and DFlash-2 assistant (`1` shard), verifying every shard's SHA-256 before export.
- **Full Multimodal & Long-Context Verified:** `1,048,576` context (verified needle-in-a-haystack at `138,800` tokens), 50-layer Vision tower, multi-turn tool calls, and `100%` prefix-cache reuse.

---

## Repository Layout

| File | Purpose |
| --- | --- |
| [`build_and_serve.sh`](build_and_serve.sh) | End-to-end wrapper: `prepare` / `download` / `check` / `export` / `plan` / `serve` / `smoke` |
| [`smoke.py`](smoke.py) | OpenAI-compatible smoke test (`1M` metadata, `reasoning_effort=low`, `enable_thinking=false` check) |
| [`examples/config.toml.example`](examples/config.toml.example) | Server paths & `64G` NVMe prefix-cache template |
| [`examples/muse-glimmer-hyperflare.service.example`](examples/muse-glimmer-hyperflare.service.example) | Production `systemd` unit template (`6` concurrency, `6×1M` shared KV, `68G` budget) |
| [`LICENSE`](LICENSE) / [`NOTICE`](NOTICE) | Apache-2.0 license and upstream attribution |

---

## Pinned Versions

| Component | Repository | Revision |
| --- | --- | --- |
| **Target checkpoint** | [`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) | `10be8b0abc62ea899ac715f7d9ad29517b203604` |
| **DFlash-2 draft** | [`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) | `29586efd3008f8df8f0c6fd573ec283e3cd85e43` |
| **Flare / Ignition** | [`NVIDIA/hyperflare-inference`](https://github.com/NVIDIA/hyperflare-inference) | `v0.8.0` (`73a95ac8c240535f869a648079dcdf17b6620189`) |
| **Recipes** | [`local-inference-lab/hyperflare-blackwell-recipes`](https://github.com/local-inference-lab/hyperflare-blackwell-recipes) | `2bbdfb347d726d26f37083049ef38ed71ca7cbae` |
| **FlashInfer** | [`local-inference-lab/flashinfer`](https://github.com/local-inference-lab/flashinfer) | `5d81c9e41ce3833c0595c03ccec34284ab152c31` |

---

## Prerequisites

- **Hardware**: NVIDIA GB10 (`SM121`, 128 GB unified memory, Linux ARM64 / Ubuntu 24.04)
- **Runtime**: `flare-inference 0.8.0` (`/usr/bin/flare`), CUDA Toolkit 13.0 (`nvcc`), `uv`
- **Build deps**: `liburing-dev libssl-dev protobuf-compiler python3.12-dev ninja-build`

## Build from Source

```bash
# 1. Pin & sync build toolchain
./build_and_serve.sh prepare

# 2. Download pinned weights & verify SHA-256
./build_and_serve.sh download

# 3. Export GB10 HyperFlare Core (~33 min)
./build_and_serve.sh export fp8-k15-c6-1m

# 4. Plan / Serve (6 concurrency, 6×1M shared KV, 68G budget)
./build_and_serve.sh plan  fp8-k15-c6-1m 68G
ACCEPT_LOCAL=1 ./build_and_serve.sh serve fp8-k15-c6-1m 68G

# 5. Smoke test
./build_and_serve.sh smoke
```

## Direct `flare run` Serve Recipe

```bash
flare run OctoNodeAI/Muse-Glimmer-1.5-30B-NVFP4-DFlash2-FLARE \
  --config ./examples/config.toml.example \
  --gpus 0 \
  --host 127.0.0.1 --port 8006 \
  --no-advertise \
  --served-model-name muse-glimmer-1.5-30b \
  --max-concurrency 6 \
  --memory-limit 68G \
  --kv-cache-limit 6291456 \
  --prefix-cache-disk /path/to/work/prefix \
  --prefix-cache-disk-limit 64G
```

- **Thinking Tip:** The official template only accepts `low`, `medium`, `high`, `xhigh` (`enable_thinking: false` is ignored). For fast coding/daily agents, pass **`reasoning_effort: "low"`**.

---

## Benchmarks (GB10, TP1, `68G / 6×1M FP8 KV`)

| Workload | C1 (`reasoning_effort=low`) | C1 (`medium`) | C6 Aggregate |
| --- | ---: | ---: | ---: |
| **Code** | **`64.60 tok/s`** (pure code **`70.63`**, `5.20 tok/step`) | `34.83 tok/s` | **`140.04 tok/s`** |
| **Chinese Prose** | — | `24.22 tok/s` | **`101.63 tok/s`** |
| **Math** | — | `59.43 tok/s` | **`232.90 tok/s`** |

## License

Apache-2.0. Please retain upstream attribution listed in [`NOTICE`](NOTICE).

---

## 中文说明

本仓库提供在 **NVIDIA GB10（`SM121`，Linux ARM64）** 上全锁定、可审计复现编译 **`meta-models/Muse-Glimmer-1.5-30B-NVFP4`**（**HyperFlare `v0.8.0` + DFlash-2 `k=15`**）的完整脚本与生产启动模板。

- **预编译 Core（免编译直接拉取）**：[`OctoNodeAI/Muse-Glimmer-1.5-30B-NVFP4-DFlash2-FLARE`](https://huggingface.co/OctoNodeAI/Muse-Glimmer-1.5-30B-NVFP4-DFlash2-FLARE)（`gb10` 分支 · 正式 `OctoNodeAI` Ed25519 签名 · 约 **`20 GiB`**）
- **核心优势**：根治第三方 Spark Arena `batch=1` 锁死问题，实测真合批（C6 数学总吞吐 **`232.90 tok/s`**，代码 **`140.04 tok/s`**）；`reasoning_effort=low` 单路代码总解码 **`64.60 tok/s`**（纯代码段 **`70.63 tok/s`**）；`68G` 预算跑满 **`6 × 1M` 共享 KV**，128 GB 宿主机余 **`~50 GiB`**。

### 快速复现 / 直接启动

```bash
./build_and_serve.sh prepare
./build_and_serve.sh download
./build_and_serve.sh export fp8-k15-c6-1m
ACCEPT_LOCAL=1 ./build_and_serve.sh serve fp8-k15-c6-1m 68G
./build_and_serve.sh smoke
```

- 生产配置模板见 [`examples/`](examples/)（`config.toml.example`、`systemd` 单元模板）。
- **思考档位提示**：官方模板仅认 `low` / `medium` / `high` / `xhigh`（不支持 `enable_thinking: false`），日常与代码 Agent 推荐显式传 **`reasoning_effort: "low"`**。

---

<div align="center">

Maintained by **[OctoNodeAI](https://huggingface.co/OctoNodeAI)** — Precompiled Blackwell HyperFlare Cores & Reproducible Recipes

</div>
