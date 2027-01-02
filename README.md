<div align="center">

# MacSeek

**Run DeepSeek-V4.1-Flash (200K context) on 64GB+ Macs.**

From-scratch C++20 / Objective-C++ / Metal 4 inference engine streaming 223–233 GB MoE GGUFs from SSD.

[![Platform](https://img.shields.io/badge/platform-macOS%20·%2064GB%2B%20Macs-000000?logo=apple&logoColor=white)](#requirements)
[![Metal 4](https://img.shields.io/badge/GPU-Metal%204-7b61ff)](#docs)
[![API](https://img.shields.io/badge/API-OpenAI--compatible-10a37f)](#quick-start)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)


</div>

## arnavprabhu's Mac (M5 Pro, 64 GB)

<details>
<summary><b>点击展开 / 收起：机器与基准数据（UD-IQ1_S · 64GB+ Macs）</b></summary>

<br/>

<img src="assets/benchmark.svg" alt="MacSeek on DeepSeek-V4.1-Flash-1214 (64GB+ Macs): 499 tok/s prefill, 26.9 tok/s at 200K depth, up to 44.9 tok/s 0-ULP bit-exact speculative decode" width="860">

### Highlights (64GB+ Macs · DeepSeek-V4.1-Flash-1214 `UD-IQ1_S`)

| Metric | Result |
|---|---:|
| Cold startup (warm shader cache) | **1.5–2.6 s** |
| Prefill (16K / 4K @ 199K depth) | **499 / 427 tok/s** *(7.3× vs llama.cpp at 200K)* |
| Decode @ 31K / 199K depth (warm) | **25.5 / 25.7 tok/s** *(11.8× vs llama.cpp at 200K)* |
| Speculative decode (`MACSEEK_SPEC=8`, 0-ULP bit-exact) | **up to 44.9 tok/s** (CJK/C++), **26.9 tok/s** @ 199K |
| 200K needle-in-a-haystack | **Pass**, bit-identical to non-spec |

- **Streams MoE experts from internal SSD** while keeping dense weights + hot expert arena resident on GPU (zero swap growth).
- **Native Metal 4 kernels** across all GGUF quantizations, built-in 0-ULP speculative decoding, external/in-GGUF Engram, optional `mmproj` vision, state snapshots, and an OpenAI-compatible server + web chat UI.


> 说明：以上为上游 `arnavprabhu/MacSeek` README 中的原始基准数据（`UD-IQ1_S` 量化、64GB+ Mac）；不是本机 `IQ2_XXS` / M1 Max 的测试结果。

</details>

## ideateam's MacBook Pro M1 Max (64 GB)

<details>
<summary><b>点击展开 / 收起：机器与基准数据（IQ2_XXS · M1 Max 64 GB）</b></summary>

<br/>

Fork-specific notes (not upstream support). Last updated 2027-01-02; upstream base `d72e0ae61a38`. The local
PRs #189 (disk conversation prefix snapshots) and #190 (per-request adaptive speculative gating) were merged upstream
on 2027-01-01 with maintainer hardening; the adaptive gate is opt-in upstream (default `0`). Full notes:
[docs/local-m1max-ideateam.md](docs/local-m1max-ideateam.md).

### This machine

| Item | This deployment |
|---|---|
| Hardware | MacBook Pro (M1 Max): 10-core CPU, 24-core GPU, 64 GB unified memory, macOS |
| Internal SSD | about 4.2 GB/s measured locally |
| Model pack | ISTA-DASLab DeepSeek-V4.1-Flash-1214 GSQ-RCO **IQ2_XXS** (241 GB), `$HOME/Documents/Strata/models/deepseek41` |
| Weights | 5.31 GiB dense; MoE experts streamed from SSD |
| Vision | Q8_0 `mmproj` auto-discovered (32 layers, 1024 -> 5120, 0.91 GiB Metal resident) |
| Engram | external standalone IQ4_NL GGUF auto-discovered |
| Expert arena | 36 GiB, 4280 slots, 107 experts/layer = 27.9% coverage, LFU, 8 io threads |

### Server settings (local launcher, not in repo)

| Variable | Value |
|---|---|
| `MACSEEK_MODEL_DIR` | `$HOME/Documents/Strata/models/deepseek41` |
| `MACSEEK_WEIGHTS_MLOCK` | `0` |
| `MACSEEK_ARENA_GB` | `36` |
| `MACSEEK_SPEC` | `6` (default in local launcher; `0` disables speculative decode) |
| `MACSEEK_DEC_COMBINE` | `1` |
| `MACSEEK_QUANT_ALU_LUT` | `1` |
| `MACSEEK_MOE_GROUP` | `64` |
| `MACSEEK_MOE_GROUP_SMALL` / `_SMALL_MAX` | `8` / `1023` |
| `MACSEEK_PF_PREFETCH_MIN` | `128` |
| `MACSEEK_PF_PRED` / `_PRED_MAX_N` / `_PRED_K` | `1` / `1023` / `4` |
| `MACSEEK_MOE_GU_NR` / `_RSG` | `4` / `1` |
| `MACSEEK_SPEC_ADAPT` / `_ADAPT_WARM` | `1` / `2` in local launcher (upstream default `0` = opt-in; merged as PR #190) |
| `MACSEEK_PREFIX_CACHE` | default `1`, dir `$HOME/Library/Caches/MacSeek/prefix`, 1024 MiB / 6 snapshots (merged as PR #189; now upstream) |

API: OpenAI-compatible `/v1` at `http://127.0.0.1:8080/v1` (model `deepseek-v4.1-flash`), `/health`, `/v1/stats`.
Vision is auto-loaded when the `mmproj` GGUF is present.

### Measured performance on this M1 Max (64 GB)

Decode (cjk state at depth 277, arena 36 GiB; bench runs with vision off):

| Test | Result |
|---|---|
| Baseline decode 64 tokens | 7.9–8.4 tok/s (about 119–126 ms/token; expert hit rate ~94%) |
| Speculative K=6, decode 64 | 11.9–12.1 tok/s (1.50–1.54x), 64/64 exact, drafts 50/50; one later run 13.70 tok/s (1.64x) |
| Speculative K=6, decode 128 | 10.9 tok/s (1.35x), 128/128 exact, drafts 99/99 |
| Speculative K=8, decode 128 | 11.26 tok/s (1.38x), 128/128 exact, drafts 105/105 |
| English prose, spec K=6 | 7.49 vs 7.88 base (0.92x), drafts 10/23 — adaptive gating avoids this regression |
| code_python spec K=8 / JSON spec K=6 | about 1.00x (no gain, no loss) |

Prefill (`long_needle_d50_32k` ids from a state at depth 2048 unless noted):

| Test | Result |
|---|---|
| 277 tokens | 17.5–18.8 tok/s |
| 1024 tokens | 39.2–41.5 tok/s |
| 1329 tokens | 41–47 tok/s |
| Long cold prefill | about 65 tok/s (12.5k tokens about 201 s; 59.8k tokens about 913 s) |

Features and other checks:

| Test | Result |
|---|---|
| Prefix snapshot restore after server restart | 343 tokens restored, prefill 17.8 s -> 1.2–1.3 s, identical output |
| State snapshot size | 5.24 MB fixed window state + about 3.2 KB/token (about 200 MB at 60k tokens) |
| `verify-exact K=2` / `K=6` | ORACLE and ROLLBACK both 8/8 exact |
| `MACSEEK_DEC_COMBINE=1` vs `0` | hash-identical on decode 256 @ depth 277, decode 64 @ depth 2048, en_prose, and verify-exact K=6 |
| `MACSEEK_QUANT_ALU_LUT=1` | decode 7.766 -> 8.058 tok/s (3 runs, +3.8%), identical output hash |
| Vision (230-token image prompt) | prefill 12.3 s, decode 8.45 tok/s, image encode 0.76 s |
| HTTP adaptive gating A/B (3 requests each) | CJK 7.73 -> 8.83 tok/s (+14%), English 8.06 -> 8.56 tok/s (+6%) |

### Known limitations on this machine

- `test_arch_hc` T=1024 fused-HC case fails on this M1 Max (it also failed before the local changes); the rest of
  ctest passes except the timing-sensitive test below.
- `test_vision_pipeline` has a wall-clock assertion that can fail under parallel ctest (`-j4`) CPU load; it passes
  when run alone (about 0.32 s).
- `macseek bench` with a short fresh corpus and the default `--prefill 2048` reads past the corpus and aborts;
  use `--prefill 0` (or a longer corpus) for short prompts.
- The server handles one request at a time; a long prefill blocks interactive requests behind it.
- Prefix snapshots only help previously seen text prefixes (text-only; image requests are not saved/restored);
  a brand-new long prompt still needs a full prefill.
- `MACSEEK_DEC_FUSE=1` is hash-identical but slower here (about 7.7 vs 7.9–8.2 tok/s); left off.
- `MACSEEK_DEC_COMBINE=1` was previously known to corrupt output past ~128 tokens on M1 with older builds; on the
  `d72e0ae6` base it is hash-identical locally (tests above), so the workaround was removed. Set it to `0` to revert.
- Build: CMake Release + Ninja with the upstream default `-mcpu=native`; local merged-tree ctest was 56/57 (only
  `test_arch_hc` failing), and 55/57 on the production build with the extra `test_vision_pipeline` timing flake
  under `-j4`.

</details>

## Requirements

- **64GB+ Macs** running **macOS 26+** (Metal 4) with a fast internal SSD and ~240 GB free disk
- Xcode Command Line Tools, CMake ≥ 3.26, Ninja (`brew install cmake ninja ccache`)

## Quick start

```sh
# 0. Check macOS 26+, 64GB+ RAM, build tools, and free disk space (~245 GB)
git clone https://github.com/arnavprabhu/MacSeek.git && cd MacSeek
tools/preflight.sh

# 1. Download DeepSeek-V4.1-Flash-1214 (233 GB, 5 splits; auto-discovered from HF cache or ~/.omlx/models)
pip install -U huggingface_hub
hf download unsloth/DeepSeek-V4.1-Flash-1214-GGUF --include "UD-IQ1_S/*.gguf"

# 2. Build & test (or download a prebuilt tarball from GitHub Releases)
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && ninja -C build
(cd build && ctest)

# 3. Start OpenAI-compatible server + web UI (http://127.0.0.1:8080)
tools/serve.sh
```

Point to a custom model folder with `export MACSEEK_MODEL_DIR="/path/to/splits"` (check with `python3 tools/model_path.py`). Only one process should load the model at a time (`tools/modellock.sh`). For CPU-only builds/tests on Linux, configure with `-DMACSEEK_BUILD_METAL=OFF` and run `ctest -L cpu`.

## Docs

- [SPEC.md](SPEC.md) — architecture, forward pass, memory plan, correctness gates
- [docs/serve.md](docs/serve.md) — HTTP/SSE API, vision (`--mmproj`), web chat UI, security flags
- [docs/speculative.md](docs/speculative.md) — 0-ULP bit-exact speculative decoding (`MACSEEK_SPEC=8`)
- [docs/env.md](docs/env.md) — complete `MACSEEK_*` environment variable reference
- [docs/integration.md](docs/integration.md) — decode, verify, and prefill schedules
- Modules: [store](docs/modules/store.md) · [quant](docs/modules/quant.md) · [attn](docs/modules/attn.md) · [arch](docs/modules/arch.md) · [dec_gpu](docs/modules/dec_gpu.md) · [dec_sync](docs/modules/dec_sync.md) · [tok](docs/modules/tok.md) · [oracle](docs/modules/oracle.md)
- [CONTRIBUTING.md](CONTRIBUTING.md) · Legacy llama.cpp recipe: [legacy/llama-cpp-recipe](legacy/llama-cpp-recipe/README.md)

## License

[MIT](LICENSE) — built on [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai), Unsloth's `UD-IQ1_S` quant, and [llama.cpp](https://github.com/ggml-org/llama.cpp) as correctness oracle/baseline.
