# Local deployment notes — ideateam's M1 Max 64 GB fork

This document describes the actual machine and deployment behind `ideateam/MacSeek`. It is fork-specific and not part of upstream support.

- Last updated: 2027-01-02
- Upstream base: `arnavprabhu/MacSeek` `d72e0ae61a38bf64d32e16c602055434159799e9`

## Hardware

- MacBook Pro (M1 Max): 10-core CPU, 24-core GPU, 64 GB unified memory, macOS.
- Internal SSD (about 4.2 GB/s measured in local runs).
- Model: ISTA-DASLab **DeepSeek-V4.1-Flash-1214 GSQ-RCO IQ2_XXS** GGUF pack (241 GB), located at
  `$HOME/Documents/Strata/models/deepseek41`. Dense weights are 5.31 GiB; MoE experts are streamed from the SSD.
- Vision: Q8_0 `mmproj` auto-discovered (32 layers, 1024 -> 5120, 0.91 GiB Metal resident).
- Engram: external standalone IQ4_NL GGUF auto-discovered.
- Expert arena: 36 GiB (4280 slots, 107 experts/layer = 27.9% coverage, LFU, 8 io threads).

## Source state

`main` of this fork tracks upstream `d72e0ae61a38`. The two PRs from this deployment were merged upstream on
2027-01-01 and are part of the current base (maintainers hardened both):

- **PR #189** — `feat(server): persist conversation prefix snapshots to disk for fast restarts`
  (`MACSEEK_PREFIX_CACHE*`; upstream now binds snapshots to model config / GGUF weights / tokenizer identity and adds
  CPU tests).
- **PR #190** — `perf(server): gate speculative decoding per request by measured decode baseline`
  (`MACSEEK_SPEC_ADAPT*`; upstream made the gate **opt-in, default 0**, with a more conservative window: last 8 spec
  steps, >=6 samples, >20% slower). The local launcher sets `MACSEEK_SPEC_ADAPT=1` to keep it enabled here.

Earlier PRs #102 (3D block-diagonal verify fix), #103 (vision Q8_0) and #104 (short-chunk prefill tuning) were also
merged upstream.

## Server deployment

The local launcher (kept outside the repository) starts `macseek serve --host 127.0.0.1 --port 8080`
with these production settings:

| Variable | Value |
|---|---|
| `MACSEEK_MODEL_DIR` | `$HOME/Documents/Strata/models/deepseek41` |
| `MACSEEK_WEIGHTS_MLOCK` | `0` |
| `MACSEEK_ARENA_GB` | `36` |
| `MACSEEK_SPEC` | `6` (default now; set `0` to disable speculative decoding) |
| `MACSEEK_DEC_COMBINE` | `1` |
| `MACSEEK_QUANT_ALU_LUT` | `1` |
| `MACSEEK_MOE_GROUP` | `64` |
| `MACSEEK_MOE_GROUP_SMALL` / `_SMALL_MAX` | `8` / `1023` |
| `MACSEEK_PF_PREFETCH_MIN` | `128` |
| `MACSEEK_PF_PRED` / `_PRED_MAX_N` / `_PRED_K` | `1` / `1023` / `4` |
| `MACSEEK_MOE_GU_NR` / `_RSG` | `4` / `1` |
| `MACSEEK_SPEC_ADAPT` / `_ADAPT_WARM` | `1` / `2` (local launcher; upstream default is `0` = opt-in) |
| `MACSEEK_PREFIX_CACHE` | default `1` (directory `$HOME/Library/Caches/MacSeek/prefix`, 1024 MiB / 6 snapshots) |

API: OpenAI-compatible `/v1` on `http://127.0.0.1:8080/v1` (model id `deepseek-v4.1-flash`), health at `/health`,
live state at `/v1/stats`. Vision is auto-loaded when the `mmproj` GGUF is present.

## Measured performance (M1 Max 64 GB)

Decode (cjk state at depth 277, arena 36 GiB, vision off for bench runs):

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

Features:

| Test | Result |
|---|---|
| Prefix snapshot restore after server restart | 343 tokens restored, prefill 17.8 s -> 1.2–1.3 s, identical output |
| State snapshot size | 5.24 MB fixed window state + about 3.2 KB/token (about 200 MB at 60k tokens) |
| `verify-exact K=2` / `K=6` | ORACLE and ROLLBACK both 8/8 exact |
| `MACSEEK_DEC_COMBINE=1` vs `0` | hash-identical on decode 256 @ depth 277, decode 64 @ depth 2048, en_prose, and verify-exact K=6 |
| `MACSEEK_QUANT_ALU_LUT=1` | decode 7.766 -> 8.058 tok/s (3 runs, +3.8%), identical output hash |
| Vision (230-token image prompt) | prefill 12.3 s, decode 8.45 tok/s, image encode 0.76 s |
| HTTP adaptive gating A/B (3 requests each) | CJK 7.73 -> 8.83 tok/s (+14%), English 8.06 -> 8.56 tok/s (+6%) |

## Known limitations and local quirks

- `test_arch_hc` T=1024 fused-HC case fails on this M1 Max (it also failed before the local changes); all other
  ctest cases pass except the timing-sensitive test below.
- `test_vision_pipeline` has a wall-clock assertion that can fail under parallel ctest (`-j4`) CPU load; it passes
  when run alone (about 0.32 s).
- `macseek bench` with a short fresh corpus and the default `--prefill 2048` reads past the corpus and aborts;
  use `--prefill 0` (or provide a longer corpus) for short prompts.
- The server handles one request at a time; a long prefill blocks interactive requests behind it.
- Prefix snapshots only help previously seen text prefixes (text-only; image requests are not saved/restored);
  a brand-new long prompt still needs a full prefill.
- `MACSEEK_DEC_FUSE=1` is hash-identical but slower on this machine (about 7.7 vs 7.9–8.2 tok/s); left off.
- `MACSEEK_DEC_COMBINE=1` was previously known to corrupt output past ~128 tokens on M1 with older builds.
  With the `d72e0ae6` base it is verified hash-identical locally in the tests above, so the M1 workaround was
  removed; set `MACSEEK_DEC_COMBINE=0` to revert.
- Build: CMake Release + Ninja with the upstream default `-mcpu=native`; the local test-machine ctest results were
  56/57 on the merged test tree (only `test_arch_hc` failing) and 55/57 on the production build with the extra
  `test_vision_pipeline` timing flake under `-j4`.
