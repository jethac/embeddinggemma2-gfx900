# Engineering Log: Packed FP16 (`v_pk_fma_f16`) EmbeddingGemma 2 on AMD Vega 10 (`gfx900`)

> **Goal:** Make `embeddinggemma2.c` (Google EmbeddingGemma 2 — 271M text backbone + 170M SigLIP vision + 300M Conformer audio, unified 768-dim MRL) as fast as possible on an **AMD Radeon Pro WX 8200 / Stadia V320 (`gfx900`, 56 CUs, 8 GiB HBM2)** while holding **`cosine > 0.999`** vs CPU across all 5 modalities (text, image, audio, video, mixed).

## Hardware & Software Baseline

| Component | Spec / Provenance |
|---|---|
| Host | Intel Xeon W-2135 (6C/12T @ 3.70 GHz), 128 GiB RAM, Ubuntu 22.04 |
| GPU | AMD Vega 10 (`gfx900`, **56-CU Vega 56-class** — Google Stadia V320, enumerates as Radeon Pro WX 8200, PCI `1002:6868`, VBIOS `113-D0511100-109`), 56 CUs / 224 SIMDs, wave64, 64 KiB LDS, 8 GiB HBM2, **hard-capped at 170 W TDP in VBIOS** (`power1_cap = power1_cap_max = 170 W`, vs 210–230 W on desktop Vega 56 / WX 8200) for datacenter longevity and thermal stability |
| Measured physical roof | `v_fma_f32`: **8.62 TFLOP/s** · `v_pk_fma_f16`: **18.00 TFLOP/s (2.09×)** · HBM2 read: **417.4 GB/s** · Empty HSA dispatch: **8.1 µs** |
| Vulkan stack | Mesa 23.2.1 RADV (`shaderFloat16=true`, `storageBuffer16BitAccess=true`, `subgroupSize=64`), custom `mesa-radv` (`49a47f1` + `ACO_MADMIX_FORCE=1` patch in `aco_optimizer.cpp`), `Vulkan-Headers 1.4.357`, `shaderc` `glslc` |
| Server & weights | `embeddinggemma2.c` (`47eb4e3`, pinned `llama.cpp` `de7fa0a3c`), `embeddinggemma-2-Q8_0.gguf` (296 MiB) + `mmproj-embeddinggemma-2-Q8_0.gguf` (530 MiB) = **826 MiB total** |
| Accuracy gate | `examples/journey2.py --compare-url http://127.0.0.1:42666 --check-prefixes` (`cosine > 0.999`, finite normalized 128/256/512/768 MRL prefixes) |

### Why `gfx900` Is Unusual for Modern ML Shaders
- Vega 10 (`gfx900`) was AMD's first **Rapid Packed Math** GPU (`v_pk_fma_f16` executes 2× FP16 FMAs per cycle = 18.0 TFLOP/s), **but** it predates `v_dot2_f32_f16` (introduced on Vega 20 `gfx906`) and predates WMMA/MFMA matrix cores (`coopmat`).
- Modern `ggml-vulkan` shaders assume either `coopmat` (RDNA3/4, Turing+), `v_dot2_f32_f16` (`gfx906+`, RDNA2+), or fall back to scalar `dot_product(...)` chains. On `gfx900`, that scalar fallback quietly leaves **2× compute on the table**.
- Embedding workloads are **100% compute-bound prefill/encoder GEMM + attention** (F16 ridge point `18,000 / 417 ≈ 43 tokens`; every image is 260–2,304 tokens), unlike `M=1` autoregressive LLM decode.

---

## Experiment Ledger (Measured End-to-End & Per-Op)

### Summary Progression Table

| Round | Change | `text_short` b=1 | `text_short` b=16 | `text_256` b=8 | `image_256` (e2e) | `audio_3s` (e2e) | Vision `MUL_MAT` peak | Vision `FLASH_ATTN` | Vision `RMS_NORM_ROPE` | Min `journey2` cosine | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **R0: CPU** | `--backend cpu` (Xeon W-2135, AVX2) | 34.3 ms | 362.8 ms (44.1/s) | 2,861.4 ms (2.8/s) | 3,533.6 ms | 260.7 ms | — | — | — | `1.0000` (ref) | Baseline |
| **R1: Stock Vulkan** | `GGML_VULKAN=ON`, system RADV 23.2.1 (`fp16: 1`) | 22.3 ms (1.5×) | 53.4 ms (300/s, 6.8×) | 241.2 ms (33.2/s, 11.9×) | 432.6 ms (8.2×) | 100.3 ms (2.6×) | 6.74 TFLOP/s | 178.8 ms (1.46 TFLOP/s) | 21.9 ms | `0.99964` | **Keep** |
| **R1b: Custom RADV** | `mesa-radv` + `ACO_MADMIX_FORCE=1` (`v_fma_mix_f32`) | — | — | — | 378.6 ms (9.3×) | — | 6.65 TFLOP/s | **107.0 ms (2.44 TFLOP/s)** | 21.7 ms | `0.99964` | **Keep** (`1.67×` FA) |
| **R2a: Packed `mul_mm`** | `mul_mm.comp`: pre-pack adjacent rows into `f16vec2` → **`v_pk_fma_f16`** (`v_fma_f16`: `4096 → 0`) | 20.5 ms (1.7×) | 49.0 ms (327/s, 7.4×) | 214.7 ms (37.3/s, 13.3×) | 353.2 ms (10.0×) | 92.4 ms (2.8×) | **8.27 TFLOP/s** (+24%) | 107.8 ms (2.42 TFLOP/s) | 22.3 ms | `0.99940` | **Keep** |
| **R2b: 0-Spill FA (`Br=4`)** | `ggml-vulkan.cpp`: `reduce_block_rows` for `AMD_GCN` (kills **392 VGPR scratch spills**) | — | — | **207.9 ms (13.8×)** | **343.8 ms (10.3×)** | — | 7.81 TFLOP/s | **90.4 ms (2.88 TFLOP/s)** | 22.4 ms | — | **Keep** |
| **R2c: FA `SHMEM=1`** | `GGML_VK_GCN_FA_SHMEM=1` on `AMD_GCN` | — | — | 233.3 ms | 367.9 ms | — | 8.13 TFLOP/s | 123.5 ms (2.11 TFLOP/s) | 22.1 ms | — | **Reject** (slower) |
| **R3a: Wave64 `rms_norm`** | `rms_norm.comp` `BLOCK_SIZE=64` + `subgroupAdd` (`ne0 <= 64`) | 27.6 ms | **41.3 ms (387/s, 8.8×)** | 238.9 ms | **328.6 ms (10.8×)** | 105.2 ms | 7.94 TFLOP/s | 93.5 ms (2.79 TFLOP/s) | **4.3 ms (5.2×)** | `0.99938` | **Keep** (`-23 ms`) |
| **R3b: `FA_F16ACC=1`** | Packed `f16vec2` QK in stock `flash_attn.comp` (`Br=4`) | 26.8 ms | 41.0 ms | 234.7 ms | 332.8 ms | 107.5 ms | 7.89 TFLOP/s | 95.3 ms (2.74 TFLOP/s) | 4.4 ms | `0.99938` | **Diagnostic** (`Br=4` traffic-bound) |
| **R4a: F16 weights** | Convert 464 `Q8_0` matmul weights → `F16` (`1.41 GiB`) | 26.7 ms | 46.0 ms | 254.0 ms | 339.6 ms | 114.3 ms | 8.27 / 5.22 TFLOP/s | 91.3 ms | 4.3 ms | `0.99963` | **Reject** (`Q8_0` wins) |
| **R4b: `flash_attn_gcn64` v1** | Custom wave64 `Br=128, Bc=16` packed `v_pk_fma_f16` FA-2 (124 VGPRs = 2 waves/SIMD, 0 spills, 4 KiB LDS) | 27.6 ms | 42.7 ms | 232.5 ms | 281.2 ms (12.6×) | 106.1 ms | 8.22 TFLOP/s | **47.3 ms (5.52 TFLOP/s, 3.78×)** | 4.5 ms | `0.99937` | **Keep** (`-46 ms`) |
| **R5a: `fa_gcn64` v2 (4-col)** | 4-col interleaved `f16vec4` accumulators (crossed 128-VGPR cliff → 1 wave/SIMD) | 27.8 ms | 42.0 ms | 247.3 ms | 335.2 ms | 104.3 ms | 8.52 TFLOP/s | 108.3 ms (2.41 TFLOP/s) | 4.3 ms | `0.99940` | **Reject** (VGPR cliff) |
| **R5b: `fa_gcn64` v3 (`dont_unroll`)** | `[[dont_unroll]]` on `c` loop + `f16vec2 s_pk[8]` (lost constant-offset `ds_read_b128`) | 27.1 ms | 40.6 ms (394/s, 8.9×) | 238.5 ms | 297.5 ms | 105.0 ms | 8.34 TFLOP/s | 66.5 ms (3.92 TFLOP/s) | 4.4 ms | `0.99940` | **Reject** (lost `ds_read_b128`) |
| **R5c: `fa_gcn64` v4 (`Bc=8`)** | Full-unroll `Bc=8` (2 KiB LDS) + 2-way `a0,a1` acc | 27.1 ms | 41.8 ms | 214.3 ms | 252.3 ms (14.0×) | 94.3 ms (2.8×) | 8.51 TFLOP/s | 48.2 ms (5.41 TFLOP/s) | 4.1 ms | `0.99937` | **Keep/tie** |
| **R5d: `fa_gcn64` v5 (SMEM)** | Zero-LDS, zero-barrier wave-uniform `s_buffer_load` into SGPRs (`v_pk_fma_f16 v,v,s,v`) | 27.3 ms | 42.3 ms | 238.0 ms | 284.7 ms | 104.8 ms | 8.48 TFLOP/s | 55.3 ms (4.72 TFLOP/s) | 4.4 ms | `0.99937` | **Reject** (sL1 < LDS BW) |
| **R6: `mul_mm` transposed `buf_a_t`** | Store `buf_a` transposed `shared float16_t[BK*(BM+4)]` (emitted 16-bit LDS ops) + restored `fa_gcn64` `Bc=16` + 2-way acc | 28.2 ms | 42.1 ms | 260.8 ms | 286.8 ms | 105.0 ms | 7.73 TFLOP/s | **47.1 ms (5.54 TFLOP/s)** | 4.3 ms | `0.99937` | **Reject `buf_a_t`**, **Keep `fa_gcn64` 2-way** |
| **R7a: Packed `Q8_0` dequant (`BS128`)** | Reverted `buf_a_t`; `mul_mm_funcs.glsl` `Q8_0` uses `f16vec2(v)*d2` (`v_pk_mul_f16`); profiled | 28.0 ms | 41.6 ms (385/s) | 235.5 ms | 283.8 ms | 103.7 ms | 8.26 TFLOP/s | 47.7 ms (5.47 TFLOP/s) | 4.4 ms | **`0.99963`** | **Keep** (higher cosine) |
| **R7b: `BS256` tile (`4` wave64/WG)** | `GGML_VK_GCN_MMQ_BS256=1` (`256,128,128,32,64,64`); profiled | 28.0 ms | 39.8 ms (402/s) | 236.9 ms | 278.9 ms | 104.3 ms | 8.21 TFLOP/s | 47.8 ms (5.46 TFLOP/s) | 4.4 ms | **`0.99963`** | **Keep** (`+4.4%` b16) |
| **R7b Clean (unprofiled)** | Same as R7b, `GGML_VK_PERF_LOGGER=0` | 21.1 ms (1.6×) | 34.4 ms (465/s, 10.6×) | 231.0 ms (12.4×) | 268.9 ms (13.1×) | 92.6 ms (2.8×) | — | — | — | `0.99963` | Superseded by R12 |
| **R8: `mul_mm_gcn_q8` v1** | Ported HSA `H5c` (`128×128×32` DB XOR `uvec4` LDS `Q8_0`) to GLSL; ACO scalarized 32 `f16vec2` PHIs (`127` VGPRs) | 26.3 ms | 81.7 ms | 288.3 ms | 341.6 ms | 200.6 ms | 6.42 TFLOP/s | 46.5 ms | 4.2 ms | `0.99963` | **Diagnostic** (`f16vec2` PHI scalarization) |
| **R9: `uint32` packed PHIs** | Keep 32 accs as `uint32_t` across loop PHIs (`127 → 80` VGPRs) + vectorized `i16vec4` `Q8_0` loads | 27.1 ms | 76.6 ms | 273.7 ms | 333.4 ms | 190.9 ms | 6.62 TFLOP/s | 46.6 ms | 4.1 ms | `0.99963` | **Diagnostic** (`b_v0` branch + `v_cvt` stall) |
| **R10: Branchless + ping-pong** | Clamped branchless `LOAD_TILE`, deferred `f16vec4` cvt, 2-stage ping-pong `ds_read_b128` (`80` VGPRs, `336` copies) | 26.9 ms | 65.2 ms | 257.3 ms | 306.8 ms | 172.8 ms | 7.52 TFLOP/s | 46.7 ms | 4.2 ms | `0.99963` | **Diagnostic** (`nir_opt_sink` + `k4` copies) |
| **R11: Single-BB unrolled K=32** | Unrolled `K=32` (`RUN_K8` ping-pong, `100` VGPRs, `0` spills, `14.2 KiB` code) — kills `k4` PHIs & `nir_opt_sink` | 27.0 ms | 49.6 ms | 229.7 ms | 260.4 ms | 132.2 ms | **10.99 TFLOP/s** | 48.1 ms | 4.3 ms | `0.99963` | **Keep** (`+46%` GEMM) |
| **R12: Gated (`ne11>=256 && nwg>=48`)** | Route large GEMMs (`>=48` WGs) to `mul_mm_gcn_q8` and small `N` (`audio`, `text_short`) to R7 `mul_mm`; clean unprofiled (`BS256`) | 21.2 ms (1.6×) | 34.26 ms (467.0/s, 10.6×) | 217.6 ms (13.1×) | 250.8 ms (14.1×) | 93.7 ms (2.8×) | *(10.93 TFLOP/s)* | *(48.2 ms)* | *(4.3 ms)* | `0.99963` | Superseded by R15 |
| **R13: Cached F16 `B`** | `clamp_to_fp16.comp` (`vec4`) cached on `prealloc_y` + F16-`B` `mul_mm_gcn_q8.comp` (`K=3072`: `8.08 → 9.82 TFLOP/s`) | 20.8 ms | 34.31 ms (466/s) | 220.1 ms | 244.9 ms | 92.4 ms | **11.19 TFLOP/s** | 46.5 ms | 4.0 ms | **`0.99963`** | **Keep** (`-9.2 ms` GPU) |
| **R14: `mul_mm_gcn_bf16` + 1-way `CLAMP` fuse** | Packed `v_pk_fma_f16` BF16 PLE GEMM (`10.0 → 5.45 ms`, `1.84×`) + `CLAMP_MM_CLAMP` `K=1` (`16` down layers fused) | 20.8 ms | 35.07 ms (456/s) | 214.3 ms | 240.1 ms | 93.2 ms | **11.13 TFLOP/s** | 48.3 ms | 4.3 ms | **`0.99963`** | **Keep** (`0.999885` img) |
| **R15: `K=1,2,3` `CLAMP_MM_CLAMP` Fusion (`BS256`, clean)** | Generalized parallel `K=3` (QKV), `K=2` (Gate+Up), `K=1` (Down) fusion — **deletes 192 Vision `CLAMP` dispatches (`22.55 → 2.23 ms`)**, Vision GPU **`143.0 ms` (`2.50×` stock Vk)** | **20.9 ms (1.6×)** | **34.52 ms (463.5/s, 10.5×)** | **202.7 ms (39.5/s, 14.1×)** | **222.4 ms (15.9×)** | **93.9 ms (2.8×)** | **11.35 TFLOP/s** *(incl. clamps)* | **48.4 ms** | **4.3 ms** | **`0.99963`** | **FINAL PRODUCTION WINNER** |
| **R15: `K=1,2,3` (`BS128`, clean)** | Same as R15 with `BS128` small-`N` fallback | **20.5 ms (1.7×)** | **34.51 ms (463.6/s, 10.5×)** | 213.8 ms (37.4/s, 13.4×) | 227.7 ms (15.5×) | **91.4 ms (2.85×)** | **11.35 TFLOP/s** | **48.5 ms** | **4.3 ms** | **`0.99963`** | **FINAL PRODUCTION WINNER** |

---

## Detailed Notes & ISA Disassembly Findings

### R1 → R1b: Initial Vulkan Build & `ACO_MADMIX_FORCE=1`
- Built `embeddinggemma2.c` with `-DGGML_VULKAN=ON`, `Vulkan-Headers 1.4.357`, `shaderc/glslc`, and `nasm` (for `libjpeg-turbo`).
- Backbone, SigLIP vision encoder, and Conformer audio encoder all bound cleanly to `Vulkan0` (`AMD Radeon Pro WX 8200 (RADV VEGA10) | fp16: 1 | warp size: 64 | shared memory: 65536`), with zero CPU graph splits on compute.
- `RADV_DEBUG=shaders` on stock Mesa 23.2.1 showed **`4,096` scalar `v_fma_f16`** across all 6 `mul_mm` shaders (`0` `v_pk_fma_f16`) and **`1,028` `v_mac_f32` + `5,209` `v_cvt_f32_f16`** in Vision `FLASH_ATTN_EXT`.
- Switching to custom `mesa-radv` with `ACO_MADMIX_FORCE=1` folded `v_cvt_f32_f16 + v_mac_f32` into **`v_fma_mix_f32`** (`1,028 → 4` `v_mac_f32`, `1,040` `v_fma_mix_f32`), immediately cutting Vision `FLASH_ATTN_EXT` from **`178.8 ms → 107.0 ms` (`1.67×`)**.

### R2a: Unlocking `v_pk_fma_f16` in `mul_mm.comp`
- **Root cause:** In `dot_product_funcs.glsl`, without `DOT2_F16` (`v_dot2_f32_f16`), `dot_product(FLOAT_TYPEV2, FLOAT_TYPEV2, float16_t)` expands to scalar `fma(a.x, b.x, fma(a.y, b.y, acc))`. Calling it twice in `mul_mm.comp` for `sums[idx].x` and `sums[idx].y` prevented ACO from packing pairs into `v_pk_fma_f16`.
- **Fix:** When `defined(ACC_TYPE_MAX) && !defined(DOT2_F16) && !defined(DATA_A_BF16)`, pre-pack adjacent rows `(2*cr, 2*cr+1)` from `buf_a` into `f16vec2` (`cache_a_pk0..3`) once outside the `WNITER * TN` loop, then accumulate `fma(cache_a_pk*, f16vec2(cache_b.*), acc)`.
- **ISA proof (`RADV_DEBUG=shaders`):**
  - Total scalar `v_fma_f16` across all compiled shaders: **`4,096 → 0`**.
  - `mul_mm` shader `#743`: **`512` `v_pk_fma_f16`**, `0` `v_fma_f16`, `0` scratch spills; inner loop emits `v_pk_fma_f16 v[1], v[24], v[44].xx, v[1]` + `.yy` using native VOP3P `op_sel` broadcast.
  - `MUL_MAT q8_0` (`3072×2304×768`) jumped **`6.65 → 8.27 TFLOP/s` (+24.5%)**; `MUL_MAT f16` (`2304×768×768`) jumped **`3.27 → 4.39 TFLOP/s` (+34.3%)**.

### R2b & R2c: Hunting the 392 VGPR Spills in Vision `FLASH_ATTN_EXT`
- **Root cause:** Disassembly of Vision FA (`shader #729`, `hsk=64, hsv=64, n_rows=2304`) revealed **`392` `scratch_load`/`scratch_store` VGPR spills** because `get_fa_tuning_params_scalar` picked `block_rows = 8` for `row_split == 1` on `AMD_GCN` (`shader #717` with `block_rows = 4` had `0` spills).
- **R2b (`reduce_block_rows` for `AMD_GCN` → `Br=4`):** Vision `FLASH_ATTN_EXT` dropped **`107.8 ms → 90.4 ms` (`2.88 TFLOP/s`)**.
- **R2c (`SHMEM_STAGING=1` on `AMD_GCN`):** Regressed Vision FA from `90.4 ms → 123.5 ms` (`-27%`). **Rejected** — Vega 10 L2 cache + direct global loads outperform explicit LDS K/V staging + barriers on `Br=4`.

### R3–R7: Wave64 `rms_norm`, Custom `flash_attn_gcn64`, and Packed `Q8_0` Dequant
- **`rms_norm_b64` (`R3a`):** Stock `rms_norm.comp` hardcoded `BLOCK_SIZE=512`, leaving 448/512 threads idle on `ne0=64` head norms. Switching to `BLOCK_SIZE=64` + single-wave64 `subgroupAdd` (0 barriers) cut Vision `RMS_NORM_MUL_ROPE` **`22.4 → 4.3 ms` (`5.2×`)** and `RMS_NORM` **`6.6 → 1.6 ms` (`4.0×`)**.
- **`flash_attn_gcn64.comp` (`R4b–R6`):** Replaced stock `Br=4` FlashAttention (576 passes over K/V = 90.4 ms) with a custom wave64 `Br=128, Bc=16` packed `v_pk_fma_f16` FlashAttention-2 shader (2-way `a0,a1` accumulators, `4 KiB` LDS, `100` VGPRs, `0` spills) → Vision `FLASH_ATTN_EXT` dropped **`178.8 ms (1.46 TFLOP/s) → 47.1 ms (5.54 TFLOP/s, 3.78×)`**.
  - Rejected variants: **R5a** (4-col `f16vec4` crossed the 128-VGPR cliff → 1 wave/SIMD → `108.3 ms`), **R5b** (`[[dont_unroll]]` lost constant-offset `ds_read_b128` → `66.5 ms`), **R5d** (zero-LDS `s_buffer_load` scalar L1 is shared across 4 CUs vs per-CU 128 B/cyc LDS → `55.3 ms`).
- **Packed `Q8_0` dequant (`R7`):** In `mul_mm_funcs.glsl`, replacing scalar `Q8_0` scale multiplies with packed `f16vec2(v) * d2` (`v_pk_mul_f16`) raised `journey2.py` cosines across all 5 modalities (`0.99963–0.99988`). `GGML_VK_GCN_MMQ_BS256=1` (`256` threads = 4 wave64s/WG) pushed `text_short` b=16 to `34.4 ms` (`465 emb/s`), while `mul_mm.comp` hit an `8.26–8.51 TFLOP/s` ceiling due to `v_perm_b32` row-pairing inside the K-loop.

---

## Part 2: Bare-Metal HSA (`libhsa-runtime64` + LLVM 22.1.6) Packed-FP16 GEMM (`H1` → `H6`)

To establish the **true physical GEMM ceiling** on `gfx900` without Vulkan/GLSL/ACO constraints, we built a standalone bare-metal HSA GEMM harness (`hsa-gemm/`) targeting `libhsa-runtime64 5.0.0` with **LLVM 22.1.6** (`-target amdgcn-amd-amdhsa -mcpu=gfx900 -mcode-object-version=4 -nogpulib -cl-no-stdinc -O3 -cl-mad-enable`).

### Key Toolchain Discovery: LLVM 22.1.6 COv4 + Hardware `op_sel` Broadcast
`libhsa-runtime64 5.0.0` loads LLVM 22.1.6 COv4 code objects (`*.kd` symbols) natively with zero ROCm stack installed, and LLVM 22 automatically folds `(half2)(bv.x, bv.x)` / `(half2)(bv.y, bv.y)` directly into VOP3P hardware `op_sel` broadcasts with **zero `v_perm_b32` instructions**:
```asm
ds_read_b128 v[0:3], v48
ds_read_b128 v[8:11], v56 offset:8192
s_waitcnt lgkmcnt(5)
v_pk_fma_f16 v43, v0, v8, v43 op_sel_hi:[1,0,1]   ; 2x FP16 FMA with bv.x broadcast
v_pk_fma_f16 v42, v0, v8, v42 op_sel:[0,1,0]      ; 2x FP16 FMA with bv.y broadcast
```

### Zero-Bank-Conflict XOR-Swizzled `128×128×32` LDS Architecture
- **Thread tile:** `WG = 256` threads (`2×2` wave64s of `8×8` threads = `16×16` grid). Each thread computes **`8×8` outputs in `32` `half2` VGPR accumulators** (`32` back-to-back `v_pk_fma_f16` = `128` FLOPs per only `2` `ds_read_b128` instructions).
- **Exact 0-way LDS bank conflicts (write & read) with ZERO padding:**
  - Store A/B transposed `K`-major in `__local uint4 lds_a[2][32][16]` (`32 KiB` double-buffered = `2` WGs/CU = `8` waves/CU).
  - Write (`r_pair = tid >> 2`, `k_blk = tid & 3`): `dst_col = r_pair ^ (k_blk << 3)` → all 32 lanes of each half-wave hit 32 distinct banks (`0..31`).
  - Read (`tx = wx*8 + (lane & 7)`, `ty = wy*8 + (lane >> 3)`): `lds[buf][kk][tx ^ ((kk >> 3) << 1)]` → `8` distinct `tx`s per wave64 read `8` aligned `uint4`s = `32` distinct banks (`0..31`) via hardware broadcast across `ty` (`ds_read_b128`, 0 conflicts).
- **2D L2 Super-Tile WG Swizzling (`grp_m = 8`):** Maps 56 concurrent CUs onto an `8×7` 2D tile footprint instead of a `32×2` ribbon, cutting HBM2 traffic by `~2.3×` via L2 reuse.

### Part 2 HSA Benchmark Ladder (Exact EmbeddingGemma 2 Shapes, HSA Hardware Timestamps, Median / Peak of 11)

| Round / Kernel | VGPRs (Spills) | LDS | Vision MLP up/gate `3072×2304×768` | Vision MLP down `768×2304×3072` | Vision QKV/out `768×2304×768` | Backbone b8 up `2048×2048×512` | Backbone b8 down `512×2048×2048` | Square roof `4096×4096×1024` | Cosine vs FP32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Vulkan R7 baseline (Q8_0)* | *64 (0)* | *16 KiB* | *8.26* | *7.13* | *7.18* | *8.20* | *7.20* | *8.51* | *0.9996–0.9999* |
| **H1:** `128×128×16` SB F16 (`dwordx2`, `ds_read2_b32`) | 80 (0) | 8 KiB | 11.56 | 7.83 | 10.27 | 8.54 | 3.84 | 10.25 | `0.99997–0.999995` |
| **H2:** `128×128×16` DB F16 (full unroll → VGPR cliff) | 172 (0) | 16 KiB | 9.54 | 7.52 | 9.24 | 8.41 | 3.97 | 8.55 | `0.99997–0.999995` |
| **H3b:** `128×128×16` DB F16 (`ds_read_b128`, `w3` cap, L2 swizzle) | 61 (0) | 16 KiB | 12.92 | 8.23 | 11.12 | 10.22 | 4.09 | 11.37 | `0.99997–0.999995` |
| **H3c:** `128×128×32` SB F16 (`global_load_dwordx4` 64B full line) | 79 (0) | 16 KiB | 13.33 | 11.66 | 11.30 | 11.32 | 6.31 | 12.47 | `0.99997–0.999995` |
| **H4a:** `128×128×32` DB F16 (standard row-major `A` & `B`) | 91 (0) | 32 KiB | **13.63** *(14.44 peak)* | **12.52** *(13.34 peak)* | **12.61** | **12.04** | 6.84 | **12.79** *(13.92 peak)* | `0.99997–0.999995` |
| **H5a:** `64×64×32` Single-Wave64 F16 (zero `s_barrier`) | 119 (0) | 8 KiB | 12.95 | 9.83 | 12.16 | 10.12 | 4.70 | 11.81 | `0.99997–0.999995` |
| **H5b:** `128×128×32` DB **Pre-repacked F16** (`ds_write_b128`, 0 perm A) | 90 (0) | 32 KiB | **13.91** *(14.70 peak)* | **13.67** *(14.43 peak)* | **12.74** | **12.71** | 8.42 | **13.36** *(14.50 peak)* | `0.99997–0.999995` |
| **H5c:** `128×128×32` DB **Direct GGUF `Q8_0`** (zero weight repack) | 102 (0) | 32 KiB | **12.17** | **12.43** | **11.35** | **10.83** | 7.31 | **11.59** | `0.999957–0.999982` |
| **H6a:** `128×128×32` DB **Pre-repacked SOA `Q8_0`** (`dwordx4` `qs`) | 100 (0) | 32 KiB | **12.68** *(13.55 peak)* | **12.88** *(13.57 peak)* | **12.26** | **11.73** | 7.88 | **12.11** | `0.999957–0.999982` |
| **H6b:** `128×128×32` DB **Split-K Repacked F16** (`SK=4` on `512×2048`) | 90 (0) | 32 KiB | 13.67 *(14.75 peak)* | 12.63 *(SK=2)* | 10.01 *(SK=2)* | 12.48 | **9.60** *(10.70 peak, SK=4)* | **13.37** *(14.55 peak)* | **`0.999995`** *(SK=4)* |

**Hardware roof analysis:** Under the card's **170 W TDP cap** (`power1_cap = 170000000`, `pp_dpm_sclk` up to `1500 MHz`), sustained pure `v_pk_fma_f16` measures **`18.00 TFLOP/s`**. Our `H5b`/`H6b` kernels reach **`14.75 TFLOP/s` peak (82% of roof) / `13.91 TFLOP/s` sustained (77% of roof)** on real FP32-output GEMMs, and direct unmodified GGUF `Q8_0` (`H5c`) reaches **`12.43 TFLOP/s`** (`1.74×` Vulkan R7) with zero weight repacking.

---

## Part 3: Bringing `H5c` Into Zero-Copy Vulkan/RADV (`mul_mm_gcn_q8.comp`, R8 → R12)

To avoid PCIe copies or rebuilding the entire vision/audio/backbone compute graph in HSA, we ported `H5c`'s exact `128×128×32` double-buffered XOR-swizzled `uvec4` LDS `Q8_0` algorithm directly into `ggml-vulkan` (`vulkan-shaders/mul_mm_gcn_q8.comp`), running zero-copy alongside `flash_attn_gcn64` and `rms_norm_b64`.

### Three RADV/ACO Compiler Battles (and Exact Fixes)
1. **R8 (`6.42 TFLOP/s`, `127` VGPRs) — NIR/ACO `f16vec2` Loop PHI Scalarization:**
   - Even though ACO emitted `ds_read_b128` and `v_pk_fma_f16 ... .xx/.yy`, NIR scalarized all 32 `f16vec2` loop-carried accumulators into **64 16-bit sub-VGPR PHIs**, forcing a `p_create_vector` before **every single `v_pk_fma_f16`** and doubling VGPR pressure (`127` VGPRs).
   - **Fix (R9):** Store all 32 accumulators as packed `uint32_t` across loop PHIs (`unpackFloat2x16` / `packFloat2x16`). VGPRs immediately dropped **`127 → 80`**, killing every inner `p_create_vector`.
2. **R9–R10 (`6.62 → 7.52 TFLOP/s`, `80` VGPRs, `336` copies) — Serialized `buffer_load` Stalls + `nir_opt_sink`:**
   - First, `if (b_v0)` + immediate `f16vec4(data_b[...])` in `LOAD_TILE` forced 4 divergent branches with immediate `s_waitcnt vmcnt(0)` stalls before `COMPUTE_TILE`. Making `LOAD_TILE` branchless (clamped row indices + deferred `f16vec4` conversion) + 2-stage register ping-pong `ds_read_b128` jumped `6.62 → 7.52 TFLOP/s`.
   - Inspecting ACO's basic blocks (`BB4` vs `BB8` vs `BB9`) caught TWO smoking guns: (a) `nir_opt_sink` sank all 4 `B` `buffer_load_dwordx4`s and both `d` `buffer_load_ushort`s **past** the inner `for (uint k4)` loop into `BB9` (killing prefetch overlap), and (b) `packFloat2x16` at the `k4` back-edge emitted **256 `p_create_vector` / `p_extract_vector` copies per K=32 tile** (`336/1198 = 28%` of all instructions).
3. **R11–R12 (`10.99 TFLOP/s`, `100` VGPRs, `0` spills, `14.2 KiB` code) — Single-BB Unrolled `K=32` + Workgroup Gate:**
   - Fully unrolling `K=32` into `4 × RUN_K8` ping-pong blocks inside a single basic block put `LOAD_TILE`, all `1,024` `v_pk_fma_f16`s, and `WRITE_TILE` in the **same BB** — eliminating all inner-loop PHIs and stopping `nir_opt_sink` cold.
   - `MUL_MAT q8_0` (`3072×2304×768`) vaulted **`7.52 → 10.99 TFLOP/s` (+46% in one edit)**, `768×2304×768` vaulted **`6.57 → 9.38 TFLOP/s`**, `768×2304×3072` vaulted **`6.26 → 8.17 TFLOP/s`**, and total Vision GPU time dropped to **`168.0 ms`** (`2.13×` faster than stock Vulkan `357 ms`).
   - Gating `mul_mm_gcn_q8` to `ne11 >= 256 && ((ne01 >> 7) * ((ne11 + 127) >> 7)) >= 48` kept small-`N` batches (`text_short` b=16, `audio_3s`) on our tuned R7 shader while routing every large Vision/Backbone GEMM to `mul_mm_gcn_q8`.

---

## Part 4: R13 → R15 — Cached F16 `B`, Packed `BF16`, and `K=1,2,3` Parallel `CLAMP_MM_CLAMP` Graph Fusion

Full op-by-op profiling (`GGML_VK_PERF_LOGGER=1`) after R12 exposed three more bottlenecks:

1. **R13 — Cached F16 `B` (`clamp_to_fp16.comp` + F16-`B` `mul_mm_gcn_q8.comp`):**
   - Reading `B` in FP32 cost `2×` HBM2 bandwidth + `16` `v_cvt_f16_f32` per K-tile + `8` extra VGPRs. Adding a `vec4` `clamp_to_fp16.comp` cached on `ctx->prealloc_y` (keyed by `(src1, cmin, cmax)`) cut Vision MLP down (`768×2304×3072`) from `8.08 → 9.82 TFLOP/s` (`21.5 → 17.7 ms`), pushed Vision MLP up/gate to **`11.19 TFLOP/s`**, and shaved `7.2 ms` off Backbone `MUL_MAT q8_0`.
2. **R14 — Packed `v_pk_fma_f16` `BF16` GEMM (`mul_mm_gcn_bf16.comp`):**
   - Gemma 2's per-layer-input projection (`MUL_MAT bf16 m=12288 n=N k=512`) was stored in `BF16` and fell back to scalar FP32 (`10.03 ms` @ `2.85 TFLOP/s` on `text_256` b=8). Cloning our `128×128×32` `uvec4` LDS shader for `BF16` cut it to **`5.45 ms`** (`1.84×`) while keeping `journey2.py` cosines `0.99963–0.999885`.
3. **R15 — Parallel `K=1,2,3` `CLAMP_MM_CLAMP` Graph Fusion:**
   - Gemma 4 Vision (`gemma4v.cpp::build_mm`) wraps every linear layer in `CLAMP(x) → MUL_MAT(w, clamped) → CLAMP(out)`, generating **226 scalar 4B/thread `CLAMP` dispatches (`22.55 ms` = 13.4% of Vision GPU)**.
   - Inspecting the actual `cgraph` revealed `ggml` orders parallel branches by depth: Q/K/V appears as **`3×CLAMP → 3×MUL_MAT → 3×CLAMP`** (9 nodes), Gate/Up appears as **`2×CLAMP → 2×MUL_MAT → 2×CLAMP`** (6 nodes), and Down appears as **`CLAMP → MUL_MAT → CLAMP`** (3 nodes).
   - Implementing generalized `ggml_vk_can_fuse_clamp_mm_clamp_k(ctx, cgraph, i, K)` for `K ∈ {3, 2, 1}` using `ggml_can_fuse_subgraph` fused **all 192 Q/K/V, Gate/Up, and Down clamps** directly into `clamp_to_fp16` (cached across shared `x`) + `mul_mm_gcn_q8`'s epilogue `clamp(..., p.out_min, p.out_max)`:
     - Standalone `CLAMP` dropped **`226 calls (22.55 ms) → 34 calls (2.23 ms)` (`-20.3 ms`)**.
     - Q/K/V (`48` matmuls + `96` clamps): **`16.76 ms`** (down from `28.3 ms` combined).
     - Gate/Up (`32` matmuls + `64` clamps): **`30.64 ms`** (**`11.35 TFLOP/s` effective including all 64 clamps**).
     - **Total Vision GPU time dropped `357 ms` (stock Vulkan) → `168 ms` (R12) → `143.0 ms` (R15) — `2.50×` faster than stock Vulkan.**

### Final Verified End-to-End Results (R15 Clean Unprofiled)
- **`image_256` (e2e):** `3,533.6 ms` (CPU) → `432.6 ms` (stock Vulkan) → **`222.4 ms` (`15.9×` CPU / `1.95×` stock Vulkan; Vision GPU `357 → 143.0 ms` = `2.50×`)**
- **`text_256` b=8 (e2e):** `2,861.4 ms` (CPU, 2.8/s) → `241.2 ms` (stock Vulkan) → **`202.7 ms` (`39.5 emb/s`, `14.1×` CPU / `1.19×` stock Vulkan)**
- **`text_short` b=16 (e2e):** `362.8 ms` (CPU, 44.1/s) → `53.4 ms` (stock Vulkan) → **`34.5 ms` (`463.6 emb/s`, `10.5×` CPU / `1.55×` stock Vulkan)**
- **`audio_3s` (e2e):** `260.7 ms` (CPU) → `100.3 ms` (stock Vulkan) → **`91.4 ms` (`2.85×` CPU)**
- **`text_short` b=1 (e2e):** `34.3 ms` (CPU) → `22.3 ms` (stock Vulkan) → **`20.5 ms` (`1.67×` CPU)**
- **`journey2.py` 5-modality cosine vs CPU (all MRL prefixes 128/256/512/768 PASS):** `text 0.999756`, `image 0.999885`, `audio 0.999631`, `video 0.999833`, `mixed 0.999810`.
