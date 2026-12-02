# EmbeddingGemma 2 on AMD Vega 10 (`gfx900`) — Packed FP16 (`v_pk_fma_f16`) Vulkan & Bare-Metal HSA

Custom **`ggml-vulkan` GLSL compute shaders**, **Mesa RADV ACO patch**, and **bare-metal HSA + LLVM 22 packed-FP16 GEMM kernels** unlocking **AMD Vega 10 (`gfx900`)** — specifically benchmarked on a **56-CU Vega 56-class Stadia V320 / Radeon Pro WX 8200** (`1002:6868`, 8 GiB HBM2, firmware-capped at **170 W** for datacenter longevity and thermal stability) — for multimodal **EmbeddingGemma 2** (`embeddinggemma2.c`: 271M text backbone + 170M SigLIP vision + 300M Conformer audio, unified 768-dim MRL).

> **Headline results (verified `cosine = 0.99963–0.999885` vs CPU across all 5 modalities & 128/256/512/768 MRL prefixes):**
> - **Image embedding (`image_256` e2e):** `3,533.6 ms` (Xeon CPU) → `432.6 ms` (stock Vulkan) → **`222.4 ms`** (**`15.9×` CPU / `1.95×` stock Vulkan**; Vision GPU **`357 → 143.0 ms` = `2.50×`**)
> - **Batched passages (`text_256` b=8 e2e):** `2,861.4 ms` (2.8/s CPU) → `241.2 ms` (stock Vulkan) → **`202.7 ms`** (**`39.5 emb/s`, `14.1×` CPU**)
> - **Batched short queries (`text_short` b=16 e2e):** `362.8 ms` (44.1/s CPU) → `53.4 ms` (stock Vulkan) → **`34.5 ms`** (**`463.6 emb/s`, `10.5×` CPU / `1.55×` stock Vulkan**)
> - **Vision `FLASH_ATTN_EXT`:** `178.8 ms (1.46 TFLOP/s)` → **`48.4 ms (5.4–5.6 TFLOP/s, 3.7×)`**
> - **Vision `MUL_MAT q8_0` (Vulkan zero-copy, incl. fused clamps):** `6.65 TFLOP/s` → **`11.35 TFLOP/s`**
> - **Bare-metal HSA GEMM ceiling (`libhsa-runtime64` + LLVM 22, zero ROCm):** **`14.75 TFLOP/s` peak / `13.91 TFLOP/s` sustained** (**77–82% of the card's 170 W-throttled `18.00 TFLOP/s` physical roof!**) and **`12.43 TFLOP/s`** directly on unmodified GGUF `Q8_0` weights.

---

## Target Hardware

<p align="center">
  <table>
    <tr>
      <td align="center" width="58%">
        <img src="assets/radeon-pro-v320.jpg" alt="AMD Radeon Pro V320 (Google Stadia Vega 10 gfx900 GPU)" width="460" /><br />
        <em>AMD Radeon Pro V320 — 56-CU Vega 56-class Vega 10 (<code>gfx900</code>), 8 GiB HBM2, firmware-capped at 170 W.</em>
      </td>
      <td align="center" width="42%">
        <img src="assets/radeon-pro-v320-comic.png" alt="Waking up a retired Radeon Pro V320 to run AI workloads" width="300" /><br />
        <em>Waking up a retired Stadia GPU for AI duty (original comic: <a href="https://x.com/alexkrokus">x.com/alexkrokus</a>).</em>
      </td>
    </tr>
  </table>
</p>

The test GPU is an **AMD Radeon Pro V320** (Google Stadia GPU) — a datacenter **Vega 56-class** Vega 10 (`gfx900`) board that enumerates on Linux as **AMD Radeon Pro WX 8200** (`1002:6868`, subsystem `1002:0a0c`, VBIOS `113-D0511100-109`):

| Property | Spec |
|---|---|
| Architecture / ISA | AMD Vega 10 (`gfx900`, GCN 5.0, wave64, 64 KiB LDS/CU) |
| Compute Units | **56 CUs** (224 SIMDs, 3,584 stream processors — identical CU count to RX Vega 56 / Radeon Pro WX 8200) |
| Memory | **8 GiB HBM2** (measured sustained read bandwidth: **417.4 GB/s**) |
| Power Cap | **170 W hard VBIOS cap** (`power1_cap = power1_cap_default = power1_cap_max = 170 W`, vs 210–230 W on desktop Vega 56 / WX 8200) — dialed down for datacenter longevity and thermal stability |
| Clocks & Measured Roof | DPM ceiling `1,500 MHz` (`21.5 TFLOP/s` nominal FP16); under the 170 W cap, sustained all-CU microbenchmarks settle at **`18.00 TFLOP/s`** (`v_pk_fma_f16`) and **`8.62 TFLOP/s`** (`v_fma_f32`) |

*(All shaders and patches target `gfx900` generally and apply equally to RX Vega 56, RX Vega 64, Vega Frontier Edition, Radeon Pro WX 8200/9100, Instinct MI25, and Stadia V320 — uncapped 64-CU Vega 64 / MI25 cards will scale proportionally higher.)*

---

## Why `gfx900` Leaves 2×+ Performance on the Table in Stock `ggml-vulkan`

Vega 10 (`gfx900`) was AMD's first **Rapid Packed Math** GPU (`v_pk_fma_f16` executes 2× FP16 FMAs per cycle = **18.00 TFLOP/s** measured at 170 W TDP vs **8.62 TFLOP/s** FP32), **but** it predates both `v_dot2_f32_f16` (`gfx906+`) and WMMA/MFMA matrix cores (`coopmat`).

Stock `ggml-vulkan` shaders assume either `coopmat`, `v_dot2_f32_f16`, or fall back to scalar `dot_product(...)` chains. On `gfx900`:
1. **`mul_mm.comp`** emitted **`4,096` scalar `v_fma_f16`** and **`0` `v_pk_fma_f16`** instructions.
2. **`flash_attn.comp`** suffered **`392` VGPR scratch spills**, `5,209` `v_cvt_f32_f16` converts, and `Br=4` (576 passes over K/V = `178.8 ms` @ `1.46 TFLOP/s`).
3. **`rms_norm.comp`** hardcoded `BLOCK_SIZE=512`, leaving 448/512 threads idle on `head_dim=64` norms (`22.4 ms`).
4. **Gemma 4 Vision `CLAMP` wrappers** emitted **226 standalone scalar `CLAMP` dispatches (`22.55 ms`)** around every Q/K/V, Gate/Up, and Down matmul.

---

## End-to-End Speedups (`R0` → `R15`)

Measured on Intel Xeon W-2135 (6C/12T) + AMD Radeon Pro WX 8200 / Stadia V320 (`gfx900`, 56 CUs, 8 GiB HBM2, 170 W cap), `embeddinggemma-2-Q8_0.gguf` + `mmproj-embeddinggemma-2-Q8_0.gguf` (`826 MiB` total).

| Milestone | `text_short` b=1 | `text_short` b=16 | `text_256` b=8 | `image_256` (e2e) | `audio_3s` (e2e) | Vision `MUL_MAT` | Vision `FLASH_ATTN` | Min `journey2` cosine |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **R0: CPU (AVX2)** | 34.3 ms | 362.8 ms (44.1/s) | 2,861.4 ms (2.8/s) | 3,533.6 ms | 260.7 ms | — | — | `1.0000` (ref) |
| **R1: Stock Vulkan (RADV 23.2)** | 22.3 ms | 53.4 ms (300/s) | 241.2 ms (33.2/s) | 432.6 ms | 100.3 ms | 6.74 TFLOP/s | 178.8 ms (1.46 TFLOP/s) | `0.99964` |
| **R1b: + `ACO_MADMIX_FORCE=1`** | — | — | — | 378.6 ms | — | 6.65 TFLOP/s | 107.0 ms (2.44 TFLOP/s) | `0.99964` |
| **R7b: + `v_pk_fma_f16` `mul_mm`, `flash_attn_gcn64`, `rms_norm_b64`** | 21.1 ms | 34.4 ms (465/s) | 231.0 ms (34.6/s) | 268.9 ms | 92.6 ms | 8.26 TFLOP/s | 47.8 ms (5.46 TFLOP/s) | `0.99963` |
| **R12: + `mul_mm_gcn_q8` (`128×128×32` XOR LDS, single-BB)** | 21.2 ms | 34.3 ms (467/s) | 217.6 ms (36.8/s) | 250.8 ms | 93.7 ms | 10.93 TFLOP/s | 48.2 ms (5.41 TFLOP/s) | `0.99963` |
| **R15: + Cached F16 `B`, `mul_mm_gcn_bf16`, `K=1,2,3` `CLAMP_MM_CLAMP` fusion** | **20.9 ms (1.6×)** | **34.5 ms (463.5/s, 10.5×)** | **202.7 ms (39.5/s, 14.1×)** | **222.4 ms (15.9×)** | **93.9 ms (2.8×)** | **11.35 TFLOP/s** | **48.4 ms (5.40 TFLOP/s)** | **`0.99963`** *(img `0.999885`)* |

*(R15 with `BS128` small-N fallback also hits `20.5 ms` on `text_short` b=1 and `91.4 ms` on `audio_3s`.)*

---

## Key Technical Innovations

### 1. Zero-Copy `128×128×32` Double-Buffered XOR-Swizzled `uvec4` LDS GEMM (`mul_mm_gcn_q8.comp` & `mul_mm_gcn_bf16.comp`)
- **0-way LDS bank conflicts on both write and read with 0 padding:** `shared uvec4 lds_a[2][32][16]` (`32 KiB` = 2 WGs/CU = 8 wave64s/CU), written with `col = row_pair ^ (k_blk << 3)` and read via `ds_read_b128` with `tx ^ ((kk >> 3) << 1)`.
- **Three RADV/ACO compiler traps solved cleanly in GLSL:**
  1. **NIR `f16vec2` PHI scalarization (`127 → 80` VGPRs):** Keep all 32 thread-tile accumulators packed as `uint32_t` across loop PHIs (`unpackFloat2x16`/`packFloat2x16`), killing every inner-loop `p_create_vector`.
  2. **Branchless clamped `LOAD_TILE` + 2-stage register ping-pong:** Eliminates 4 serialized `s_waitcnt vmcnt(0)` stalls.
  3. **Single-BB unrolled `K=32` (`4 × RUN_K8`, `100` VGPRs, `0` spills, `14.2 KiB` code):** Stops `nir_opt_sink` from sinking `B` global loads past the inner K loop and eliminates 256 `p_create_vector` copies per tile (`7.52 → 10.99 TFLOP/s` in a single edit!).
- **Cached FP16 `B` (`clamp_to_fp16.comp`) + Generalized `K ∈ {3, 2, 1}` Parallel `CLAMP_MM_CLAMP` Graph Fusion:** Recognizes `ggml`'s depth-ordered `3×CLAMP → 3×MUL_MAT → 3×CLAMP` (QKV), `2×CLAMP → 2×MUL_MAT → 2×CLAMP` (Gate+Up), and `CLAMP → MUL_MAT → CLAMP` (Down) subgraphs, deleting **192/226 Vision `CLAMP` dispatches (`22.55 → 2.23 ms`)** and caching the clamped FP16 activation once on `prealloc_y` across shared Q/K/V and Gate/Up branches.

### 2. Custom Wave64 Packed-FP16 FlashAttention-2 (`flash_attn_gcn64.comp`)
- `Br=128, Bc=16` (`2` wave64s/WG), `4 KiB` LDS, 2-way `a0, a1` packed `v_pk_fma_f16` accumulators, `100` VGPRs, `0` spills → **`178.8 ms → 48.4 ms` (`3.7×`)**.

### 3. Single-Wave64 `rms_norm` (`RMS_NORM_BLOCK_64`)
- Single wave64 with `subgroupAdd` and zero barriers for `ne0 <= 64` → Vision `RMS_NORM_MUL_ROPE` **`22.4 → 4.3 ms` (`5.2×`)**.

### 4. Opt-in `ACO_MADMIX_FORCE=1` Mesa RADV Patch (`patches/mesa-radv-aco-madmix-force.patch`)
- 20-line opt-in override in `aco_optimizer.cpp` allowing `v_fma_mix_f32` folding of `f16→f32` converts on `GFX9` (off by default; accuracy-neutral on non-denormal ML tensors).

### 5. Bare-Metal HSA + LLVM 22 Packed-FP16 GEMM Ceiling Study (`hsa-gemm/`)
- Compiles OpenCL C directly to AMDGPU `gfx900` COv4 code objects (`-mcode-object-version=4 -nogpulib -cl-no-stdinc`) and dispatches via `libhsa-runtime64 5.0.0` with **zero ROCm installation**.
- Hits **`14.75 TFLOP/s` peak / `13.91 TFLOP/s` sustained** on repacked F16 (`H5b`/`H6b`), **`13.63 TFLOP/s`** on row-major F16 (`H4a`), **`12.88 TFLOP/s`** on SOA `Q8_0` (`H6a`), and **`12.43 TFLOP/s`** on direct unmodified GGUF `Q8_0` (`H5c`).

---

## Repository Layout

```text
├── README.md                                  # Overview, results, build instructions
├── ENGINEERING_LOG.md                         # Full chronological R0-R15 + H1-H6 engineering log
├── assets/
│   ├── radeon-pro-v320.jpg                    # Target hardware photo (AMD Radeon Pro V320)
│   └── radeon-pro-v320-comic.png              # V320 retirement comic (original: x.com/alexkrokus)
├── patches/
│   ├── ggml-vulkan-gfx900-packed-fp16.patch   # Unified diff against llama.cpp de7fa0a3c
│   └── mesa-radv-aco-madmix-force.patch       # Opt-in ACO_MADMIX_FORCE=1 patch against Mesa 49a47f1
├── shaders/                                   # Standalone readable copies of the 4 new GLSL shaders
│   ├── mul_mm_gcn_q8.comp
│   ├── mul_mm_gcn_bf16.comp
│   ├── clamp_to_fp16.comp
│   └── flash_attn_gcn64.comp
├── hsa-gemm/                                  # Part 2: Bare-metal HSA + LLVM 22 GEMM suite (H1-H6)
│   ├── build.sh
│   ├── README.md
│   ├── pk_gemm_{kernels,h3,h4,h5,h6}.cl
│   └── hsa_pk_gemm_{bench,h5,h6}.c
└── benchmarks/
    ├── bench_eg2.py                           # Reproducible 5-workload /v1/embeddings benchmark
    └── README.md
```

---

## Quick Start: Applying the Patches & Building

### 1. Apply the `ggml-vulkan` patch to `llama.cpp` (`de7fa0a3c`)

```bash
cd /path/to/llama-src   # (e.g. embeddinggemma2.c/build-cmake/_deps/llama-src)
git apply /path/to/embeddinggemma2-gfx900/patches/ggml-vulkan-gfx900-packed-fp16.patch
```

Build with `-DGGML_VULKAN=ON` (requires `Vulkan-Headers` and `shaderc` / `glslc`).

### 2. (Optional) Build custom Mesa RADV with `ACO_MADMIX_FORCE=1`

```bash
cd /path/to/mesa
git apply /path/to/embeddinggemma2-gfx900/patches/mesa-radv-aco-madmix-force.patch
meson setup build -Dvulkan-drivers=amd -Dgallium-drivers= -Dplatforms=
ninja -C build
```

### 3. Run with optimal `gfx900` runtime flags

```bash
export VK_ICD_FILENAMES=/path/to/mesa/build/src/amd/vulkan/radeon_devenv_icd.x86_64.json
export ACO_MADMIX_FORCE=1
export GGML_VK_GCN_MMQ_BS256=1

./embeddinggemma2-jetha \
  --bind 127.0.0.1 --port 42666 --backend vulkan \
  --model embeddinggemma-2-Q8_0.gguf \
  --mmproj mmproj-embeddinggemma-2-Q8_0.gguf
```

### 4. Benchmark

```bash
python3 benchmarks/bench_eg2.py --url http://127.0.0.1:42666
```

---

## License

MIT — see [LICENSE](LICENSE). Upstream `ggml-vulkan` and Mesa RADV patches are provided under the respective upstream project licenses (MIT).
