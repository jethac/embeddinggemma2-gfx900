# Bare-Metal HSA Packed-FP16 GEMM Suite (`H1` → `H6`) on `gfx900`

Standalone AMD Vega 10 (`gfx900`) `v_pk_fma_f16` GEMM kernels compiled directly from OpenCL C to AMDGPU COv4 code objects using **LLVM 22** and dispatched through **`libhsa-runtime64` (`5.0.0`)** — with **zero ROCm/HIP stack required**.

These kernels were built to establish the true physical GEMM ceiling on a **56-CU Vega 56-class** Vega 10 (`gfx900`) GPU — specifically a Google Stadia V320 / Radeon Pro WX 8200 (`1002:6868`, VBIOS `113-D0511100-109`) hard-capped at **170 W** in firmware for datacenter longevity and stability (measured `18.00 TFLOP/s` sustained pure `v_pk_fma_f16` roof) — across EmbeddingGemma 2's exact matrix shapes, before porting the direct GGUF `Q8_0` algorithm (`H5c`) into `ggml-vulkan`.

## Results (HSA Hardware Timestamps, Median / Peak of 11 Runs)

| Kernel | File | VGPRs (Spills) | LDS | `3072×2304×768` (Vision MLP up) | `768×2304×3072` (Vision MLP down) | `768×2304×768` (Vision QKV/out) | `2048×2048×512` (Backbone b8 up) | `512×2048×2048` (Backbone b8 down) | `4096×4096×1024` (Square roof) | Cosine vs FP32 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **H1** `128×128×16` SB F16 | `pk_gemm_kernels.cl` | 80 (0) | 8 KiB | 11.56 | 7.83 | 10.27 | 8.54 | 3.84 | 10.25 | `0.99997–0.999995` |
| **H2** `128×128×16` DB F16 (unrolled) | `pk_gemm_kernels.cl` | 172 (0) | 16 KiB | 9.54 | 7.52 | 9.24 | 8.41 | 3.97 | 8.55 | `0.99997–0.999995` |
| **H3b** `128×128×16` DB F16 (`ds_read_b128`, L2 swizzle) | `pk_gemm_h3.cl` | 61 (0) | 16 KiB | 12.92 | 8.23 | 11.12 | 10.22 | 4.09 | 11.37 | `0.99997–0.999995` |
| **H3c** `128×128×32` SB F16 (`dwordx4` 64B line) | `pk_gemm_h3.cl` | 79 (0) | 16 KiB | 13.33 | 11.66 | 11.30 | 11.32 | 6.31 | 12.47 | `0.99997–0.999995` |
| **H4a** `128×128×32` DB F16 (row-major `A` & `B`) | `pk_gemm_h4.cl` | 91 (0) | 32 KiB | **13.63** *(14.44 pk)* | **12.52** *(13.34 pk)* | **12.61** | **12.04** | 6.84 | **12.79** *(13.92 pk)* | `0.99997–0.999995` |
| **H5a** `64×64×32` Single-Wave64 F16 (0 barriers) | `pk_gemm_h5.cl` | 119 (0) | 8 KiB | 12.95 | 9.83 | 12.16 | 10.12 | 4.70 | 11.81 | `0.99997–0.999995` |
| **H5b** `128×128×32` DB Pre-repacked F16 | `pk_gemm_h5.cl` | 90 (0) | 32 KiB | **13.91** *(14.70 pk)* | **13.67** *(14.43 pk)* | **12.74** | **12.71** | 8.42 | **13.36** *(14.50 pk)* | `0.99997–0.999995` |
| **H5c** `128×128×32` DB Direct GGUF `Q8_0` | `pk_gemm_h5.cl` | 102 (0) | 32 KiB | **12.17** | **12.43** | **11.35** | **10.83** | 7.31 | **11.59** | `0.999957–0.999982` |
| **H6a** `128×128×32` DB Repacked SOA `Q8_0` | `pk_gemm_h6.cl` | 100 (0) | 32 KiB | **12.68** *(13.55 pk)* | **12.88** *(13.57 pk)* | **12.26** | **11.73** | 7.88 | **12.11** | `0.999957–0.999982` |
| **H6b** `128×128×32` DB Split-K Repacked F16 | `pk_gemm_h6.cl` | 90 (0) | 32 KiB | 13.67 *(14.75 pk)* | 12.63 *(SK=2)* | 10.01 *(SK=2)* | 12.48 | **9.60** *(10.70 pk, SK=4)* | **13.37** *(14.55 pk)* | **`0.999995`** *(SK=4)* |

## Key ISA Highlights

- **LLVM 22 `op_sel` broadcast folding:** Writing `(half2)(bv.x, bv.x)` / `(half2)(bv.y, bv.y)` in OpenCL C compiles directly to native VOP3P `v_pk_fma_f16` `op_sel` / `op_sel_hi` broadcasts with **zero `v_perm_b32`** instructions.
- **Zero-bank-conflict XOR-swizzled `uint4` LDS (`32 KiB` double-buffered):** `128×128×32` tile stored `K`-major with `col = row_pair ^ (k_blk << 3)` on write and `tx ^ ((kk >> 3) << 1)` on `ds_read_b128` read — 0 padding, 0 bank conflicts on both sides, 2 WGs/CU (8 wave64s/CU).
- **2D L2 Super-Tile WG Swizzling (`grp_m = 8`):** Keeps 56 concurrent CUs within an `8×7` 2D tile footprint instead of a `32×2` strip, cutting HBM2 reads by ~2.3× via L2 reuse.

## Building & Running

```bash
LLVM_BIN=/path/to/llvm-22/bin/clang ./build.sh
./build/hsa_pk_gemm_bench ./build/pk_gemm_h4.co
./build/hsa_pk_gemm_h5    ./build/pk_gemm_h5.co
./build/hsa_pk_gemm_h6    ./build/pk_gemm_h6.co
```

Inspect generated `gfx900` ISA:
```bash
/path/to/llvm-22/bin/llvm-objdump -d --mcpu=gfx900 ./build/pk_gemm_h5.co | less
```
