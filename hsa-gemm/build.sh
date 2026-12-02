#!/usr/bin/env bash
set -euo pipefail

# Build the bare-metal gfx900 packed-FP16 HSA GEMM suite (H1-H6).
# Requires:
#   - Clang/LLVM >= 22 (for COv4 + native gfx900 v_pk_fma_f16 op_sel broadcast codegen)
#   - libhsa-runtime64 (e.g. Ubuntu libhsa-runtime-dev / libhsa-runtime64-1; no full ROCm stack needed)

LLVM_BIN="${LLVM_BIN:-clang}"
HSA_INC="${HSA_INC:-/usr/include/hsa}"
HSA_LIB="${HSA_LIB:-/usr/lib/x86_64-linux-gnu}"
OUT_DIR="${OUT_DIR:-./build}"

mkdir -p "$OUT_DIR"

CL_FLAGS=(
  -target amdgcn-amd-amdhsa
  -mcpu=gfx900
  -mcode-object-version=4
  -nogpulib
  -cl-no-stdinc
  -O3
  -x cl
  -cl-std=CL1.2
  -cl-mad-enable
)

echo "[1/2] Compiling OpenCL C -> AMDGPU gfx900 COv4 code objects (.co)..."
for src in pk_gemm_kernels.cl pk_gemm_h3.cl pk_gemm_h4.cl pk_gemm_h5.cl pk_gemm_h6.cl; do
  base="${src%.cl}"
  "$LLVM_BIN" "${CL_FLAGS[@]}" "$src" -o "$OUT_DIR/${base}.co"
  echo "  -> $OUT_DIR/${base}.co"
done

echo "[2/2] Compiling HSA C benchmark harnesses..."
for src in hsa_pk_gemm_bench.c hsa_pk_gemm_h5.c hsa_pk_gemm_h6.c; do
  base="${src%.c}"
  cc -O2 "$src" -I"$HSA_INC" -L"$HSA_LIB" -lhsa-runtime64 -lm -o "$OUT_DIR/${base}"
  echo "  -> $OUT_DIR/${base}"
done

echo "Done! Example runs:"
echo "  $OUT_DIR/hsa_pk_gemm_bench $OUT_DIR/pk_gemm_h4.co"
echo "  $OUT_DIR/hsa_pk_gemm_h5    $OUT_DIR/pk_gemm_h5.co"
echo "  $OUT_DIR/hsa_pk_gemm_h6    $OUT_DIR/pk_gemm_h6.co"
