#pragma OPENCL EXTENSION cl_khr_fp16 : enable

typedef unsigned int uint;
typedef unsigned short ushort;
typedef unsigned char uchar;
typedef signed char schar;
typedef half half2 __attribute__((ext_vector_type(2)));
typedef half half4 __attribute__((ext_vector_type(4)));
typedef half half8 __attribute__((ext_vector_type(8)));
typedef float float2 __attribute__((ext_vector_type(2)));
typedef float float4 __attribute__((ext_vector_type(4)));
typedef uint uint2 __attribute__((ext_vector_type(2)));
typedef uint uint4 __attribute__((ext_vector_type(4)));

// Helper macro: 4x2 outer product (4 half2 rows of A x 1 half2 of B -> 2 cols of C)
// LLVM 22 folds (half2)(bv.x, bv.x) and (half2)(bv.y, bv.y) directly into
// v_pk_fma_f16 op_sel_hi:[1,0,1] and op_sel:[0,1,0] with ZERO permutes!
#define PK_FMA_4x2(c_lo, c_hi, a0, a1, a2, a3, bv) do { \
    half2 _blo = (half2)((bv).x, (bv).x); \
    half2 _bhi = (half2)((bv).y, (bv).y); \
    c_lo[0] = (a0) * _blo + c_lo[0]; \
    c_lo[1] = (a1) * _blo + c_lo[1]; \
    c_lo[2] = (a2) * _blo + c_lo[2]; \
    c_lo[3] = (a3) * _blo + c_lo[3]; \
    c_hi[0] = (a0) * _bhi + c_hi[0]; \
    c_hi[1] = (a1) * _bhi + c_hi[1]; \
    c_hi[2] = (a2) * _bhi + c_hi[2]; \
    c_hi[3] = (a3) * _bhi + c_hi[3]; \
} while (0)

// ============================================================================
// H1: Single-buffered 128x128x16 XOR-swizzled packed-FP16 GEMM (256 threads)
// C[n, m] = sum_k A[m, k] * B[n, k]
// A: [M, K] row-major half, B: [N, K] row-major half, C: [N, M] row-major float
// Assumes M % 128 == 0, K % 16 == 0, N >= 1 (bounds-checked on N).
// ============================================================================
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void gemm_h1_128x128_k16(
    __global const half * __restrict__ A,
    __global const half * __restrict__ B,
    __global float * __restrict__ C,
    uint M, uint N, uint K)
{
    __local half2 lds_a[16][64]; // 4 KiB
    __local half2 lds_b[16][64]; // 4 KiB

    const uint tid = __builtin_amdgcn_workitem_id_x();
    const uint wgx = __builtin_amdgcn_workgroup_id_x(); // along M (128)
    const uint wgy = __builtin_amdgcn_workgroup_id_y(); // along N (128)

    const uint m0 = wgx * 128u;
    const uint n0 = wgy * 128u;

    // 4 wave64s arranged as 2x2 waves of 8x8 threads -> 16x16 threads (each 8x8 outputs)
    const uint wave = tid >> 6;
    const uint lane = tid & 63u;
    const uint wx = wave & 1u;
    const uint wy = wave >> 1;
    const uint tx = wx * 8u + (lane & 7u);   // 0..15 (each owns 4 half2 = 8 rows)
    const uint ty = wy * 8u + (lane >> 3);   // 0..15 (each owns 4 half2 = 8 cols)

    // Global load coordinates: 64 row-pairs x 4 k-blocks (each k-block = 4 halves)
    const uint r_pair = tid >> 2; // 0..63
    const uint k_blk  = tid & 3u; // 0..3
    const uint xor_w  = k_blk << 3; // 0, 8, 16, 24 -> 0-way LDS write bank conflict
    const uint dst_col = r_pair ^ xor_w;

    const uint a_row0 = m0 + 2u * r_pair;
    const uint b_row0 = n0 + 2u * r_pair;
    const bool b_v0 = (b_row0 < N);
    const bool b_v1 = (b_row0 + 1u < N);

    // 8 cols x 4 half2 rows = 32 half2 accumulators = 64 FP16 outputs per thread
    half2 c0[4] = {(half2)0, (half2)0, (half2)0, (half2)0};
    half2 c1[4] = {(half2)0, (half2)0, (half2)0, (half2)0};
    half2 c2[4] = {(half2)0, (half2)0, (half2)0, (half2)0};
    half2 c3[4] = {(half2)0, (half2)0, (half2)0, (half2)0};
    half2 c4[4] = {(half2)0, (half2)0, (half2)0, (half2)0};
    half2 c5[4] = {(half2)0, (half2)0, (half2)0, (half2)0};
    half2 c6[4] = {(half2)0, (half2)0, (half2)0, (half2)0};
    half2 c7[4] = {(half2)0, (half2)0, (half2)0, (half2)0};

    __global const half4 *Ap0 = (__global const half4 *)(A + a_row0 * K + 4u * k_blk);
    __global const half4 *Ap1 = (__global const half4 *)(A + (a_row0 + 1u) * K + 4u * k_blk);
    __global const half4 *Bp0 = (__global const half4 *)(B + (b_v0 ? b_row0 : 0u) * K + 4u * k_blk);
    __global const half4 *Bp1 = (__global const half4 *)(B + (b_v1 ? (b_row0 + 1u) : 0u) * K + 4u * k_blk);

    for (uint kb = 0; kb < K; kb += 16u) {
        half4 ae = *Ap0;
        half4 ao = *Ap1;
        half4 be = b_v0 ? *Bp0 : (half4)0;
        half4 bo = b_v1 ? *Bp1 : (half4)0;
        Ap0 += 4; Ap1 += 4;
        Bp0 += 4; Bp1 += 4;

        uint kbase = 4u * k_blk;
        lds_a[kbase + 0u][dst_col] = (half2)(ae.s0, ao.s0);
        lds_a[kbase + 1u][dst_col] = (half2)(ae.s1, ao.s1);
        lds_a[kbase + 2u][dst_col] = (half2)(ae.s2, ao.s2);
        lds_a[kbase + 3u][dst_col] = (half2)(ae.s3, ao.s3);

        lds_b[kbase + 0u][dst_col] = (half2)(be.s0, bo.s0);
        lds_b[kbase + 1u][dst_col] = (half2)(be.s1, bo.s1);
        lds_b[kbase + 2u][dst_col] = (half2)(be.s2, bo.s2);
        lds_b[kbase + 3u][dst_col] = (half2)(be.s3, bo.s3);

        __builtin_amdgcn_s_barrier();

        #pragma unroll
        for (uint kk = 0; kk < 16u; ++kk) {
            uint xm = (kk & 12u) << 1;
            uint a_idx = (tx * 4u) ^ xm;
            uint b_idx = (ty * 4u) ^ xm;

            half8 av = *(__local const half8 *)(&lds_a[kk][a_idx]);
            half8 bv = *(__local const half8 *)(&lds_b[kk][b_idx]);

            half2 a0 = av.lo.lo, a1 = av.lo.hi, a2 = av.hi.lo, a3 = av.hi.hi;
            PK_FMA_4x2(c0, c1, a0, a1, a2, a3, bv.lo.lo);
            PK_FMA_4x2(c2, c3, a0, a1, a2, a3, bv.lo.hi);
            PK_FMA_4x2(c4, c5, a0, a1, a2, a3, bv.hi.lo);
            PK_FMA_4x2(c6, c7, a0, a1, a2, a3, bv.hi.hi);
        }

        __builtin_amdgcn_s_barrier();
    }

    // Store 8x8 FP32 outputs to C[n, m]
    const uint out_m = m0 + tx * 8u;
    const uint out_n = n0 + ty * 8u;
    #define STORE_COL(col_idx, arr) do { \
        uint rn = out_n + (col_idx); \
        if (rn < N) { \
            __global float2 *Cp = (__global float2 *)(C + rn * M + out_m); \
            Cp[0] = (float2)((float)(arr)[0].x, (float)(arr)[0].y); \
            Cp[1] = (float2)((float)(arr)[1].x, (float)(arr)[1].y); \
            Cp[2] = (float2)((float)(arr)[2].x, (float)(arr)[2].y); \
            Cp[3] = (float2)((float)(arr)[3].x, (float)(arr)[3].y); \
        } \
    } while (0)
    STORE_COL(0u, c0);
    STORE_COL(1u, c1);
    STORE_COL(2u, c2);
    STORE_COL(3u, c3);
    STORE_COL(4u, c4);
    STORE_COL(5u, c5);
    STORE_COL(6u, c6);
    STORE_COL(7u, c7);
    #undef STORE_COL
}

// ============================================================================
// H2: Double-buffered LDS + Global-to-VGPR Prefetch (128x128x16, 256 threads)
// Exact 16.0 KiB LDS -> 4 WGs/CU max occupancy, ONLY 1 barrier per K-tile!
// Overlaps global_load_dwordx2 of tile (k+1) with 512 v_pk_fma_f16 of tile k!
// ============================================================================
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void gemm_h2_128x128_k16_db(
    __global const half * __restrict__ A,
    __global const half * __restrict__ B,
    __global float * __restrict__ C,
    uint M, uint N, uint K)
{
    __local half2 lds_a[2][16][64]; // 8 KiB
    __local half2 lds_b[2][16][64]; // 8 KiB -> Total 16.0 KiB exact!

    const uint tid = __builtin_amdgcn_workitem_id_x();
    const uint wgx = __builtin_amdgcn_workgroup_id_x();
    const uint wgy = __builtin_amdgcn_workgroup_id_y();

    const uint m0 = wgx * 128u;
    const uint n0 = wgy * 128u;

    const uint wave = tid >> 6;
    const uint lane = tid & 63u;
    const uint wx = wave & 1u;
    const uint wy = wave >> 1;
    const uint tx = wx * 8u + (lane & 7u);
    const uint ty = wy * 8u + (lane >> 3);

    const uint r_pair = tid >> 2;
    const uint k_blk  = tid & 3u;
    const uint xor_w  = k_blk << 3;
    const uint dst_col = r_pair ^ xor_w;
    const uint kbase = 4u * k_blk;

    const uint a_row0 = m0 + 2u * r_pair;
    const uint b_row0 = n0 + 2u * r_pair;
    const bool b_v0 = (b_row0 < N);
    const bool b_v1 = (b_row0 + 1u < N);

    half2 c0[4] = {(half2)0, (half2)0, (half2)0, (half2)0};
    half2 c1[4] = {(half2)0, (half2)0, (half2)0, (half2)0};
    half2 c2[4] = {(half2)0, (half2)0, (half2)0, (half2)0};
    half2 c3[4] = {(half2)0, (half2)0, (half2)0, (half2)0};
    half2 c4[4] = {(half2)0, (half2)0, (half2)0, (half2)0};
    half2 c5[4] = {(half2)0, (half2)0, (half2)0, (half2)0};
    half2 c6[4] = {(half2)0, (half2)0, (half2)0, (half2)0};
    half2 c7[4] = {(half2)0, (half2)0, (half2)0, (half2)0};

    __global const half4 *Ap0 = (__global const half4 *)(A + a_row0 * K + 4u * k_blk);
    __global const half4 *Ap1 = (__global const half4 *)(A + (a_row0 + 1u) * K + 4u * k_blk);
    __global const half4 *Bp0 = (__global const half4 *)(B + (b_v0 ? b_row0 : 0u) * K + 4u * k_blk);
    __global const half4 *Bp1 = (__global const half4 *)(B + (b_v1 ? (b_row0 + 1u) : 0u) * K + 4u * k_blk);

    // Prologue: load tile 0 into buf 0
    {
        half4 ae = *Ap0;
        half4 ao = *Ap1;
        half4 be = b_v0 ? *Bp0 : (half4)0;
        half4 bo = b_v1 ? *Bp1 : (half4)0;
        Ap0 += 4; Ap1 += 4;
        Bp0 += 4; Bp1 += 4;

        lds_a[0][kbase + 0u][dst_col] = (half2)(ae.s0, ao.s0);
        lds_a[0][kbase + 1u][dst_col] = (half2)(ae.s1, ao.s1);
        lds_a[0][kbase + 2u][dst_col] = (half2)(ae.s2, ao.s2);
        lds_a[0][kbase + 3u][dst_col] = (half2)(ae.s3, ao.s3);

        lds_b[0][kbase + 0u][dst_col] = (half2)(be.s0, bo.s0);
        lds_b[0][kbase + 1u][dst_col] = (half2)(be.s1, bo.s1);
        lds_b[0][kbase + 2u][dst_col] = (half2)(be.s2, bo.s2);
        lds_b[0][kbase + 3u][dst_col] = (half2)(be.s3, bo.s3);
    }
    __builtin_amdgcn_s_barrier();

    uint buf = 0u;
    const uint ntiles = K >> 4;
    for (uint t = 0; t + 1u < ntiles; ++t) {
        // Issue global prefetch for tile t+1 into VGPRs BEFORE computing tile t!
        half4 ae_next = *Ap0;
        half4 ao_next = *Ap1;
        half4 be_next = b_v0 ? *Bp0 : (half4)0;
        half4 bo_next = b_v1 ? *Bp1 : (half4)0;
        Ap0 += 4; Ap1 += 4;
        Bp0 += 4; Bp1 += 4;

        // Compute tile t from lds[buf] while global loads fly in background
        #pragma unroll
        for (uint kk = 0; kk < 16u; ++kk) {
            uint xm = (kk & 12u) << 1;
            uint a_idx = (tx * 4u) ^ xm;
            uint b_idx = (ty * 4u) ^ xm;

            half8 av = *(__local const half8 *)(&lds_a[buf][kk][a_idx]);
            half8 bv = *(__local const half8 *)(&lds_b[buf][kk][b_idx]);

            half2 a0 = av.lo.lo, a1 = av.lo.hi, a2 = av.hi.lo, a3 = av.hi.hi;
            PK_FMA_4x2(c0, c1, a0, a1, a2, a3, bv.lo.lo);
            PK_FMA_4x2(c2, c3, a0, a1, a2, a3, bv.lo.hi);
            PK_FMA_4x2(c4, c5, a0, a1, a2, a3, bv.hi.lo);
            PK_FMA_4x2(c6, c7, a0, a1, a2, a3, bv.hi.hi);
        }

        // Write prefetched tile t+1 into lds[1 - buf]
        uint nbuf = buf ^ 1u;
        lds_a[nbuf][kbase + 0u][dst_col] = (half2)(ae_next.s0, ao_next.s0);
        lds_a[nbuf][kbase + 1u][dst_col] = (half2)(ae_next.s1, ao_next.s1);
        lds_a[nbuf][kbase + 2u][dst_col] = (half2)(ae_next.s2, ao_next.s2);
        lds_a[nbuf][kbase + 3u][dst_col] = (half2)(ae_next.s3, ao_next.s3);

        lds_b[nbuf][kbase + 0u][dst_col] = (half2)(be_next.s0, bo_next.s0);
        lds_b[nbuf][kbase + 1u][dst_col] = (half2)(be_next.s1, bo_next.s1);
        lds_b[nbuf][kbase + 2u][dst_col] = (half2)(be_next.s2, bo_next.s2);
        lds_b[nbuf][kbase + 3u][dst_col] = (half2)(be_next.s3, bo_next.s3);

        __builtin_amdgcn_s_barrier();
        buf = nbuf;
    }

    // Epilogue: last tile
    #pragma unroll
    for (uint kk = 0; kk < 16u; ++kk) {
        uint xm = (kk & 12u) << 1;
        uint a_idx = (tx * 4u) ^ xm;
        uint b_idx = (ty * 4u) ^ xm;

        half8 av = *(__local const half8 *)(&lds_a[buf][kk][a_idx]);
        half8 bv = *(__local const half8 *)(&lds_b[buf][kk][b_idx]);

        half2 a0 = av.lo.lo, a1 = av.lo.hi, a2 = av.hi.lo, a3 = av.hi.hi;
        PK_FMA_4x2(c0, c1, a0, a1, a2, a3, bv.lo.lo);
        PK_FMA_4x2(c2, c3, a0, a1, a2, a3, bv.lo.hi);
        PK_FMA_4x2(c4, c5, a0, a1, a2, a3, bv.hi.lo);
        PK_FMA_4x2(c6, c7, a0, a1, a2, a3, bv.hi.hi);
    }

    const uint out_m = m0 + tx * 8u;
    const uint out_n = n0 + ty * 8u;
    #define STORE_COL(col_idx, arr) do { \
        uint rn = out_n + (col_idx); \
        if (rn < N) { \
            __global float2 *Cp = (__global float2 *)(C + rn * M + out_m); \
            Cp[0] = (float2)((float)(arr)[0].x, (float)(arr)[0].y); \
            Cp[1] = (float2)((float)(arr)[1].x, (float)(arr)[1].y); \
            Cp[2] = (float2)((float)(arr)[2].x, (float)(arr)[2].y); \
            Cp[3] = (float2)((float)(arr)[3].x, (float)(arr)[3].y); \
        } \
    } while (0)
    STORE_COL(0u, c0);
    STORE_COL(1u, c1);
    STORE_COL(2u, c2);
    STORE_COL(3u, c3);
    STORE_COL(4u, c4);
    STORE_COL(5u, c5);
    STORE_COL(6u, c6);
    STORE_COL(7u, c7);
    #undef STORE_COL
}

