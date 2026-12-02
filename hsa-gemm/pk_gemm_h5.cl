#pragma OPENCL EXTENSION cl_khr_fp16 : enable

typedef unsigned int uint;
typedef unsigned short ushort;
typedef signed char schar;
typedef half half2 __attribute__((ext_vector_type(2)));
typedef half half4 __attribute__((ext_vector_type(4)));
typedef half half8 __attribute__((ext_vector_type(8)));
typedef float float2 __attribute__((ext_vector_type(2)));
typedef float float4 __attribute__((ext_vector_type(4)));
typedef uint uint2 __attribute__((ext_vector_type(2)));
typedef uint uint4 __attribute__((ext_vector_type(4)));
typedef ushort ushort4 __attribute__((ext_vector_type(4)));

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

static inline void swizzle_tile(uint M, uint N, uint bm, uint bn, uint grp_m, uint *tile_m, uint *tile_n) {
    const uint nwg_m = (M + bm - 1u) / bm;
    const uint nwg_n = (N + bn - 1u) / bn;
    const uint flat  = __builtin_amdgcn_workgroup_id_x() + __builtin_amdgcn_workgroup_id_y() * nwg_m;
    const uint wgs_per_grp = grp_m * nwg_n;
    const uint grp_id = flat / wgs_per_grp;
    const uint first_m = grp_id * grp_m;
    const uint rem = nwg_m - first_m;
    const uint cur_grp_m = (rem < grp_m) ? rem : grp_m;
    const uint in_grp = flat - grp_id * wgs_per_grp;
    *tile_m = first_m + (in_grp % cur_grp_m);
    *tile_n = in_grp / cur_grp_m;
}

#define STORE_8x8_F32(m0_v, n0_v) do { \
    const uint out_m = (m0_v) + tx * 8u; \
    const uint out_n = (n0_v) + ty * 8u; \
    const half2 *cols[8] = {c0, c1, c2, c3, c4, c5, c6, c7}; \
    _Pragma("unroll") \
    for (uint ci = 0; ci < 8u; ++ci) { \
        uint rn = out_n + ci; \
        if (rn < N) { \
            __global float2 *Cp = (__global float2 *)(C + rn * M + out_m); \
            Cp[0] = (float2)((float)cols[ci][0].x, (float)cols[ci][0].y); \
            Cp[1] = (float2)((float)cols[ci][1].x, (float)cols[ci][1].y); \
            Cp[2] = (float2)((float)cols[ci][2].x, (float)cols[ci][2].y); \
            Cp[3] = (float2)((float)cols[ci][3].x, (float)cols[ci][3].y); \
        } \
    } \
} while (0)

// ============================================================================
// H5a: Single-Wave64 64x64x32 ZERO-BARRIER GEMM!
// 64 threads = 1 wave64 (hardware lockstep -> ZERO s_barrier in entire kernel!)
// Only 8 KiB LDS (single buf + VGPR global prefetch overlaps HBM with 1024 FMAs!)
// ============================================================================
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((amdgpu_waves_per_eu(2, 4)))
__kernel void gemm_h5a_64x64_k32_w1(
    __global const half * __restrict__ A,
    __global const half * __restrict__ B,
    __global float * __restrict__ C,
    uint M, uint N, uint K)
{
    __local uint4 lds_a[32][8]; // 4 KiB
    __local uint4 lds_b[32][8]; // 4 KiB -> 8 KiB total (up to 8 WGs/CU!)

    const uint lane = __builtin_amdgcn_workitem_id_x();
    uint tile_m, tile_n;
    swizzle_tile(M, N, 64u, 64u, 8u, &tile_m, &tile_n);
    const uint m0 = tile_m * 64u;
    const uint n0 = tile_n * 64u;

    const uint tx = lane & 7u;  // 0..7 (64 rows)
    const uint ty = lane >> 3;  // 0..7 (64 cols)

    const uint r_pair = lane >> 2; // 0..15
    const uint k_blk  = lane & 3u; // 0..3 -> 8 halves each
    const uint dst0 = r_pair ^ (k_blk << 3);
    const uint dst1 = (r_pair + 16u) ^ (k_blk << 3);
    const uint kbase = 8u * k_blk;

    const uint ar0 = m0 + 2u * r_pair;
    const uint ar2 = m0 + 32u + 2u * r_pair;
    const uint br0 = n0 + 2u * r_pair;
    const uint br2 = n0 + 32u + 2u * r_pair;
    const bool bv0 = (br0 < N), bv1 = (br0 + 1u < N);
    const bool bv2 = (br2 < N), bv3 = (br2 + 1u < N);

    half2 c0[4] = {(half2)0, (half2)0, (half2)0, (half2)0};
    half2 c1[4] = {(half2)0, (half2)0, (half2)0, (half2)0};
    half2 c2[4] = {(half2)0, (half2)0, (half2)0, (half2)0};
    half2 c3[4] = {(half2)0, (half2)0, (half2)0, (half2)0};
    half2 c4[4] = {(half2)0, (half2)0, (half2)0, (half2)0};
    half2 c5[4] = {(half2)0, (half2)0, (half2)0, (half2)0};
    half2 c6[4] = {(half2)0, (half2)0, (half2)0, (half2)0};
    half2 c7[4] = {(half2)0, (half2)0, (half2)0, (half2)0};

    __global const uint4 *Ap0 = (__global const uint4 *)(A + ar0 * K + kbase);
    __global const uint4 *Ap1 = (__global const uint4 *)(A + (ar0 + 1u) * K + kbase);
    __global const uint4 *Ap2 = (__global const uint4 *)(A + ar2 * K + kbase);
    __global const uint4 *Ap3 = (__global const uint4 *)(A + (ar2 + 1u) * K + kbase);
    __global const uint4 *Bp0 = (__global const uint4 *)(B + (bv0 ? br0 : 0u) * K + kbase);
    __global const uint4 *Bp1 = (__global const uint4 *)(B + (bv1 ? (br0 + 1u) : 0u) * K + kbase);
    __global const uint4 *Bp2 = (__global const uint4 *)(B + (bv2 ? br2 : 0u) * K + kbase);
    __global const uint4 *Bp3 = (__global const uint4 *)(B + (bv3 ? (br2 + 1u) : 0u) * K + kbase);

    #define WRITE_W1(a0, a1, a2, a3, b0, b1, b2, b3) do { \
        __local half2 *la = (__local half2 *)&lds_a[kbase][0]; \
        __local half2 *lb = (__local half2 *)&lds_b[kbase][0]; \
        la[0*32 + dst0] = (half2)((a0).s0, (a1).s0); la[1*32 + dst0] = (half2)((a0).s1, (a1).s1); \
        la[2*32 + dst0] = (half2)((a0).s2, (a1).s2); la[3*32 + dst0] = (half2)((a0).s3, (a1).s3); \
        la[4*32 + dst0] = (half2)((a0).s4, (a1).s4); la[5*32 + dst0] = (half2)((a0).s5, (a1).s5); \
        la[6*32 + dst0] = (half2)((a0).s6, (a1).s6); la[7*32 + dst0] = (half2)((a0).s7, (a1).s7); \
        la[0*32 + dst1] = (half2)((a2).s0, (a3).s0); la[1*32 + dst1] = (half2)((a2).s1, (a3).s1); \
        la[2*32 + dst1] = (half2)((a2).s2, (a3).s2); la[3*32 + dst1] = (half2)((a2).s3, (a3).s3); \
        la[4*32 + dst1] = (half2)((a2).s4, (a3).s4); la[5*32 + dst1] = (half2)((a2).s5, (a3).s5); \
        la[6*32 + dst1] = (half2)((a2).s6, (a3).s6); la[7*32 + dst1] = (half2)((a2).s7, (a3).s7); \
        lb[0*32 + dst0] = (half2)((b0).s0, (b1).s0); lb[1*32 + dst0] = (half2)((b0).s1, (b1).s1); \
        lb[2*32 + dst0] = (half2)((b0).s2, (b1).s2); lb[3*32 + dst0] = (half2)((b0).s3, (b1).s3); \
        lb[4*32 + dst0] = (half2)((b0).s4, (b1).s4); lb[5*32 + dst0] = (half2)((b0).s5, (b1).s5); \
        lb[6*32 + dst0] = (half2)((b0).s6, (b1).s6); lb[7*32 + dst0] = (half2)((b0).s7, (b1).s7); \
        lb[0*32 + dst1] = (half2)((b2).s0, (b3).s0); lb[1*32 + dst1] = (half2)((b2).s1, (b3).s1); \
        lb[2*32 + dst1] = (half2)((b2).s2, (b3).s2); lb[3*32 + dst1] = (half2)((b2).s3, (b3).s3); \
        lb[4*32 + dst1] = (half2)((b2).s4, (b3).s4); lb[5*32 + dst1] = (half2)((b2).s5, (b3).s5); \
        lb[6*32 + dst1] = (half2)((b2).s6, (b3).s6); lb[7*32 + dst1] = (half2)((b2).s7, (b3).s7); \
    } while (0)

    const uint ntiles = K >> 5;
    // Prologue load tile 0
    {
        half8 a0 = __builtin_astype(*Ap0, half8), a1 = __builtin_astype(*Ap1, half8);
        half8 a2 = __builtin_astype(*Ap2, half8), a3 = __builtin_astype(*Ap3, half8);
        half8 b0 = bv0 ? __builtin_astype(*Bp0, half8) : (half8)0;
        half8 b1 = bv1 ? __builtin_astype(*Bp1, half8) : (half8)0;
        half8 b2 = bv2 ? __builtin_astype(*Bp2, half8) : (half8)0;
        half8 b3 = bv3 ? __builtin_astype(*Bp3, half8) : (half8)0;
        Ap0 += 4; Ap1 += 4; Ap2 += 4; Ap3 += 4;
        Bp0 += 4; Bp1 += 4; Bp2 += 4; Bp3 += 4;
        WRITE_W1(a0, a1, a2, a3, b0, b1, b2, b3);
    }
    // Single-wave64 compiler fence only (ZERO hardware s_barrier!)
    __builtin_amdgcn_wave_barrier();

    for (uint t = 0; t + 1u < ntiles; ++t) {
        // Issue prefetch for tile t+1 (overlapped with 1024 FMAs)
        half8 a0 = __builtin_astype(*Ap0, half8), a1 = __builtin_astype(*Ap1, half8);
        half8 a2 = __builtin_astype(*Ap2, half8), a3 = __builtin_astype(*Ap3, half8);
        half8 b0 = bv0 ? __builtin_astype(*Bp0, half8) : (half8)0;
        half8 b1 = bv1 ? __builtin_astype(*Bp1, half8) : (half8)0;
        half8 b2 = bv2 ? __builtin_astype(*Bp2, half8) : (half8)0;
        half8 b3 = bv3 ? __builtin_astype(*Bp3, half8) : (half8)0;
        Ap0 += 4; Ap1 += 4; Ap2 += 4; Ap3 += 4;
        Bp0 += 4; Bp1 += 4; Bp2 += 4; Bp3 += 4;

        #pragma unroll 4
        for (uint kk = 0; kk < 32u; ++kk) {
            uint xm4 = (kk >> 3) << 1;
            uint4 au = lds_a[kk][tx ^ xm4];
            uint4 bu = lds_b[kk][ty ^ xm4];
            half8 av = __builtin_astype(au, half8);
            half8 bv = __builtin_astype(bu, half8);
            half2 aa0 = av.lo.lo, aa1 = av.lo.hi, aa2 = av.hi.lo, aa3 = av.hi.hi;
            PK_FMA_4x2(c0, c1, aa0, aa1, aa2, aa3, bv.lo.lo);
            PK_FMA_4x2(c2, c3, aa0, aa1, aa2, aa3, bv.lo.hi);
            PK_FMA_4x2(c4, c5, aa0, aa1, aa2, aa3, bv.hi.lo);
            PK_FMA_4x2(c6, c7, aa0, aa1, aa2, aa3, bv.hi.hi);
        }
        __builtin_amdgcn_wave_barrier();
        WRITE_W1(a0, a1, a2, a3, b0, b1, b2, b3);
        __builtin_amdgcn_wave_barrier();
    }

    #pragma unroll 4
    for (uint kk = 0; kk < 32u; ++kk) {
        uint xm4 = (kk >> 3) << 1;
        uint4 au = lds_a[kk][tx ^ xm4];
        uint4 bu = lds_b[kk][ty ^ xm4];
        half8 av = __builtin_astype(au, half8);
        half8 bv = __builtin_astype(bu, half8);
        half2 aa0 = av.lo.lo, aa1 = av.lo.hi, aa2 = av.hi.lo, aa3 = av.hi.hi;
        PK_FMA_4x2(c0, c1, aa0, aa1, aa2, aa3, bv.lo.lo);
        PK_FMA_4x2(c2, c3, aa0, aa1, aa2, aa3, bv.lo.hi);
        PK_FMA_4x2(c4, c5, aa0, aa1, aa2, aa3, bv.hi.lo);
        PK_FMA_4x2(c6, c7, aa0, aa1, aa2, aa3, bv.hi.hi);
    }

    STORE_8x8_F32(m0, n0);
    #undef WRITE_W1
}

// ============================================================================
// H5b: 128x128x32 Double-buffered WITH PRE-REPACKED F16 WEIGHTS A!
// A_pack layout: [M/128][K/32][32][16] uint4 (exact XOR-swizzled LDS layout!)
// -> ZERO v_perm_b32 on A, DIRECT ds_write_b128 (2 writes instead of 8!),
//    100% flat coalesced global_load_dwordx4 burst, ZERO HBM stride aliasing!
// ============================================================================
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((amdgpu_waves_per_eu(2, 4)))
__kernel void gemm_h5b_128x128_k32_repack_f16(
    __global const uint4 * __restrict__ A_pack,
    __global const half * __restrict__ B,
    __global float * __restrict__ C,
    uint M, uint N, uint K)
{
    __local uint4 lds_a[2][32][16]; // 16 KiB
    __local uint4 lds_b[2][32][16]; // 16 KiB -> 32 KiB total

    const uint tid = __builtin_amdgcn_workitem_id_x();
    uint tile_m, tile_n;
    swizzle_tile(M, N, 128u, 128u, 8u, &tile_m, &tile_n);
    const uint m0 = tile_m * 128u;
    const uint n0 = tile_n * 128u;

    const uint wave = tid >> 6;
    const uint lane = tid & 63u;
    const uint tx = (wave & 1u) * 8u + (lane & 7u);
    const uint ty = (wave >> 1) * 8u + (lane >> 3);

    // For B (standard row-major [N, K])
    const uint r_pair = tid >> 2;
    const uint k_blk  = tid & 3u;
    const uint dst_col = r_pair ^ (k_blk << 3);
    const uint kbase = 8u * k_blk;
    const uint b_row0 = n0 + 2u * r_pair;
    const bool b_v0 = (b_row0 < N);
    const bool b_v1 = (b_row0 + 1u < N);

    // For A_pack: each tile has 32*16 = 512 uint4s = 2 uint4s per thread!
    const uint ntiles = K >> 5;
    __global const uint4 *Ap = A_pack + (tile_m * ntiles) * 512u + tid;
    __global const uint4 *Bp0 = (__global const uint4 *)(B + (b_v0 ? b_row0 : 0u) * K + kbase);
    __global const uint4 *Bp1 = (__global const uint4 *)(B + (b_v1 ? (b_row0 + 1u) : 0u) * K + kbase);

    half2 c0[4] = {(half2)0, (half2)0, (half2)0, (half2)0};
    half2 c1[4] = {(half2)0, (half2)0, (half2)0, (half2)0};
    half2 c2[4] = {(half2)0, (half2)0, (half2)0, (half2)0};
    half2 c3[4] = {(half2)0, (half2)0, (half2)0, (half2)0};
    half2 c4[4] = {(half2)0, (half2)0, (half2)0, (half2)0};
    half2 c5[4] = {(half2)0, (half2)0, (half2)0, (half2)0};
    half2 c6[4] = {(half2)0, (half2)0, (half2)0, (half2)0};
    half2 c7[4] = {(half2)0, (half2)0, (half2)0, (half2)0};

    // Prologue tile 0
    {
        uint4 ap0 = Ap[0];
        uint4 ap1 = Ap[256];
        half8 be = b_v0 ? __builtin_astype(*Bp0, half8) : (half8)0;
        half8 bo = b_v1 ? __builtin_astype(*Bp1, half8) : (half8)0;
        Ap += 512; Bp0 += 4; Bp1 += 4;

        __local uint4 *la = (__local uint4 *)&lds_a[0][0][0];
        la[tid] = ap0;
        la[tid + 256u] = ap1;
        __local half2 *lb = (__local half2 *)&lds_b[0][kbase][0];
        lb[0*64 + dst_col] = (half2)(be.s0, bo.s0); lb[1*64 + dst_col] = (half2)(be.s1, bo.s1);
        lb[2*64 + dst_col] = (half2)(be.s2, bo.s2); lb[3*64 + dst_col] = (half2)(be.s3, bo.s3);
        lb[4*64 + dst_col] = (half2)(be.s4, bo.s4); lb[5*64 + dst_col] = (half2)(be.s5, bo.s5);
        lb[6*64 + dst_col] = (half2)(be.s6, bo.s6); lb[7*64 + dst_col] = (half2)(be.s7, bo.s7);
    }
    __builtin_amdgcn_s_barrier();

    uint buf = 0u;
    for (uint t = 0; t + 1u < ntiles; ++t) {
        uint4 ap0 = Ap[0];
        uint4 ap1 = Ap[256];
        half8 be = b_v0 ? __builtin_astype(*Bp0, half8) : (half8)0;
        half8 bo = b_v1 ? __builtin_astype(*Bp1, half8) : (half8)0;
        Ap += 512; Bp0 += 4; Bp1 += 4;

        #pragma unroll 4
        for (uint kk = 0; kk < 32u; ++kk) {
            uint xm4 = (kk >> 3) << 1;
            uint4 au = lds_a[buf][kk][tx ^ xm4];
            uint4 bu = lds_b[buf][kk][ty ^ xm4];
            half8 av = __builtin_astype(au, half8);
            half8 bv = __builtin_astype(bu, half8);
            half2 a0 = av.lo.lo, a1 = av.lo.hi, a2 = av.hi.lo, a3 = av.hi.hi;
            PK_FMA_4x2(c0, c1, a0, a1, a2, a3, bv.lo.lo);
            PK_FMA_4x2(c2, c3, a0, a1, a2, a3, bv.lo.hi);
            PK_FMA_4x2(c4, c5, a0, a1, a2, a3, bv.hi.lo);
            PK_FMA_4x2(c6, c7, a0, a1, a2, a3, bv.hi.hi);
        }

        uint nbuf = buf ^ 1u;
        __local uint4 *la = (__local uint4 *)&lds_a[nbuf][0][0];
        la[tid] = ap0;
        la[tid + 256u] = ap1;
        __local half2 *lb = (__local half2 *)&lds_b[nbuf][kbase][0];
        lb[0*64 + dst_col] = (half2)(be.s0, bo.s0); lb[1*64 + dst_col] = (half2)(be.s1, bo.s1);
        lb[2*64 + dst_col] = (half2)(be.s2, bo.s2); lb[3*64 + dst_col] = (half2)(be.s3, bo.s3);
        lb[4*64 + dst_col] = (half2)(be.s4, bo.s4); lb[5*64 + dst_col] = (half2)(be.s5, bo.s5);
        lb[6*64 + dst_col] = (half2)(be.s6, bo.s6); lb[7*64 + dst_col] = (half2)(be.s7, bo.s7);
        __builtin_amdgcn_s_barrier();
        buf = nbuf;
    }

    #pragma unroll 4
    for (uint kk = 0; kk < 32u; ++kk) {
        uint xm4 = (kk >> 3) << 1;
        uint4 au = lds_a[buf][kk][tx ^ xm4];
        uint4 bu = lds_b[buf][kk][ty ^ xm4];
        half8 av = __builtin_astype(au, half8);
        half8 bv = __builtin_astype(bu, half8);
        half2 a0 = av.lo.lo, a1 = av.lo.hi, a2 = av.hi.lo, a3 = av.hi.hi;
        PK_FMA_4x2(c0, c1, a0, a1, a2, a3, bv.lo.lo);
        PK_FMA_4x2(c2, c3, a0, a1, a2, a3, bv.lo.hi);
        PK_FMA_4x2(c4, c5, a0, a1, a2, a3, bv.hi.lo);
        PK_FMA_4x2(c6, c7, a0, a1, a2, a3, bv.hi.hi);
    }

    STORE_8x8_F32(m0, n0);
}

// ============================================================================
// H5c: 128x128x32 Double-buffered DIRECT GGUF Q8_0 WEIGHTS A!
// Standard GGUF block_q8_0 = { half d; schar qs[32]; } (34 bytes per 32 weights!)
// ZERO weight repacking required! Works natively on standard GGUF Q8_0 weights!
// ============================================================================
typedef struct __attribute__((packed)) {
    half d;
    schar qs[32];
} block_q8_0;

static inline half2 dequant_pair(schar qe, schar qo, half2 d2) {
    return (half2)((half)qe, (half)qo) * d2;
}

__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((amdgpu_waves_per_eu(2, 4)))
__kernel void gemm_h5c_128x128_k32_q8_0(
    __global const block_q8_0 * __restrict__ A_q8,
    __global const half * __restrict__ B,
    __global float * __restrict__ C,
    uint M, uint N, uint K)
{
    __local uint4 lds_a[2][32][16]; // 16 KiB
    __local uint4 lds_b[2][32][16]; // 16 KiB -> 32 KiB total

    const uint tid = __builtin_amdgcn_workitem_id_x();
    uint tile_m, tile_n;
    swizzle_tile(M, N, 128u, 128u, 8u, &tile_m, &tile_n);
    const uint m0 = tile_m * 128u;
    const uint n0 = tile_n * 128u;

    const uint wave = tid >> 6;
    const uint lane = tid & 63u;
    const uint tx = (wave & 1u) * 8u + (lane & 7u);
    const uint ty = (wave >> 1) * 8u + (lane >> 3);

    const uint r_pair = tid >> 2;
    const uint k_blk  = tid & 3u;
    const uint dst_col = r_pair ^ (k_blk << 3);
    const uint kbase = 8u * k_blk;

    const uint nb = K >> 5; // number of Q8_0 blocks per row
    const uint a_row0 = m0 + 2u * r_pair;
    const uint b_row0 = n0 + 2u * r_pair;
    const bool b_v0 = (b_row0 < N);
    const bool b_v1 = (b_row0 + 1u < N);

    __global const block_q8_0 *Aq0 = A_q8 + a_row0 * nb;
    __global const block_q8_0 *Aq1 = A_q8 + (a_row0 + 1u) * nb;
    __global const uint4 *Bp0 = (__global const uint4 *)(B + (b_v0 ? b_row0 : 0u) * K + kbase);
    __global const uint4 *Bp1 = (__global const uint4 *)(B + (b_v1 ? (b_row0 + 1u) : 0u) * K + kbase);

    half2 c0[4] = {(half2)0, (half2)0, (half2)0, (half2)0};
    half2 c1[4] = {(half2)0, (half2)0, (half2)0, (half2)0};
    half2 c2[4] = {(half2)0, (half2)0, (half2)0, (half2)0};
    half2 c3[4] = {(half2)0, (half2)0, (half2)0, (half2)0};
    half2 c4[4] = {(half2)0, (half2)0, (half2)0, (half2)0};
    half2 c5[4] = {(half2)0, (half2)0, (half2)0, (half2)0};
    half2 c6[4] = {(half2)0, (half2)0, (half2)0, (half2)0};
    half2 c7[4] = {(half2)0, (half2)0, (half2)0, (half2)0};

    #define LOAD_Q8_BLOCK(t_idx, d2_out, qe_u, qo_u) do { \
        half _de = Aq0[(t_idx)].d; \
        half _do = Aq1[(t_idx)].d; \
        (d2_out) = (half2)(_de, _do); \
        (qe_u) = *(__global const ushort4 *)(&Aq0[(t_idx)].qs[kbase]); \
        (qo_u) = *(__global const ushort4 *)(&Aq1[(t_idx)].qs[kbase]); \
    } while (0)

    #define WRITE_Q8_AND_B(bidx, d2, qe_u, qo_u, be, bo) do { \
        uint2 _qe = __builtin_astype((qe_u), uint2); \
        uint2 _qo = __builtin_astype((qo_u), uint2); \
        __local half2 *la = (__local half2 *)&lds_a[(bidx)][kbase][0]; \
        __local half2 *lb = (__local half2 *)&lds_b[(bidx)][kbase][0]; \
        la[0*64 + dst_col] = dequant_pair((schar)(_qe.x & 0xffu),         (schar)(_qo.x & 0xffu),         (d2)); \
        la[1*64 + dst_col] = dequant_pair((schar)((_qe.x >> 8) & 0xffu),  (schar)((_qo.x >> 8) & 0xffu),  (d2)); \
        la[2*64 + dst_col] = dequant_pair((schar)((_qe.x >> 16) & 0xffu), (schar)((_qo.x >> 16) & 0xffu), (d2)); \
        la[3*64 + dst_col] = dequant_pair((schar)((_qe.x >> 24) & 0xffu), (schar)((_qo.x >> 24) & 0xffu), (d2)); \
        la[4*64 + dst_col] = dequant_pair((schar)(_qe.y & 0xffu),         (schar)(_qo.y & 0xffu),         (d2)); \
        la[5*64 + dst_col] = dequant_pair((schar)((_qe.y >> 8) & 0xffu),  (schar)((_qo.y >> 8) & 0xffu),  (d2)); \
        la[6*64 + dst_col] = dequant_pair((schar)((_qe.y >> 16) & 0xffu), (schar)((_qo.y >> 16) & 0xffu), (d2)); \
        la[7*64 + dst_col] = dequant_pair((schar)((_qe.y >> 24) & 0xffu), (schar)((_qo.y >> 24) & 0xffu), (d2)); \
        lb[0*64 + dst_col] = (half2)((be).s0, (bo).s0); lb[1*64 + dst_col] = (half2)((be).s1, (bo).s1); \
        lb[2*64 + dst_col] = (half2)((be).s2, (bo).s2); lb[3*64 + dst_col] = (half2)((be).s3, (bo).s3); \
        lb[4*64 + dst_col] = (half2)((be).s4, (bo).s4); lb[5*64 + dst_col] = (half2)((be).s5, (bo).s5); \
        lb[6*64 + dst_col] = (half2)((be).s6, (bo).s6); lb[7*64 + dst_col] = (half2)((be).s7, (bo).s7); \
    } while (0)

    // Prologue tile 0
    {
        half2 d2; ushort4 qe_u, qo_u;
        LOAD_Q8_BLOCK(0u, d2, qe_u, qo_u);
        half8 be = b_v0 ? __builtin_astype(*Bp0, half8) : (half8)0;
        half8 bo = b_v1 ? __builtin_astype(*Bp1, half8) : (half8)0;
        Bp0 += 4; Bp1 += 4;
        WRITE_Q8_AND_B(0, d2, qe_u, qo_u, be, bo);
    }
    __builtin_amdgcn_s_barrier();

    uint buf = 0u;
    for (uint t = 0; t + 1u < nb; ++t) {
        half2 d2; ushort4 qe_u, qo_u;
        LOAD_Q8_BLOCK(t + 1u, d2, qe_u, qo_u);
        half8 be = b_v0 ? __builtin_astype(*Bp0, half8) : (half8)0;
        half8 bo = b_v1 ? __builtin_astype(*Bp1, half8) : (half8)0;
        Bp0 += 4; Bp1 += 4;

        #pragma unroll 4
        for (uint kk = 0; kk < 32u; ++kk) {
            uint xm4 = (kk >> 3) << 1;
            uint4 au = lds_a[buf][kk][tx ^ xm4];
            uint4 bu = lds_b[buf][kk][ty ^ xm4];
            half8 av = __builtin_astype(au, half8);
            half8 bv = __builtin_astype(bu, half8);
            half2 a0 = av.lo.lo, a1 = av.lo.hi, a2 = av.hi.lo, a3 = av.hi.hi;
            PK_FMA_4x2(c0, c1, a0, a1, a2, a3, bv.lo.lo);
            PK_FMA_4x2(c2, c3, a0, a1, a2, a3, bv.lo.hi);
            PK_FMA_4x2(c4, c5, a0, a1, a2, a3, bv.hi.lo);
            PK_FMA_4x2(c6, c7, a0, a1, a2, a3, bv.hi.hi);
        }

        uint nbuf = buf ^ 1u;
        WRITE_Q8_AND_B(nbuf, d2, qe_u, qo_u, be, bo);
        __builtin_amdgcn_s_barrier();
        buf = nbuf;
    }

    #pragma unroll 4
    for (uint kk = 0; kk < 32u; ++kk) {
        uint xm4 = (kk >> 3) << 1;
        uint4 au = lds_a[buf][kk][tx ^ xm4];
        uint4 bu = lds_b[buf][kk][ty ^ xm4];
        half8 av = __builtin_astype(au, half8);
        half8 bv = __builtin_astype(bu, half8);
        half2 a0 = av.lo.lo, a1 = av.lo.hi, a2 = av.hi.lo, a3 = av.hi.hi;
        PK_FMA_4x2(c0, c1, a0, a1, a2, a3, bv.lo.lo);
        PK_FMA_4x2(c2, c3, a0, a1, a2, a3, bv.lo.hi);
        PK_FMA_4x2(c4, c5, a0, a1, a2, a3, bv.hi.lo);
        PK_FMA_4x2(c6, c7, a0, a1, a2, a3, bv.hi.hi);
    }

    STORE_8x8_F32(m0, n0);
}

