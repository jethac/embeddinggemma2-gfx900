#pragma OPENCL EXTENSION cl_khr_fp16 : enable

typedef unsigned int uint;
typedef unsigned short ushort;
typedef half half2 __attribute__((ext_vector_type(2)));
typedef half half4 __attribute__((ext_vector_type(4)));
typedef half half8 __attribute__((ext_vector_type(8)));
typedef float float2 __attribute__((ext_vector_type(2)));
typedef float float4 __attribute__((ext_vector_type(4)));
typedef uint uint2 __attribute__((ext_vector_type(2)));
typedef uint uint4 __attribute__((ext_vector_type(4)));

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

// Compute 16 K-steps from lds_a[buf] and lds_b[buf] using aligned uint4 (ds_read_b128)
#define COMPUTE_K16_FROM_LDS(buf_expr, unroll_n) do { \
    _Pragma(unroll_n) \
    for (uint kk = 0; kk < 16u; ++kk) { \
        uint xm4 = (kk & 12u) >> 1; \
        uint4 au = lds_a[(buf_expr)][kk][tx ^ xm4]; \
        uint4 bu = lds_b[(buf_expr)][kk][ty ^ xm4]; \
        half8 av = __builtin_astype(au, half8); \
        half8 bv = __builtin_astype(bu, half8); \
        half2 a0 = av.lo.lo, a1 = av.lo.hi, a2 = av.hi.lo, a3 = av.hi.hi; \
        PK_FMA_4x2(c0, c1, a0, a1, a2, a3, bv.lo.lo); \
        PK_FMA_4x2(c2, c3, a0, a1, a2, a3, bv.lo.hi); \
        PK_FMA_4x2(c4, c5, a0, a1, a2, a3, bv.hi.lo); \
        PK_FMA_4x2(c6, c7, a0, a1, a2, a3, bv.hi.hi); \
    } \
} while (0)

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
// H3a: 128x128x16 Double-buffered, ds_read_b128, L2 swizzle, 2+ waves/SIMD (<=128 VGPRs)
// ============================================================================
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((amdgpu_waves_per_eu(2, 4)))
__kernel void gemm_h3a_128x128_db_w2(
    __global const half * __restrict__ A,
    __global const half * __restrict__ B,
    __global float * __restrict__ C,
    uint M, uint N, uint K)
{
    __local uint4 lds_a[2][16][16]; // 8 KiB (16-byte aligned!)
    __local uint4 lds_b[2][16][16]; // 8 KiB -> 16.0 KiB total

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

    __global const half4 *Ap0 = (__global const half4 *)(A + a_row0 * K + kbase);
    __global const half4 *Ap1 = (__global const half4 *)(A + (a_row0 + 1u) * K + kbase);
    __global const half4 *Bp0 = (__global const half4 *)(B + (b_v0 ? b_row0 : 0u) * K + kbase);
    __global const half4 *Bp1 = (__global const half4 *)(B + (b_v1 ? (b_row0 + 1u) : 0u) * K + kbase);

    // Prologue tile 0 -> buf 0
    {
        half4 ae = *Ap0, ao = *Ap1;
        half4 be = b_v0 ? *Bp0 : (half4)0;
        half4 bo = b_v1 ? *Bp1 : (half4)0;
        Ap0 += 4; Ap1 += 4; Bp0 += 4; Bp1 += 4;

        __local half2 *la = (__local half2 *)&lds_a[0][kbase][0];
        __local half2 *lb = (__local half2 *)&lds_b[0][kbase][0];
        la[0 * 64 + dst_col] = (half2)(ae.s0, ao.s0);
        la[1 * 64 + dst_col] = (half2)(ae.s1, ao.s1);
        la[2 * 64 + dst_col] = (half2)(ae.s2, ao.s2);
        la[3 * 64 + dst_col] = (half2)(ae.s3, ao.s3);
        lb[0 * 64 + dst_col] = (half2)(be.s0, bo.s0);
        lb[1 * 64 + dst_col] = (half2)(be.s1, bo.s1);
        lb[2 * 64 + dst_col] = (half2)(be.s2, bo.s2);
        lb[3 * 64 + dst_col] = (half2)(be.s3, bo.s3);
    }
    __builtin_amdgcn_s_barrier();

    uint buf = 0u;
    const uint ntiles = K >> 4;
    for (uint t = 0; t + 1u < ntiles; ++t) {
        half4 ae = *Ap0, ao = *Ap1;
        half4 be = b_v0 ? *Bp0 : (half4)0;
        half4 bo = b_v1 ? *Bp1 : (half4)0;
        Ap0 += 4; Ap1 += 4; Bp0 += 4; Bp1 += 4;

        COMPUTE_K16_FROM_LDS(buf, "unroll 2");

        uint nbuf = buf ^ 1u;
        __local half2 *la = (__local half2 *)&lds_a[nbuf][kbase][0];
        __local half2 *lb = (__local half2 *)&lds_b[nbuf][kbase][0];
        la[0 * 64 + dst_col] = (half2)(ae.s0, ao.s0);
        la[1 * 64 + dst_col] = (half2)(ae.s1, ao.s1);
        la[2 * 64 + dst_col] = (half2)(ae.s2, ao.s2);
        la[3 * 64 + dst_col] = (half2)(ae.s3, ao.s3);
        lb[0 * 64 + dst_col] = (half2)(be.s0, bo.s0);
        lb[1 * 64 + dst_col] = (half2)(be.s1, bo.s1);
        lb[2 * 64 + dst_col] = (half2)(be.s2, bo.s2);
        lb[3 * 64 + dst_col] = (half2)(be.s3, bo.s3);

        __builtin_amdgcn_s_barrier();
        buf = nbuf;
    }

    COMPUTE_K16_FROM_LDS(buf, "unroll 2");
    STORE_8x8_F32(m0, n0);
}

// ============================================================================
// H3b: 128x128x16 Double-buffered, ds_read_b128, L2 swizzle, 3+ waves/SIMD (<=84 VGPRs)
// ============================================================================
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((amdgpu_waves_per_eu(3, 4)))
__kernel void gemm_h3b_128x128_db_w3(
    __global const half * __restrict__ A,
    __global const half * __restrict__ B,
    __global float * __restrict__ C,
    uint M, uint N, uint K)
{
    __local uint4 lds_a[2][16][16];
    __local uint4 lds_b[2][16][16];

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

    __global const half4 *Ap0 = (__global const half4 *)(A + a_row0 * K + kbase);
    __global const half4 *Ap1 = (__global const half4 *)(A + (a_row0 + 1u) * K + kbase);
    __global const half4 *Bp0 = (__global const half4 *)(B + (b_v0 ? b_row0 : 0u) * K + kbase);
    __global const half4 *Bp1 = (__global const half4 *)(B + (b_v1 ? (b_row0 + 1u) : 0u) * K + kbase);

    {
        half4 ae = *Ap0, ao = *Ap1;
        half4 be = b_v0 ? *Bp0 : (half4)0;
        half4 bo = b_v1 ? *Bp1 : (half4)0;
        Ap0 += 4; Ap1 += 4; Bp0 += 4; Bp1 += 4;

        __local half2 *la = (__local half2 *)&lds_a[0][kbase][0];
        __local half2 *lb = (__local half2 *)&lds_b[0][kbase][0];
        la[0 * 64 + dst_col] = (half2)(ae.s0, ao.s0);
        la[1 * 64 + dst_col] = (half2)(ae.s1, ao.s1);
        la[2 * 64 + dst_col] = (half2)(ae.s2, ao.s2);
        la[3 * 64 + dst_col] = (half2)(ae.s3, ao.s3);
        lb[0 * 64 + dst_col] = (half2)(be.s0, bo.s0);
        lb[1 * 64 + dst_col] = (half2)(be.s1, bo.s1);
        lb[2 * 64 + dst_col] = (half2)(be.s2, bo.s2);
        lb[3 * 64 + dst_col] = (half2)(be.s3, bo.s3);
    }
    __builtin_amdgcn_s_barrier();

    uint buf = 0u;
    const uint ntiles = K >> 4;
    for (uint t = 0; t + 1u < ntiles; ++t) {
        half4 ae = *Ap0, ao = *Ap1;
        half4 be = b_v0 ? *Bp0 : (half4)0;
        half4 bo = b_v1 ? *Bp1 : (half4)0;
        Ap0 += 4; Ap1 += 4; Bp0 += 4; Bp1 += 4;

        COMPUTE_K16_FROM_LDS(buf, "unroll 2");

        uint nbuf = buf ^ 1u;
        __local half2 *la = (__local half2 *)&lds_a[nbuf][kbase][0];
        __local half2 *lb = (__local half2 *)&lds_b[nbuf][kbase][0];
        la[0 * 64 + dst_col] = (half2)(ae.s0, ao.s0);
        la[1 * 64 + dst_col] = (half2)(ae.s1, ao.s1);
        la[2 * 64 + dst_col] = (half2)(ae.s2, ao.s2);
        la[3 * 64 + dst_col] = (half2)(ae.s3, ao.s3);
        lb[0 * 64 + dst_col] = (half2)(be.s0, bo.s0);
        lb[1 * 64 + dst_col] = (half2)(be.s1, bo.s1);
        lb[2 * 64 + dst_col] = (half2)(be.s2, bo.s2);
        lb[3 * 64 + dst_col] = (half2)(be.s3, bo.s3);

        __builtin_amdgcn_s_barrier();
        buf = nbuf;
    }

    COMPUTE_K16_FROM_LDS(buf, "unroll 2");
    STORE_8x8_F32(m0, n0);
}

// ============================================================================
// H3c: 128x128x32 Single-buffered, global_load_dwordx4 (16B!), ds_read_b128, L2 swizzle
// 16.0 KiB LDS, half as many barriers, 16-byte global loads!
// ============================================================================
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((amdgpu_waves_per_eu(3, 4)))
__kernel void gemm_h3c_128x128_k32_sb(
    __global const half * __restrict__ A,
    __global const half * __restrict__ B,
    __global float * __restrict__ C,
    uint M, uint N, uint K)
{
    __local uint4 lds_a[32][16]; // 8 KiB
    __local uint4 lds_b[32][16]; // 8 KiB -> 16.0 KiB total

    const uint tid = __builtin_amdgcn_workitem_id_x();
    uint tile_m, tile_n;
    swizzle_tile(M, N, 128u, 128u, 8u, &tile_m, &tile_n);
    const uint m0 = tile_m * 128u;
    const uint n0 = tile_n * 128u;

    const uint wave = tid >> 6;
    const uint lane = tid & 63u;
    const uint tx = (wave & 1u) * 8u + (lane & 7u);
    const uint ty = (wave >> 1) * 8u + (lane >> 3);

    const uint r_pair = tid >> 2; // 0..63
    const uint k_blk  = tid & 3u; // 0..3 -> 8 halves per k_blk = 32 halves total!
    const uint dst_col = r_pair ^ (k_blk << 3);
    const uint kbase = 8u * k_blk;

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

    __global const uint4 *Ap0 = (__global const uint4 *)(A + a_row0 * K + kbase);
    __global const uint4 *Ap1 = (__global const uint4 *)(A + (a_row0 + 1u) * K + kbase);
    __global const uint4 *Bp0 = (__global const uint4 *)(B + (b_v0 ? b_row0 : 0u) * K + kbase);
    __global const uint4 *Bp1 = (__global const uint4 *)(B + (b_v1 ? (b_row0 + 1u) : 0u) * K + kbase);

    for (uint kb = 0; kb < K; kb += 32u) {
        half8 ae = __builtin_astype(*Ap0, half8);
        half8 ao = __builtin_astype(*Ap1, half8);
        half8 be = b_v0 ? __builtin_astype(*Bp0, half8) : (half8)0;
        half8 bo = b_v1 ? __builtin_astype(*Bp1, half8) : (half8)0;
        Ap0 += 4; Ap1 += 4; Bp0 += 4; Bp1 += 4;

        __local half2 *la = (__local half2 *)&lds_a[kbase][0];
        __local half2 *lb = (__local half2 *)&lds_b[kbase][0];
        la[0 * 64 + dst_col] = (half2)(ae.s0, ao.s0);
        la[1 * 64 + dst_col] = (half2)(ae.s1, ao.s1);
        la[2 * 64 + dst_col] = (half2)(ae.s2, ao.s2);
        la[3 * 64 + dst_col] = (half2)(ae.s3, ao.s3);
        la[4 * 64 + dst_col] = (half2)(ae.s4, ao.s4);
        la[5 * 64 + dst_col] = (half2)(ae.s5, ao.s5);
        la[6 * 64 + dst_col] = (half2)(ae.s6, ao.s6);
        la[7 * 64 + dst_col] = (half2)(ae.s7, ao.s7);

        lb[0 * 64 + dst_col] = (half2)(be.s0, bo.s0);
        lb[1 * 64 + dst_col] = (half2)(be.s1, bo.s1);
        lb[2 * 64 + dst_col] = (half2)(be.s2, bo.s2);
        lb[3 * 64 + dst_col] = (half2)(be.s3, bo.s3);
        lb[4 * 64 + dst_col] = (half2)(be.s4, bo.s4);
        lb[5 * 64 + dst_col] = (half2)(be.s5, bo.s5);
        lb[6 * 64 + dst_col] = (half2)(be.s6, bo.s6);
        lb[7 * 64 + dst_col] = (half2)(be.s7, bo.s7);

        __builtin_amdgcn_s_barrier();

        #pragma unroll 4
        for (uint kk = 0; kk < 32u; ++kk) {
            uint xm4 = (kk >> 3) << 1; // k_blk * 2 = 0, 2, 4, 6
            uint4 au = lds_a[kk][tx ^ xm4];
            uint4 bu = lds_b[kk][ty ^ xm4];
            half8 av = __builtin_astype(au, half8);
            half8 bv = __builtin_astype(bu, half8);
            half2 a0 = av.lo.lo, a1 = av.lo.hi, a2 = av.hi.lo, a3 = av.hi.hi;
            PK_FMA_4x2(c0, c1, a0, a1, a2, a3, bv.lo.lo);
            PK_FMA_4x2(c2, c3, a0, a1, a2, a3, bv.lo.hi);
            PK_FMA_4x2(c4, c5, a0, a1, a2, a3, bv.hi.lo);
            PK_FMA_4x2(c6, c7, a0, a1, a2, a3, bv.hi.hi);
        }

        __builtin_amdgcn_s_barrier();
    }

    STORE_8x8_F32(m0, n0);
}

// ============================================================================
// H3d: 64x128x16 Double-buffered (WG=128 threads = 2 wave64s, 12 KiB LDS)
// 2x more workgroups for smaller M (M=512, 768) while keeping full 8x8 tile!
// ============================================================================
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((amdgpu_waves_per_eu(3, 4)))
__kernel void gemm_h3d_64x128_db_w3(
    __global const half * __restrict__ A,
    __global const half * __restrict__ B,
    __global float * __restrict__ C,
    uint M, uint N, uint K)
{
    __local uint4 lds_a[2][16][8];  // 4 KiB
    __local uint4 lds_b[2][16][16]; // 8 KiB -> 12 KiB total

    const uint tid = __builtin_amdgcn_workitem_id_x();
    uint tile_m, tile_n;
    swizzle_tile(M, N, 64u, 128u, 8u, &tile_m, &tile_n);
    const uint m0 = tile_m * 64u;
    const uint n0 = tile_n * 128u;

    const uint wave = tid >> 6; // 0..1
    const uint lane = tid & 63u;
    const uint tx = lane & 7u;               // 0..7 (64 rows)
    const uint ty = wave * 8u + (lane >> 3); // 0..15 (128 cols)

    const uint r_pair = tid >> 2; // 0..31
    const uint k_blk  = tid & 3u; // 0..3
    const uint dst_col_a = r_pair ^ (k_blk << 3);          // 0..31
    const uint dst_col_b0 = r_pair ^ (k_blk << 3);         // 0..31
    const uint dst_col_b1 = (r_pair + 32u) ^ (k_blk << 3); // 32..63
    const uint kbase = 4u * k_blk;

    const uint a_row0  = m0 + 2u * r_pair;
    const uint b_row0  = n0 + 2u * r_pair;
    const uint b_row2  = n0 + 64u + 2u * r_pair;
    const bool bv0 = (b_row0 < N), bv1 = (b_row0 + 1u < N);
    const bool bv2 = (b_row2 < N), bv3 = (b_row2 + 1u < N);

    half2 c0[4] = {(half2)0, (half2)0, (half2)0, (half2)0};
    half2 c1[4] = {(half2)0, (half2)0, (half2)0, (half2)0};
    half2 c2[4] = {(half2)0, (half2)0, (half2)0, (half2)0};
    half2 c3[4] = {(half2)0, (half2)0, (half2)0, (half2)0};
    half2 c4[4] = {(half2)0, (half2)0, (half2)0, (half2)0};
    half2 c5[4] = {(half2)0, (half2)0, (half2)0, (half2)0};
    half2 c6[4] = {(half2)0, (half2)0, (half2)0, (half2)0};
    half2 c7[4] = {(half2)0, (half2)0, (half2)0, (half2)0};

    __global const half4 *Ap0 = (__global const half4 *)(A + a_row0 * K + kbase);
    __global const half4 *Ap1 = (__global const half4 *)(A + (a_row0 + 1u) * K + kbase);
    __global const half4 *Bp0 = (__global const half4 *)(B + (bv0 ? b_row0 : 0u) * K + kbase);
    __global const half4 *Bp1 = (__global const half4 *)(B + (bv1 ? (b_row0 + 1u) : 0u) * K + kbase);
    __global const half4 *Bp2 = (__global const half4 *)(B + (bv2 ? b_row2 : 0u) * K + kbase);
    __global const half4 *Bp3 = (__global const half4 *)(B + (bv3 ? (b_row2 + 1u) : 0u) * K + kbase);

    // Prologue tile 0
    {
        half4 ae = *Ap0, ao = *Ap1;
        half4 b0 = bv0 ? *Bp0 : (half4)0, b1 = bv1 ? *Bp1 : (half4)0;
        half4 b2 = bv2 ? *Bp2 : (half4)0, b3 = bv3 ? *Bp3 : (half4)0;
        Ap0 += 4; Ap1 += 4; Bp0 += 4; Bp1 += 4; Bp2 += 4; Bp3 += 4;

        __local half2 *la = (__local half2 *)&lds_a[0][kbase][0];
        __local half2 *lb = (__local half2 *)&lds_b[0][kbase][0];
        la[0 * 32 + dst_col_a] = (half2)(ae.s0, ao.s0);
        la[1 * 32 + dst_col_a] = (half2)(ae.s1, ao.s1);
        la[2 * 32 + dst_col_a] = (half2)(ae.s2, ao.s2);
        la[3 * 32 + dst_col_a] = (half2)(ae.s3, ao.s3);
        lb[0 * 64 + dst_col_b0] = (half2)(b0.s0, b1.s0);
        lb[1 * 64 + dst_col_b0] = (half2)(b0.s1, b1.s1);
        lb[2 * 64 + dst_col_b0] = (half2)(b0.s2, b1.s2);
        lb[3 * 64 + dst_col_b0] = (half2)(b0.s3, b1.s3);
        lb[0 * 64 + dst_col_b1] = (half2)(b2.s0, b3.s0);
        lb[1 * 64 + dst_col_b1] = (half2)(b2.s1, b3.s1);
        lb[2 * 64 + dst_col_b1] = (half2)(b2.s2, b3.s2);
        lb[3 * 64 + dst_col_b1] = (half2)(b2.s3, b3.s3);
    }
    __builtin_amdgcn_s_barrier();

    uint buf = 0u;
    const uint ntiles = K >> 4;
    for (uint t = 0; t + 1u < ntiles; ++t) {
        half4 ae = *Ap0, ao = *Ap1;
        half4 b0 = bv0 ? *Bp0 : (half4)0, b1 = bv1 ? *Bp1 : (half4)0;
        half4 b2 = bv2 ? *Bp2 : (half4)0, b3 = bv3 ? *Bp3 : (half4)0;
        Ap0 += 4; Ap1 += 4; Bp0 += 4; Bp1 += 4; Bp2 += 4; Bp3 += 4;

        COMPUTE_K16_FROM_LDS(buf, "unroll 2");

        uint nbuf = buf ^ 1u;
        __local half2 *la = (__local half2 *)&lds_a[nbuf][kbase][0];
        __local half2 *lb = (__local half2 *)&lds_b[nbuf][kbase][0];
        la[0 * 32 + dst_col_a] = (half2)(ae.s0, ao.s0);
        la[1 * 32 + dst_col_a] = (half2)(ae.s1, ao.s1);
        la[2 * 32 + dst_col_a] = (half2)(ae.s2, ao.s2);
        la[3 * 32 + dst_col_a] = (half2)(ae.s3, ao.s3);
        lb[0 * 64 + dst_col_b0] = (half2)(b0.s0, b1.s0);
        lb[1 * 64 + dst_col_b0] = (half2)(b0.s1, b1.s1);
        lb[2 * 64 + dst_col_b0] = (half2)(b0.s2, b1.s2);
        lb[3 * 64 + dst_col_b0] = (half2)(b0.s3, b1.s3);
        lb[0 * 64 + dst_col_b1] = (half2)(b2.s0, b3.s0);
        lb[1 * 64 + dst_col_b1] = (half2)(b2.s1, b3.s1);
        lb[2 * 64 + dst_col_b1] = (half2)(b2.s2, b3.s2);
        lb[3 * 64 + dst_col_b1] = (half2)(b2.s3, b3.s3);

        __builtin_amdgcn_s_barrier();
        buf = nbuf;
    }

    COMPUTE_K16_FROM_LDS(buf, "unroll 2");
    STORE_8x8_F32(m0, n0);
}

