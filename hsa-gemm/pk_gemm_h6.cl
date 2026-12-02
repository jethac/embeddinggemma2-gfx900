#pragma OPENCL EXTENSION cl_khr_fp16 : enable

typedef unsigned int uint;
typedef unsigned long ulong;
typedef unsigned short ushort;
typedef signed char schar;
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

// ============================================================================
// H6a: Pre-repacked SOA Q8_0 (4-byte aligned uint4 qs + half2 scales!)
// Layout per [M/128][K/32] tile:
//   qs_pack: [32][64] ushort (each ushort packs 2 int8 weights for row 2*r, 2*r+1!)
//            -> 32*64*2 = 4096 bytes = 256 uint4s -> 1 global_load_dwordx4 per thread!
//   d_pack:  [64] half2 (scale pair for rows 2*r, 2*r+1!)
//            -> 64*4 = 256 bytes -> 1 scalar/L1 load per thread!
// Exact XOR swizzle baked into qs_pack, ZERO unaligned loads, 1 global_load_dwordx4 for A!
// ============================================================================
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((amdgpu_waves_per_eu(2, 4)))
__kernel void gemm_h6a_128x128_k32_repack_q8(
    __global const uint4 * __restrict__ A_qs,   // [M/128][K/32][256] uint4 (each uint4 = 8 half2-pairs of int8)
    __global const half2 * __restrict__ A_sc,   // [M/128][K/32][64] half2
    __global const half * __restrict__ B,
    __global float * __restrict__ C,
    uint M, uint N, uint K)
{
    __local uint4 lds_a[2][32][16]; // 16 KiB
    __local uint4 lds_b[2][32][16]; // 16 KiB -> 32 KiB

    const uint tid = __builtin_amdgcn_workitem_id_x();
    uint tile_m, tile_n;
    swizzle_tile(M, N, 128u, 128u, 8u, &tile_m, &tile_n);
    const uint m0 = tile_m * 128u;
    const uint n0 = tile_n * 128u;

    const uint wave = tid >> 6;
    const uint lane = tid & 63u;
    const uint tx = (wave & 1u) * 8u + (lane & 7u);
    const uint ty = (wave >> 1) * 8u + (lane >> 3);

    // B loading (standard row-major [N, K])
    const uint r_pair = tid >> 2; // 0..63
    const uint k_blk  = tid & 3u; // 0..3
    const uint dst_col = r_pair ^ (k_blk << 3);
    const uint kbase = 8u * k_blk;
    const uint b_row0 = n0 + 2u * r_pair;
    const bool b_v0 = (b_row0 < N);
    const bool b_v1 = (b_row0 + 1u < N);

    // A_qs layout: for each tile, indexed by [tid]: tid = r_pair*4 + k_blk -> 1 uint4 = 8 pairs of (schar e, schar o) for kk = kbase..kbase+7!
    const uint ntiles = K >> 5;
    __global const uint4 *Aq = A_qs + (tile_m * ntiles) * 256u + tid;
    __global const half2 *As = A_sc + (tile_m * ntiles) * 64u + r_pair;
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

    #define DEQUANT_U32(w, sc) do { \
        schar e0 = (schar)((w) & 0xffu); \
        schar o0 = (schar)(((w) >> 8) & 0xffu); \
        schar e1 = (schar)(((w) >> 16) & 0xffu); \
        schar o1 = (schar)(((w) >> 24) & 0xffu); \
        _p0 = (half2)((half)e0, (half)o0) * (sc); \
        _p1 = (half2)((half)e1, (half)o1) * (sc); \
    } while (0)

    #define WRITE_Q8P(bidx, qv, d2, be, bo) do { \
        __local half2 *la = (__local half2 *)&lds_a[(bidx)][kbase][0]; \
        __local half2 *lb = (__local half2 *)&lds_b[(bidx)][kbase][0]; \
        half2 _p0, _p1; \
        DEQUANT_U32((qv).x, (d2)); la[0*64 + dst_col] = _p0; la[1*64 + dst_col] = _p1; \
        DEQUANT_U32((qv).y, (d2)); la[2*64 + dst_col] = _p0; la[3*64 + dst_col] = _p1; \
        DEQUANT_U32((qv).z, (d2)); la[4*64 + dst_col] = _p0; la[5*64 + dst_col] = _p1; \
        DEQUANT_U32((qv).w, (d2)); la[6*64 + dst_col] = _p0; la[7*64 + dst_col] = _p1; \
        lb[0*64 + dst_col] = (half2)((be).s0, (bo).s0); lb[1*64 + dst_col] = (half2)((be).s1, (bo).s1); \
        lb[2*64 + dst_col] = (half2)((be).s2, (bo).s2); lb[3*64 + dst_col] = (half2)((be).s3, (bo).s3); \
        lb[4*64 + dst_col] = (half2)((be).s4, (bo).s4); lb[5*64 + dst_col] = (half2)((be).s5, (bo).s5); \
        lb[6*64 + dst_col] = (half2)((be).s6, (bo).s6); lb[7*64 + dst_col] = (half2)((be).s7, (bo).s7); \
    } while (0)

    // Prologue tile 0
    {
        uint4 qv = *Aq; half2 d2 = *As;
        half8 be = b_v0 ? __builtin_astype(*Bp0, half8) : (half8)0;
        half8 bo = b_v1 ? __builtin_astype(*Bp1, half8) : (half8)0;
        Aq += 256; As += 64; Bp0 += 4; Bp1 += 4;
        WRITE_Q8P(0, qv, d2, be, bo);
    }
    __builtin_amdgcn_s_barrier();

    uint buf = 0u;
    for (uint t = 0; t + 1u < ntiles; ++t) {
        uint4 qv = *Aq; half2 d2 = *As;
        half8 be = b_v0 ? __builtin_astype(*Bp0, half8) : (half8)0;
        half8 bo = b_v1 ? __builtin_astype(*Bp1, half8) : (half8)0;
        Aq += 256; As += 64; Bp0 += 4; Bp1 += 4;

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
        WRITE_Q8P(nbuf, qv, d2, be, bo);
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

    const uint out_m = m0 + tx * 8u;
    const uint out_n = n0 + ty * 8u;
    const half2 *cols[8] = {c0, c1, c2, c3, c4, c5, c6, c7};
    #pragma unroll
    for (uint ci = 0; ci < 8u; ++ci) {
        uint rn = out_n + ci;
        if (rn < N) {
            __global float2 *Cp = (__global float2 *)(C + rn * M + out_m);
            Cp[0] = (float2)((float)cols[ci][0].x, (float)cols[ci][0].y);
            Cp[1] = (float2)((float)cols[ci][1].x, (float)cols[ci][1].y);
            Cp[2] = (float2)((float)cols[ci][2].x, (float)cols[ci][2].y);
            Cp[3] = (float2)((float)cols[ci][3].x, (float)cols[ci][3].y);
        }
    }
}

// ============================================================================
// H6b: Split-K Pre-repacked F16 (128x128x32 DB, grid_z = split_k!)
// Writes to C_part[sk * N * M] (then tiny reduce kernel sums across sk), OR
// for sk == 1 writes directly to C! Kills tail quantization on M=512, N=2048!
// ============================================================================
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((amdgpu_waves_per_eu(2, 4)))
__kernel void gemm_h6b_128x128_k32_repack_f16_sk(
    __global const uint4 * __restrict__ A_pack,
    __global const half * __restrict__ B,
    __global float * __restrict__ C_part,
    uint M, uint N, uint K, uint split_k)
{
    __local uint4 lds_a[2][32][16];
    __local uint4 lds_b[2][32][16];

    const uint tid = __builtin_amdgcn_workitem_id_x();
    const uint sk  = __builtin_amdgcn_workgroup_id_z();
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
    const uint b_row0 = n0 + 2u * r_pair;
    const bool b_v0 = (b_row0 < N);
    const bool b_v1 = (b_row0 + 1u < N);

    const uint total_tiles = K >> 5;
    const uint tiles_per_sk = total_tiles / split_k;
    const uint t_start = sk * tiles_per_sk;
    const uint k_start = t_start << 5;

    __global const uint4 *Ap = A_pack + (tile_m * total_tiles + t_start) * 512u + tid;
    __global const uint4 *Bp0 = (__global const uint4 *)(B + (b_v0 ? b_row0 : 0u) * K + k_start + kbase);
    __global const uint4 *Bp1 = (__global const uint4 *)(B + (b_v1 ? (b_row0 + 1u) : 0u) * K + k_start + kbase);

    half2 c0[4] = {(half2)0, (half2)0, (half2)0, (half2)0};
    half2 c1[4] = {(half2)0, (half2)0, (half2)0, (half2)0};
    half2 c2[4] = {(half2)0, (half2)0, (half2)0, (half2)0};
    half2 c3[4] = {(half2)0, (half2)0, (half2)0, (half2)0};
    half2 c4[4] = {(half2)0, (half2)0, (half2)0, (half2)0};
    half2 c5[4] = {(half2)0, (half2)0, (half2)0, (half2)0};
    half2 c6[4] = {(half2)0, (half2)0, (half2)0, (half2)0};
    half2 c7[4] = {(half2)0, (half2)0, (half2)0, (half2)0};

    {
        uint4 ap0 = Ap[0], ap1 = Ap[256];
        half8 be = b_v0 ? __builtin_astype(*Bp0, half8) : (half8)0;
        half8 bo = b_v1 ? __builtin_astype(*Bp1, half8) : (half8)0;
        Ap += 512; Bp0 += 4; Bp1 += 4;
        __local uint4 *la = (__local uint4 *)&lds_a[0][0][0];
        la[tid] = ap0; la[tid + 256u] = ap1;
        __local half2 *lb = (__local half2 *)&lds_b[0][kbase][0];
        lb[0*64 + dst_col] = (half2)(be.s0, bo.s0); lb[1*64 + dst_col] = (half2)(be.s1, bo.s1);
        lb[2*64 + dst_col] = (half2)(be.s2, bo.s2); lb[3*64 + dst_col] = (half2)(be.s3, bo.s3);
        lb[4*64 + dst_col] = (half2)(be.s4, bo.s4); lb[5*64 + dst_col] = (half2)(be.s5, bo.s5);
        lb[6*64 + dst_col] = (half2)(be.s6, bo.s6); lb[7*64 + dst_col] = (half2)(be.s7, bo.s7);
    }
    __builtin_amdgcn_s_barrier();

    uint buf = 0u;
    for (uint t = 0; t + 1u < tiles_per_sk; ++t) {
        uint4 ap0 = Ap[0], ap1 = Ap[256];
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
        la[tid] = ap0; la[tid + 256u] = ap1;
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

    __global float *Cout = C_part + (ulong)sk * (ulong)N * (ulong)M;
    const uint out_m = m0 + tx * 8u;
    const uint out_n = n0 + ty * 8u;
    const half2 *cols[8] = {c0, c1, c2, c3, c4, c5, c6, c7};
    #pragma unroll
    for (uint ci = 0; ci < 8u; ++ci) {
        uint rn = out_n + ci;
        if (rn < N) {
            __global float2 *Cp = (__global float2 *)(Cout + rn * M + out_m);
            Cp[0] = (float2)((float)cols[ci][0].x, (float)cols[ci][0].y);
            Cp[1] = (float2)((float)cols[ci][1].x, (float)cols[ci][1].y);
            Cp[2] = (float2)((float)cols[ci][2].x, (float)cols[ci][2].y);
            Cp[3] = (float2)((float)cols[ci][3].x, (float)cols[ci][3].y);
        }
    }
}

__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void reduce_sk_f32(
    __global const float4 * __restrict__ C_part,
    __global float4 * __restrict__ C_out,
    uint nvec4, uint split_k)
{
    uint gid = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    if (gid >= nvec4) return;
    float4 acc = C_part[gid];
    for (uint s = 1u; s < split_k; ++s) {
        acc += C_part[(ulong)s * nvec4 + gid];
    }
    C_out[gid] = acc;
}

