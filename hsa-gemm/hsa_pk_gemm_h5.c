#define _POSIX_C_SOURCE 200809L
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <inttypes.h>
#include <math.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define WARMUPS 3
#define REPEATS 11

typedef struct __attribute__((packed)) {
    uint16_t d;
    int8_t qs[32];
} block_q8_0;

struct agents { hsa_agent_t cpu, gpu; bool have_cpu, have_gpu; };
struct regions { hsa_region_t kernarg, cpu_global, gpu_global; bool have_kernarg, have_cpu_global, have_gpu_global; };
struct kernel { const char *name; uint64_t object; uint32_t kernarg_size, group_size, private_size; };
struct context {
    struct agents agents;
    struct regions regions;
    hsa_executable_t executable;
    hsa_code_object_reader_t reader;
    hsa_queue_t *queue;
    uint64_t timestamp_frequency;
};

static void fail(hsa_status_t st, const char *w) {
    if (st == HSA_STATUS_SUCCESS) return;
    const char *m = NULL; hsa_status_string(st, &m);
    fprintf(stderr, "FATAL %s: %s (0x%x)\n", w, m ? m : "?", st); exit(1);
}
static hsa_status_t find_agent(hsa_agent_t a, void *d) {
    struct agents *ag = d; hsa_device_type_t t;
    fail(hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &t), "dev");
    if (t == HSA_DEVICE_TYPE_CPU && !ag->have_cpu) { ag->cpu = a; ag->have_cpu = true; }
    if (t == HSA_DEVICE_TYPE_GPU && !ag->have_gpu) { ag->gpu = a; ag->have_gpu = true; }
    return HSA_STATUS_SUCCESS;
}
static hsa_status_t find_cpu_region(hsa_region_t reg, void *d) {
    struct regions *r = d; hsa_region_segment_t s; hsa_region_global_flag_t f = 0; bool al = false;
    fail(hsa_region_get_info(reg, HSA_REGION_INFO_SEGMENT, &s), "cs");
    if (s != HSA_REGION_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;
    fail(hsa_region_get_info(reg, HSA_REGION_INFO_GLOBAL_FLAGS, &f), "cf");
    fail(hsa_region_get_info(reg, HSA_REGION_INFO_RUNTIME_ALLOC_ALLOWED, &al), "ca");
    if ((f & HSA_REGION_GLOBAL_FLAG_KERNARG) && !r->have_kernarg) { r->kernarg = reg; r->have_kernarg = true; }
    if (al && !(f & HSA_REGION_GLOBAL_FLAG_KERNARG) && !r->have_cpu_global) { r->cpu_global = reg; r->have_cpu_global = true; }
    return HSA_STATUS_SUCCESS;
}
static hsa_status_t find_gpu_region(hsa_region_t reg, void *d) {
    struct regions *r = d; hsa_region_segment_t s; hsa_region_global_flag_t f = 0; bool al = false;
    fail(hsa_region_get_info(reg, HSA_REGION_INFO_SEGMENT, &s), "gs");
    if (s != HSA_REGION_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;
    fail(hsa_region_get_info(reg, HSA_REGION_INFO_GLOBAL_FLAGS, &f), "gf");
    fail(hsa_region_get_info(reg, HSA_REGION_INFO_RUNTIME_ALLOC_ALLOWED, &al), "ga");
    if (al && (f & HSA_REGION_GLOBAL_FLAG_COARSE_GRAINED) && !r->have_gpu_global) { r->gpu_global = reg; r->have_gpu_global = true; }
    return HSA_STATUS_SUCCESS;
}
static void queue_error(hsa_status_t st, hsa_queue_t *q, void *d) { (void)q; (void)d; fprintf(stderr, "qerr 0x%x\n", st); }
static void *read_file(const char *p, size_t *sz) {
    FILE *f = fopen(p, "rb"); if (!f) { perror(p); exit(1); }
    fseek(f, 0, SEEK_END); *sz = (size_t)ftell(f); fseek(f, 0, SEEK_SET);
    void *b = malloc(*sz); if (fread(b, 1, *sz, f) != *sz) { perror("fread"); exit(1); }
    fclose(f); return b;
}
static struct kernel get_kernel(struct context *ctx, const char *name) {
    struct kernel k = {.name = name}; hsa_executable_symbol_t sym; char kd[256];
    snprintf(kd, sizeof(kd), "%s.kd", name);
    if (hsa_executable_get_symbol_by_name(ctx->executable, kd, &ctx->agents.gpu, &sym) != HSA_STATUS_SUCCESS)
        fail(hsa_executable_get_symbol_by_name(ctx->executable, name, &ctx->agents.gpu, &sym), name);
    fail(hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &k.object), "ko");
    fail(hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE, &k.kernarg_size), "ka");
    fail(hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE, &k.group_size), "gs");
    fail(hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE, &k.private_size), "ps");
    return k;
}
static double dispatch_2d(struct context *ctx, const struct kernel *k, void *karg, uint32_t gx, uint32_t gy, uint16_t lx, uint16_t ly) {
    hsa_signal_t sig; fail(hsa_signal_create(1, 0, NULL, &sig), "sig");
    uint64_t idx = hsa_queue_add_write_index_relaxed(ctx->queue, 1);
    hsa_kernel_dispatch_packet_t *pkt = &((hsa_kernel_dispatch_packet_t *)ctx->queue->base_address)[idx % ctx->queue->size];
    memset(pkt, 0, sizeof(*pkt));
    pkt->workgroup_size_x = lx; pkt->workgroup_size_y = ly; pkt->workgroup_size_z = 1;
    pkt->grid_size_x = gx; pkt->grid_size_y = gy; pkt->grid_size_z = 1;
    pkt->private_segment_size = k->private_size; pkt->group_segment_size = k->group_size;
    pkt->kernel_object = k->object; pkt->kernarg_address = karg; pkt->completion_signal = sig;
    uint16_t setup = 2u << HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS;
    uint16_t hdr = (HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE) |
        (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE) |
        (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE);
    atomic_store_explicit((_Atomic uint32_t *)pkt, (uint32_t)hdr | ((uint32_t)setup << 16), memory_order_release);
    hsa_signal_store_relaxed(ctx->queue->doorbell_signal, (hsa_signal_value_t)idx);
    if (hsa_signal_wait_scacquire(sig, HSA_SIGNAL_CONDITION_EQ, 0, 10ull * 1000000000ull, HSA_WAIT_STATE_BLOCKED) != 0) { fprintf(stderr, "timeout\n"); exit(1); }
    hsa_amd_profiling_dispatch_time_t t;
    fail(hsa_amd_profiling_get_dispatch_time(ctx->agents.gpu, sig, &t), "ts");
    fail(hsa_signal_destroy(sig), "sd");
    return (double)(t.end - t.start) * 1000.0 / (double)ctx->timestamp_frequency;
}
static void copy_sync(void *dst, hsa_agent_t da, const void *src, hsa_agent_t sa, size_t bytes) {
    hsa_signal_t sig; fail(hsa_signal_create(1, 0, NULL, &sig), "csig");
    fail(hsa_amd_memory_async_copy(dst, da, src, sa, bytes, 0, NULL, sig), "acpy");
    hsa_signal_wait_scacquire(sig, HSA_SIGNAL_CONDITION_EQ, 0, 10ull * 1000000000ull, HSA_WAIT_STATE_BLOCKED);
    fail(hsa_signal_destroy(sig), "csd");
}
static uint16_t f32_to_f16(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = ((int32_t)((x >> 23) & 0xffu)) - 127 + 15;
    uint32_t mant = x & 0x007fffffu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x1000u) >> 13));
}
static float f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16, exp = (h >> 10) & 0x1fu, mant = h & 0x03ffu, out;
    if (exp == 0) {
        if (mant == 0) out = sign;
        else { exp = 1; while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; } mant &= 0x03ffu; out = sign | ((exp + 127 - 15) << 23) | (mant << 13); }
    } else if (exp == 31) out = sign | 0x7f800000u | (mant << 13);
    else out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    float f; memcpy(&f, &out, 4); return f;
}
static uint32_t rng_state = 0x12345678u;
static float rand_norm(float scale) {
    float s = 0.0f;
    for (int i = 0; i < 6; i++) { rng_state = rng_state * 1664525u + 1013904223u; s += ((float)(rng_state >> 8) * (1.0f / 16777216.0f)) - 0.5f; }
    return s * scale * 1.41421356f;
}
static int cmp_dbl(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }

struct shape { const char *label; uint32_t M, N, K; double vk_tflops; };

// Mode: 0 = row-major F16 A, 1 = pre-repacked F16 A [M/128][K/32][32][64] half2 XOR-swizzled, 2 = GGUF Q8_0 A
static void run_suite(struct context *ctx, const char *kname, uint32_t bm, uint32_t bn, uint16_t lx, int mode,
                      const struct shape *shapes, int nshapes,
                      uint16_t *h_A, uint16_t *h_A_aux, uint16_t *h_B, float *h_C,
                      void *d_A, void *d_B, void *d_C) {
    struct kernel k = get_kernel(ctx, kname);
    printf("\n=== Kernel: %s (mode=%d BM=%u BN=%u WG=%u LDS=%u B) ===\n", kname, mode, bm, bn, lx, k.group_size);
    printf("%-24s %6s %6s %6s | %8s %8s %8s | %8s | %8s %9s\n",
           "Shape", "M", "N", "K", "med(ms)", "min(ms)", "TFLOP/s", "vs VkR7", "max_err", "cosine");
    printf("---------------------------------------------------------------------------------------------------------\n");

    void *karg = NULL;
    fail(hsa_memory_allocate(ctx->regions.kernarg, 64, &karg), "karg");

    for (int si = 0; si < nshapes; si++) {
        uint32_t M = shapes[si].M, N = shapes[si].N, K = shapes[si].K;
        float scA = 1.0f / sqrtf((float)K);
        rng_state = 0x1337u + (uint32_t)si * 997u;
        for (size_t i = 0; i < (size_t)M * K; i++) h_A[i] = f32_to_f16(rand_norm(scA));
        for (size_t i = 0; i < (size_t)N * K; i++) h_B[i] = f32_to_f16(rand_norm(1.0f));

        if (mode == 0) {
            copy_sync(d_A, ctx->agents.gpu, h_A, ctx->agents.cpu, (size_t)M * K * 2);
        } else if (mode == 1) {
            // Pack A into [M/128][K/32][32][64] half2 with XOR swizzle (k_blk << 3)
            uint32_t ntm = M / 128u, ntk = K / 32u;
            uint32_t *dst32 = (uint32_t *)h_A_aux;
            for (uint32_t tm = 0; tm < ntm; tm++) {
                for (uint32_t tk = 0; tk < ntk; tk++) {
                    uint32_t *tile = dst32 + ((size_t)(tm * ntk + tk) * 32u * 64u);
                    for (uint32_t kk = 0; kk < 32u; kk++) {
                        uint32_t k_blk = kk >> 3;
                        for (uint32_t rp = 0; rp < 64u; rp++) {
                            uint16_t lo = h_A[(size_t)(tm * 128u + 2u * rp) * K + tk * 32u + kk];
                            uint16_t hi = h_A[(size_t)(tm * 128u + 2u * rp + 1u) * K + tk * 32u + kk];
                            uint32_t col = rp ^ (k_blk << 3);
                            tile[kk * 64u + col] = (uint32_t)lo | ((uint32_t)hi << 16);
                        }
                    }
                }
            }
            copy_sync(d_A, ctx->agents.gpu, h_A_aux, ctx->agents.cpu, (size_t)M * K * 2);
        } else if (mode == 2) {
            // Quantize h_A -> GGUF block_q8_0 AND write dequantized values back to h_A for exact Q8 reference?
            // No, compare against TRUE FP32 ref of original F16 weights (real end-to-end quantization cosine!)
            uint32_t nb = K / 32u;
            block_q8_0 *qb = (block_q8_0 *)h_A_aux;
            for (uint32_t m = 0; m < M; m++) {
                for (uint32_t b = 0; b < nb; b++) {
                    float vals[32], amax = 0.0f;
                    for (int j = 0; j < 32; j++) {
                        vals[j] = f16_to_f32(h_A[(size_t)m * K + b * 32u + j]);
                        if (fabsf(vals[j]) > amax) amax = fabsf(vals[j]);
                    }
                    float d = amax / 127.0f;
                    float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
                    block_q8_0 *dst = &qb[(size_t)m * nb + b];
                    dst->d = f32_to_f16(d);
                    for (int j = 0; j < 32; j++) {
                        int v = (int)lrintf(vals[j] * id);
                        if (v > 127) v = 127; if (v < -127) v = -127;
                        dst->qs[j] = (int8_t)v;
                    }
                }
            }
            copy_sync(d_A, ctx->agents.gpu, h_A_aux, ctx->agents.cpu, (size_t)M * nb * sizeof(block_q8_0));
        }
        copy_sync(d_B, ctx->agents.gpu, h_B, ctx->agents.cpu, (size_t)N * K * 2);

        struct { void *A, *B, *C; uint32_t M, N, K; } args = { d_A, d_B, d_C, M, N, K };
        memset(karg, 0, 64); memcpy(karg, &args, sizeof(args));
        uint32_t gx = ((M + bm - 1) / bm) * lx;
        uint32_t gy = (N + bn - 1) / bn;

        for (int w = 0; w < WARMUPS; w++) (void)dispatch_2d(ctx, &k, karg, gx, gy, lx, 1);
        double times[REPEATS];
        for (int r = 0; r < REPEATS; r++) times[r] = dispatch_2d(ctx, &k, karg, gx, gy, lx, 1);
        qsort(times, REPEATS, sizeof(double), cmp_dbl);
        double med_ms = times[REPEATS / 2], min_ms = times[0];
        double tflops = (2.0 * (double)M * (double)N * (double)K) / (med_ms * 1.0e9);

        copy_sync(h_C, ctx->agents.cpu, d_C, ctx->agents.gpu, (size_t)N * M * 4);
        double dot = 0, na = 0, nb_n = 0, max_err = 0;
        for (int s = 0; s < 512; s++) {
            uint32_t rn = ((uint32_t)s * 37u) % N, rm = ((uint32_t)s * 131u) % M;
            double ref = 0.0;
            for (uint32_t kk = 0; kk < K; kk++) ref += (double)f16_to_f32(h_A[(size_t)rm * K + kk]) * (double)f16_to_f32(h_B[(size_t)rn * K + kk]);
            double got = (double)h_C[(size_t)rn * M + rm];
            double err = fabs(got - ref); if (err > max_err) max_err = err;
            dot += got * ref; na += got * got; nb_n += ref * ref;
        }
        double cos_sim = dot / (sqrt(na * nb_n) + 1e-30);
        printf("%-24s %6u %6u %6u | %8.4f %8.4f %8.3f | %7.2fx | %8.5f %9.6f\n",
               shapes[si].label, M, N, K, med_ms, min_ms, tflops, tflops / shapes[si].vk_tflops, max_err, cos_sim);
    }
    hsa_memory_free(karg);
}

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    struct context ctx = {0};
    fail(hsa_init(), "init");
    fail(hsa_iterate_agents(find_agent, &ctx.agents), "agents");
    hsa_profile_t prof; fail(hsa_agent_get_info(ctx.agents.gpu, HSA_AGENT_INFO_PROFILE, &prof), "prof");
    fail(hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &ctx.timestamp_frequency), "ts");
    fail(hsa_agent_iterate_regions(ctx.agents.cpu, find_cpu_region, &ctx.regions), "cr");
    fail(hsa_agent_iterate_regions(ctx.agents.gpu, find_gpu_region, &ctx.regions), "gr");

    size_t sz = 0; void *buf = read_file(argv[1], &sz);
    fail(hsa_code_object_reader_create_from_memory(buf, sz, &ctx.reader), "rd");
    fail(hsa_executable_create_alt(prof, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT, NULL, &ctx.executable), "ex");
    fail(hsa_executable_load_agent_code_object(ctx.executable, ctx.agents.gpu, ctx.reader, NULL, NULL), "ld");
    fail(hsa_executable_freeze(ctx.executable, NULL), "frz");
    uint32_t qsz = 0; fail(hsa_agent_get_info(ctx.agents.gpu, HSA_AGENT_INFO_QUEUE_MIN_SIZE, &qsz), "qsz");
    fail(hsa_queue_create(ctx.agents.gpu, qsz, HSA_QUEUE_TYPE_MULTI, queue_error, NULL, UINT32_MAX, UINT32_MAX, &ctx.queue), "qc");
    fail(hsa_amd_profiling_set_profiler_enabled(ctx.queue, 1), "pr");

    const struct shape shapes[] = {
        {"Vision MLP up/gate",   3072, 2304,  768, 8.26},
        {"Vision MLP down",       768, 2304, 3072, 7.13},
        {"Vision QKV/out",        768, 2304,  768, 7.18},
        {"Backbone b8 up/gate",  2048, 2048,  512, 8.20},
        {"Backbone b8 down",      512, 2048, 2048, 7.20},
        {"Backbone img up/gate", 2048,  260,  512, 5.50},
        {"Square 4096 roof",     4096, 4096, 1024, 8.51},
    };
    int nshapes = (int)(sizeof(shapes) / sizeof(shapes[0]));

    size_t max_ab = 4096ull * 4096ull * 2ull;
    size_t max_c  = 4096ull * 4096ull * 4ull;
    uint16_t *h_A, *h_A_aux, *h_B; float *h_C; void *d_A, *d_B, *d_C;
    fail(hsa_memory_allocate(ctx.regions.cpu_global, max_ab, (void**)&h_A), "hA");
    fail(hsa_memory_allocate(ctx.regions.cpu_global, max_ab, (void**)&h_A_aux), "hAa");
    fail(hsa_memory_allocate(ctx.regions.cpu_global, max_ab, (void**)&h_B), "hB");
    fail(hsa_memory_allocate(ctx.regions.cpu_global, max_c,  (void**)&h_C), "hC");
    fail(hsa_memory_allocate(ctx.regions.gpu_global, max_ab, &d_A), "dA");
    fail(hsa_memory_allocate(ctx.regions.gpu_global, max_ab, &d_B), "dB");
    fail(hsa_memory_allocate(ctx.regions.gpu_global, max_c,  &d_C), "dC");

    run_suite(&ctx, "gemm_h5a_64x64_k32_w1",          64,  64,  64, 0, shapes, nshapes, h_A, h_A_aux, h_B, h_C, d_A, d_B, d_C);
    run_suite(&ctx, "gemm_h5b_128x128_k32_repack_f16",128, 128, 256, 1, shapes, nshapes, h_A, h_A_aux, h_B, h_C, d_A, d_B, d_C);
    run_suite(&ctx, "gemm_h5c_128x128_k32_q8_0",      128, 128, 256, 2, shapes, nshapes, h_A, h_A_aux, h_B, h_C, d_A, d_B, d_C);

    hsa_memory_free(d_C); hsa_memory_free(d_B); hsa_memory_free(d_A);
    hsa_memory_free(h_C); hsa_memory_free(h_B); hsa_memory_free(h_A_aux); hsa_memory_free(h_A);
    hsa_queue_destroy(ctx.queue); hsa_executable_destroy(ctx.executable);
    hsa_code_object_reader_destroy(ctx.reader); free(buf); hsa_shut_down();
    return 0;
}

