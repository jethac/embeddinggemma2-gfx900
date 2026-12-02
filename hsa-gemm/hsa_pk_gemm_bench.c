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

struct agents { hsa_agent_t cpu, gpu; bool have_cpu, have_gpu; };
struct regions {
    hsa_region_t kernarg, cpu_global, gpu_global;
    bool have_kernarg, have_cpu_global, have_gpu_global;
};
struct kernel {
    const char *name;
    uint64_t object;
    uint32_t kernarg_size, group_size, private_size;
};
struct context {
    struct agents agents;
    struct regions regions;
    hsa_executable_t executable;
    hsa_code_object_reader_t reader;
    hsa_queue_t *queue;
    uint64_t timestamp_frequency;
};

static void fail(hsa_status_t status, const char *what) {
    if (status == HSA_STATUS_SUCCESS) return;
    const char *msg = NULL;
    hsa_status_string(status, &msg);
    fprintf(stderr, "FATAL %s: %s (0x%x)\n", what, msg ? msg : "unknown", status);
    exit(1);
}

static hsa_status_t find_agent(hsa_agent_t agent, void *data) {
    struct agents *a = data;
    hsa_device_type_t type;
    fail(hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type), "agent type");
    if (type == HSA_DEVICE_TYPE_CPU && !a->have_cpu) { a->cpu = agent; a->have_cpu = true; }
    if (type == HSA_DEVICE_TYPE_GPU && !a->have_gpu) { a->gpu = agent; a->have_gpu = true; }
    return HSA_STATUS_SUCCESS;
}

static hsa_status_t find_cpu_region(hsa_region_t region, void *data) {
    struct regions *r = data;
    hsa_region_segment_t seg;
    hsa_region_global_flag_t flags = 0;
    bool alloc = false;
    fail(hsa_region_get_info(region, HSA_REGION_INFO_SEGMENT, &seg), "cpu seg");
    if (seg != HSA_REGION_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;
    fail(hsa_region_get_info(region, HSA_REGION_INFO_GLOBAL_FLAGS, &flags), "cpu flags");
    fail(hsa_region_get_info(region, HSA_REGION_INFO_RUNTIME_ALLOC_ALLOWED, &alloc), "cpu alloc");
    if ((flags & HSA_REGION_GLOBAL_FLAG_KERNARG) && !r->have_kernarg) { r->kernarg = region; r->have_kernarg = true; }
    if (alloc && !(flags & HSA_REGION_GLOBAL_FLAG_KERNARG) && !r->have_cpu_global) { r->cpu_global = region; r->have_cpu_global = true; }
    return HSA_STATUS_SUCCESS;
}

static hsa_status_t find_gpu_region(hsa_region_t region, void *data) {
    struct regions *r = data;
    hsa_region_segment_t seg;
    hsa_region_global_flag_t flags = 0;
    bool alloc = false;
    fail(hsa_region_get_info(region, HSA_REGION_INFO_SEGMENT, &seg), "gpu seg");
    if (seg != HSA_REGION_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;
    fail(hsa_region_get_info(region, HSA_REGION_INFO_GLOBAL_FLAGS, &flags), "gpu flags");
    fail(hsa_region_get_info(region, HSA_REGION_INFO_RUNTIME_ALLOC_ALLOWED, &alloc), "gpu alloc");
    if (alloc && (flags & HSA_REGION_GLOBAL_FLAG_COARSE_GRAINED) && !r->have_gpu_global) { r->gpu_global = region; r->have_gpu_global = true; }
    return HSA_STATUS_SUCCESS;
}

static void queue_error(hsa_status_t status, hsa_queue_t *source, void *data) {
    (void)source; (void)data;
    const char *msg = NULL;
    hsa_status_string(status, &msg);
    fprintf(stderr, "async queue error: %s (0x%x)\n", msg ? msg : "unknown", status);
}

static void *read_file(const char *path, size_t *size) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END); long end = ftell(f); fseek(f, 0, SEEK_SET);
    *size = (size_t)end;
    void *buf = malloc(*size);
    if (!buf || fread(buf, 1, *size, f) != *size) { perror("fread"); exit(1); }
    fclose(f);
    return buf;
}

static struct kernel get_kernel(struct context *ctx, const char *name) {
    struct kernel k = {.name = name};
    hsa_executable_symbol_t sym;
    char kd_name[256];
    snprintf(kd_name, sizeof(kd_name), "%s.kd", name);
    hsa_status_t st = hsa_executable_get_symbol_by_name(ctx->executable, kd_name, &ctx->agents.gpu, &sym);
    if (st != HSA_STATUS_SUCCESS) {
        fail(hsa_executable_get_symbol_by_name(ctx->executable, name, &ctx->agents.gpu, &sym), name);
    }
    fail(hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &k.object), "kobj");
    fail(hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE, &k.kernarg_size), "karg_sz");
    fail(hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE, &k.group_size), "grp_sz");
    fail(hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE, &k.private_size), "priv_sz");
    return k;
}

static double dispatch_2d(struct context *ctx, const struct kernel *k, void *kernarg,
                          uint32_t gx, uint32_t gy, uint16_t lx, uint16_t ly) {
    hsa_signal_t sig;
    fail(hsa_signal_create(1, 0, NULL, &sig), "sig create");
    uint64_t idx = hsa_queue_add_write_index_relaxed(ctx->queue, 1);
    hsa_kernel_dispatch_packet_t *pkt =
        &((hsa_kernel_dispatch_packet_t *)ctx->queue->base_address)[idx % ctx->queue->size];
    memset(pkt, 0, sizeof(*pkt));
    pkt->workgroup_size_x = lx; pkt->workgroup_size_y = ly; pkt->workgroup_size_z = 1;
    pkt->grid_size_x = gx; pkt->grid_size_y = gy; pkt->grid_size_z = 1;
    pkt->private_segment_size = k->private_size;
    pkt->group_segment_size = k->group_size;
    pkt->kernel_object = k->object;
    pkt->kernarg_address = kernarg;
    pkt->completion_signal = sig;
    uint16_t setup = 2u << HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS;
    uint16_t header = (HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE) |
        (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE) |
        (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE);
    atomic_store_explicit((_Atomic uint32_t *)pkt, (uint32_t)header | ((uint32_t)setup << 16), memory_order_release);
    hsa_signal_store_relaxed(ctx->queue->doorbell_signal, (hsa_signal_value_t)idx);
    hsa_signal_value_t fin = hsa_signal_wait_scacquire(sig, HSA_SIGNAL_CONDITION_EQ, 0, 10ull * 1000000000ull, HSA_WAIT_STATE_BLOCKED);
    if (fin != 0) { fprintf(stderr, "%s dispatch timeout\n", k->name); exit(1); }
    hsa_amd_profiling_dispatch_time_t t;
    fail(hsa_amd_profiling_get_dispatch_time(ctx->agents.gpu, sig, &t), "timestamps");
    fail(hsa_signal_destroy(sig), "sig destroy");
    return (double)(t.end - t.start) * 1000.0 / (double)ctx->timestamp_frequency;
}

static void copy_sync(struct context *ctx, void *dst, hsa_agent_t da, const void *src, hsa_agent_t sa, size_t bytes) {
    hsa_signal_t sig;
    fail(hsa_signal_create(1, 0, NULL, &sig), "copy sig");
    fail(hsa_amd_memory_async_copy(dst, da, src, sa, bytes, 0, NULL, sig), "async copy");
    hsa_signal_wait_scacquire(sig, HSA_SIGNAL_CONDITION_EQ, 0, 10ull * 1000000000ull, HSA_WAIT_STATE_BLOCKED);
    fail(hsa_signal_destroy(sig), "copy sig destroy");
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
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x03ffu;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) out = sign;
        else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03ffu;
            out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7f800000u | (mant << 13);
    } else {
        out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f; memcpy(&f, &out, 4); return f;
}

static uint32_t rng_state = 0x12345678u;
static float rand_normal_approx(float scale) {
    // Sum of 6 uniforms in [-0.5, 0.5] -> std ~ sqrt(6/12) = 0.7071
    float s = 0.0f;
    for (int i = 0; i < 6; i++) {
        rng_state = rng_state * 1664525u + 1013904223u;
        s += ((float)(rng_state >> 8) * (1.0f / 16777216.0f)) - 0.5f;
    }
    return s * scale * 1.41421356f;
}

static int cmp_dbl(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

struct shape { const char *label; uint32_t M, N, K; double vk_tflops; };

static void bench_kernel_on_shapes(struct context *ctx, const char *kname, uint32_t bm, uint32_t bn, uint16_t lx,
                                   const struct shape *shapes, int nshapes,
                                   uint16_t *h_A, uint16_t *h_B, float *h_C,
                                   void *d_A, void *d_B, void *d_C) {
    struct kernel k = get_kernel(ctx, kname);
    printf("\n=== Kernel: %s (BM=%u BN=%u WG=%u LDS=%u B, priv=%u B, karg=%u B) ===\n",
           kname, bm, bn, lx, k.group_size, k.private_size, k.kernarg_size);
    printf("%-24s %6s %6s %6s | %8s %8s %8s | %8s | %8s %9s\n",
           "Shape", "M", "N", "K", "med(ms)", "min(ms)", "TFLOP/s", "vs VkR7", "max_err", "cosine");
    printf("---------------------------------------------------------------------------------------------------------\n");

    void *karg = NULL;
    fail(hsa_memory_allocate(ctx->regions.kernarg, k.kernarg_size < 64 ? 64 : k.kernarg_size, &karg), "karg");

    for (int si = 0; si < nshapes; si++) {
        uint32_t M = shapes[si].M, N = shapes[si].N, K = shapes[si].K;
        size_t szA = (size_t)M * K * sizeof(uint16_t);
        size_t szB = (size_t)N * K * sizeof(uint16_t);
        size_t szC = (size_t)N * M * sizeof(float);

        // Fill realistic Gaussian inputs scaled by 1/sqrt(K) so outputs are O(1)
        float scA = 1.0f / sqrtf((float)K);
        float scB = 1.0f;
        rng_state = 0x1337u + (uint32_t)si * 997u;
        for (size_t i = 0; i < (size_t)M * K; i++) h_A[i] = f32_to_f16(rand_normal_approx(scA));
        for (size_t i = 0; i < (size_t)N * K; i++) h_B[i] = f32_to_f16(rand_normal_approx(scB));
        copy_sync(ctx, d_A, ctx->agents.gpu, h_A, ctx->agents.cpu, szA);
        copy_sync(ctx, d_B, ctx->agents.gpu, h_B, ctx->agents.cpu, szB);

        struct { void *A, *B, *C; uint32_t M, N, K; } args = { d_A, d_B, d_C, M, N, K };
        memset(karg, 0, k.kernarg_size < 64 ? 64 : k.kernarg_size);
        memcpy(karg, &args, sizeof(args));

        uint32_t wgx = (M + bm - 1) / bm;
        uint32_t wgy = (N + bn - 1) / bn;
        uint32_t gx = wgx * lx;
        uint32_t gy = wgy;

        for (int w = 0; w < WARMUPS; w++) (void)dispatch_2d(ctx, &k, karg, gx, gy, lx, 1);
        double times[REPEATS];
        for (int r = 0; r < REPEATS; r++) times[r] = dispatch_2d(ctx, &k, karg, gx, gy, lx, 1);
        qsort(times, REPEATS, sizeof(double), cmp_dbl);
        double med_ms = times[REPEATS / 2];
        double min_ms = times[0];
        double flops = 2.0 * (double)M * (double)N * (double)K;
        double tflops = flops / (med_ms * 1.0e9);

        // Copy back and verify 256 sampled outputs against FP32 CPU reference
        copy_sync(ctx, h_C, ctx->agents.cpu, d_C, ctx->agents.gpu, szC);
        double dot = 0.0, na = 0.0, nb = 0.0, max_err = 0.0;
        for (int s = 0; s < 512; s++) {
            uint32_t rn = ((uint32_t)s * 37u) % N;
            uint32_t rm = ((uint32_t)s * 131u) % M;
            double ref = 0.0;
            const uint16_t *ar = h_A + (size_t)rm * K;
            const uint16_t *br = h_B + (size_t)rn * K;
            for (uint32_t kk = 0; kk < K; kk++) ref += (double)f16_to_f32(ar[kk]) * (double)f16_to_f32(br[kk]);
            double got = (double)h_C[(size_t)rn * M + rm];
            double err = fabs(got - ref);
            if (err > max_err) max_err = err;
            dot += got * ref;
            na += got * got;
            nb += ref * ref;
        }
        double cos_sim = dot / (sqrt(na * nb) + 1e-30);
        printf("%-24s %6u %6u %6u | %8.4f %8.4f %8.3f | %7.2fx | %8.5f %9.6f\n",
               shapes[si].label, M, N, K, med_ms, min_ms, tflops,
               shapes[si].vk_tflops > 0 ? tflops / shapes[si].vk_tflops : 0.0,
               max_err, cos_sim);
    }
    hsa_memory_free(karg);
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s KERNELS.co [k1 k2 ...]\n", argv[0]); return 2; }
    struct context ctx = {0};
    fail(hsa_init(), "hsa_init");
    fail(hsa_iterate_agents(find_agent, &ctx.agents), "agents");
    char name[64] = {0}; hsa_profile_t prof;
    fail(hsa_agent_get_info(ctx.agents.gpu, HSA_AGENT_INFO_NAME, name), "gpu name");
    fail(hsa_agent_get_info(ctx.agents.gpu, HSA_AGENT_INFO_PROFILE, &prof), "gpu prof");
    printf("HSA GPU Agent: %s\n", name);
    fail(hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &ctx.timestamp_frequency), "ts freq");
    fail(hsa_agent_iterate_regions(ctx.agents.cpu, find_cpu_region, &ctx.regions), "cpu reg");
    fail(hsa_agent_iterate_regions(ctx.agents.gpu, find_gpu_region, &ctx.regions), "gpu reg");

    size_t co_sz = 0; void *co_buf = read_file(argv[1], &co_sz);
    fail(hsa_code_object_reader_create_from_memory(co_buf, co_sz, &ctx.reader), "reader");
    fail(hsa_executable_create_alt(prof, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT, NULL, &ctx.executable), "exec create");
    fail(hsa_executable_load_agent_code_object(ctx.executable, ctx.agents.gpu, ctx.reader, NULL, NULL), "load co");
    fail(hsa_executable_freeze(ctx.executable, NULL), "freeze");
    uint32_t qsz = 0;
    fail(hsa_agent_get_info(ctx.agents.gpu, HSA_AGENT_INFO_QUEUE_MIN_SIZE, &qsz), "qsz");
    fail(hsa_queue_create(ctx.agents.gpu, qsz, HSA_QUEUE_TYPE_MULTI, queue_error, NULL, UINT32_MAX, UINT32_MAX, &ctx.queue), "qcreate");
    fail(hsa_amd_profiling_set_profiler_enabled(ctx.queue, 1), "prof");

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

    size_t max_ab = 4096ull * 4096ull * sizeof(uint16_t);
    size_t max_c  = 4096ull * 4096ull * sizeof(float);
    uint16_t *h_A = NULL, *h_B = NULL; float *h_C = NULL;
    void *d_A = NULL, *d_B = NULL, *d_C = NULL;
    fail(hsa_memory_allocate(ctx.regions.cpu_global, max_ab, (void**)&h_A), "h_A");
    fail(hsa_memory_allocate(ctx.regions.cpu_global, max_ab, (void**)&h_B), "h_B");
    fail(hsa_memory_allocate(ctx.regions.cpu_global, max_c,  (void**)&h_C), "h_C");
    fail(hsa_memory_allocate(ctx.regions.gpu_global, max_ab, &d_A), "d_A");
    fail(hsa_memory_allocate(ctx.regions.gpu_global, max_ab, &d_B), "d_B");
    fail(hsa_memory_allocate(ctx.regions.gpu_global, max_c,  &d_C), "d_C");

    if (argc == 2) {
        bench_kernel_on_shapes(&ctx, "gemm_h1_128x128_k16",    128, 128, 256, shapes, nshapes, h_A, h_B, h_C, d_A, d_B, d_C);
        bench_kernel_on_shapes(&ctx, "gemm_h2_128x128_k16_db", 128, 128, 256, shapes, nshapes, h_A, h_B, h_C, d_A, d_B, d_C);
    } else {
        for (int i = 2; i < argc; i++) {
            // Optional format: name:bm:bn:lx
            char buf[256];
            strncpy(buf, argv[i], sizeof(buf) - 1);
            buf[sizeof(buf) - 1] = '\0';
            uint32_t bm = 128, bn = 128; uint16_t lx = 256;
            char *p1 = strchr(buf, ':');
            if (p1) {
                *p1++ = '\0';
                sscanf(p1, "%u:%u:%hu", &bm, &bn, &lx);
            }
            bench_kernel_on_shapes(&ctx, buf, bm, bn, lx, shapes, nshapes, h_A, h_B, h_C, d_A, d_B, d_C);
        }
    }

    hsa_memory_free(d_C); hsa_memory_free(d_B); hsa_memory_free(d_A);
    hsa_memory_free(h_C); hsa_memory_free(h_B); hsa_memory_free(h_A);
    hsa_queue_destroy(ctx.queue);
    hsa_executable_destroy(ctx.executable);
    hsa_code_object_reader_destroy(ctx.reader);
    free(co_buf);
    hsa_shut_down();
    return 0;
}

