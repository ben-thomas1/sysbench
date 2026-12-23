/* Bandwidth: single-thread read sweep, single-thread stores, and DRAM read and
 * copy bandwidth with several threads (time-based, sb_par_run). */
#include "mem/mem_internal.h"
#include "core/platform.h"
#include "core/report.h"
#include "core/thread.h"
#include "core/timer.h"

#include <stdio.h>
#include <string.h>

#define READ_MIN_BYTES  (4ULL << 10)
#define PAR_BLOCK       (4ULL << 20)      /* bytes per sb_par_run work call */
#define PAR_WINDOW_NS   500'000'000ULL

/* --- Single thread --- */

typedef struct {
    void  *buf;
    size_t bytes;
} bw_ctx;

static void read_rep(void *ctx, u64 reps) {
    bw_ctx *c = ctx;
    mem_kern_read(c->buf, c->bytes, reps);
}

static void store128_rep(void *ctx, u64 reps) {
    bw_ctx *c = ctx;
    mem_kern_store128(c->buf, c->bytes, reps);
    mem_kern_drain();
}

static void store256_rep(void *ctx, u64 reps) {
    bw_ctx *c = ctx;
    mem_kern_store256(c->buf, c->bytes, reps);
    mem_kern_drain();
}

static void store_nt_rep(void *ctx, u64 reps) {
    bw_ctx *c = ctx;
    mem_kern_store_nt(c->buf, c->bytes, reps);
    mem_kern_drain();
}

/* GB/s (10^9 B/s) of one pass of `bytes` repeated by fn. */
static sb_status_e measure_gbps(mem_rep_fn fn, void *buf, size_t bytes, f64 *out) {
    bw_ctx      c  = { .buf = buf, .bytes = bytes };
    f64         ns = 0;
    sb_status_e s  = mem_time_best(fn, &c, &ns);
    if (s != SB_OK) { return s; }
    *out = (f64)bytes / ns;
    return SB_OK;
}

static void read_sweep(const mem_arena *a) {
    char title[96], name[64], sz[24];
    snprintf(title, sizeof(title), "Read bandwidth: 1 thread, %s loads, 8 chains", mem_kern_isa);
    sb_report_group(title);
    for (u64 bytes = READ_MIN_BYTES; bytes <= a->bytes; bytes *= 4) {
        snprintf(name, sizeof(name), "Read %s (%s)", sb_fmt_size(bytes, sz, sizeof(sz)), mem_level(bytes));
        f64 v = 0;
        sb_status_e s = measure_gbps(read_rep, a->base, (size_t)bytes, &v);
        if (s == SB_OK) { sb_report_value(name, v, "GB/s", SB_KIND_PEAK); }
        else            { sb_report_error(name, s); }
    }
}

/* Apple P-cores switch between a fast (~140 GB/s) and a slow (~104 GB/s) store
 * mode at the same clock, in spells of up to ~0.9 s (cause unknown). The rounds
 * therefore interleave every case, spreading each one's trials over ~3 s. */
#define STORE_ROUNDS 16

typedef struct {
    mem_rep_fn fn;
    bw_ctx     c;
    u64        reps;
    f64        gbps;   /* best round */
} store_case;

static void store_sweep(const mem_arena *a) {
    const sb_platform *p = sb_platform_get();
    /* Half of each cache, so the buffer fits with room to spare; then DRAM. */
    const struct { const char *level; u64 bytes; } sizes[] = {
        { "L1",   p->l1d_bytes / 2 },
        { "L2",   p->l2_bytes / 2 },
        { "L3",   p->l3_bytes / 2 },
        { "DRAM", a->bytes / 2 },
    };
    enum { DRAM = SB_ARRAY_LEN(sizes) - 1 };
    store_case t[SB_ARRAY_LEN(sizes)][3] = {0};   /* 128 B loop, 256 B loop, non-temporal (DRAM only) */
    sb_report_group("Store bandwidth: 1 thread, best of 128 and 256 B/iter loops");
    sb_report_info("No barrier between passes; one dsb sy / mfence before the timer stops.");

    for (u32 i = 0; i < SB_ARRAY_LEN(sizes); i++) {
        u64 bytes = sizes[i].bytes / MEM_KERN_GRAIN * MEM_KERN_GRAIN;
        if (bytes == 0 || bytes > a->bytes) { continue; }  /* unknown or absent level */
        const mem_rep_fn fns[3] = { store128_rep, store256_rep, i == DRAM ? store_nt_rep : NULL };
        for (u32 k = 0; k < 3 && fns[k] != NULL; k++) {
            t[i][k] = (store_case){ .fn = fns[k], .c = { .buf = a->base, .bytes = (size_t)bytes } };
            sb_status_e s = mem_calibrate(fns[k], &t[i][k].c, &t[i][k].reps);
            if (s != SB_OK) {
                sb_report_error("Store bandwidth", s);
                return;
            }
        }
    }
    for (u32 r = 0; r < STORE_ROUNDS; r++) {
        for (u32 i = 0; i < SB_ARRAY_LEN(sizes); i++) {
            for (u32 k = 0; k < 3; k++) {
                store_case *x = &t[i][k];
                if (x->fn == NULL) { continue; }
                u64 t0 = sb_timer_now_ns();
                x->fn(&x->c, x->reps);
                f64 v = (f64)x->c.bytes * (f64)x->reps / (f64)(sb_timer_now_ns() - t0);
                if (v > x->gbps) { x->gbps = v; }
            }
        }
    }

    char name[64], sz[24];
    for (u32 i = 0; i < SB_ARRAY_LEN(sizes); i++) {
        if (t[i][0].fn == NULL) { continue; }
        snprintf(name, sizeof(name), "Store %s (%s)", sb_fmt_size(t[i][0].c.bytes, sz, sizeof(sz)), sizes[i].level);
        f64 v128 = t[i][0].gbps, v256 = t[i][1].gbps;
        sb_report_value(name, v128 > v256 ? v128 : v256, "GB/s", SB_KIND_PEAK);
    }
    sb_fmt_size(t[DRAM][0].c.bytes, sz, sizeof(sz));
    snprintf(name, sizeof(name), "Store %s, 128 B/iter loop", sz);
    sb_report_value(name, t[DRAM][0].gbps, "GB/s", SB_KIND_MEASURED);
    snprintf(name, sizeof(name), "Store %s, 256 B/iter loop", sz);
    sb_report_value(name, t[DRAM][1].gbps, "GB/s", SB_KIND_MEASURED);
#if defined(__aarch64__)
    sb_report_info("Apple cores skip reading a line before overwriting it only for some loop");
    sb_report_info("shapes (here 128 B/iter); reading each line first halves DRAM store speed.");
#else
    sb_report_info("Cached x86 stores read each line before writing it (RFO); non-temporal don't.");
#endif
    snprintf(name, sizeof(name), "Store %s, non-temporal", sz);
    sb_report_value(name, t[DRAM][2].gbps, "GB/s", SB_KIND_MEASURED);
#if defined(__aarch64__)
    sb_report_info("Non-temporal = stnp, which is only a hint on AArch64.");
#else
    sb_report_info("Non-temporal = movntdq-family streaming stores, drained by mfence.");
#endif
}

/* --- Multithreaded DRAM (whole arena, one slice per thread) --- */

typedef struct {
    u8    *base;
    size_t slice;                 /* bytes per thread, multiple of PAR_BLOCK */
    size_t half;                  /* copy: destination offset */
    size_t off[SB_MAX_CPUS];      /* per-thread position inside its slice */
} par_ctx;

static u64 par_read_work(void *ctx, u32 tid, u64 chunk) {
    par_ctx *c  = ctx;
    size_t   o  = c->off[tid];
    mem_kern_read(c->base + (size_t)tid * c->slice + o, (size_t)chunk, 1);
    o += (size_t)chunk;
    c->off[tid] = o >= c->slice ? 0 : o;
    return chunk;
}

/* Counts read + write bytes: 2 x the bytes copied. */
static u64 par_copy_work(void *ctx, u32 tid, u64 chunk) {
    par_ctx *c   = ctx;
    size_t   o   = c->off[tid];
    u8      *src = c->base + (size_t)tid * c->slice + o;
    memcpy(src + c->half, src, (size_t)chunk);
    __asm__ volatile("" ::: "memory");
    o += (size_t)chunk;
    c->off[tid] = o >= c->slice ? 0 : o;
    return 2 * chunk;
}

static void par_measure(const mem_arena *a, const char *name, u32 nthreads, sb_core_e place, bool copy,
                        sb_kind_e kind) {
    par_ctx *c = SB_MALLOC(sizeof(*c));
    if (c == NULL) {
        sb_report_error(name, SB_ERR_NOMEM);
        return;
    }
    memset(c, 0, sizeof(*c));
    size_t span = copy ? a->bytes / 2 : a->bytes;
    c->base  = a->base;
    c->half  = a->bytes / 2;
    c->slice = (span / nthreads) / PAR_BLOCK * PAR_BLOCK;
    if (c->slice == 0) {
        SB_FREE(c);
        sb_report_skip(name, "buffer too small for thread count");
        return;
    }
    sb_par_cfg cfg = {
        .nthreads  = nthreads,
        .place     = place,
        .window_ns = PAR_WINDOW_NS,
        .chunk     = PAR_BLOCK,
        .fn        = copy ? par_copy_work : par_read_work,
        .ctx       = c,
    };
    sb_par_result r;
    sb_status_e   s = sb_par_run(&cfg, &r);
    SB_FREE(c);
    if (s != SB_OK) {
        sb_report_error(name, s);
        return;
    }
    sb_report_value(name, r.units_per_sec / 1e9, "GB/s", kind);
    if (r.strayed > SB_MAX_STRAYED) {
        sb_report_note("reads low: %.0f%% of thread time on E-cores", 100 * r.strayed);
    }
}

static void par_sweep(const mem_arena *a) {
    const sb_platform *p = sb_platform_get();
    char title[96], name[64], sz[24];
    snprintf(title, sizeof(title), "DRAM bandwidth: %s buffer, one slice per thread, time-based",
             sb_fmt_size(a->bytes, sz, sizeof(sz)));
    sb_report_group(title);

    u32 counts[4];
    u32 ncounts = 0;
    u32 cand[4] = { 2, 4, p->nperf, p->ncpu };
    for (u32 i = 0; i < 4; i++) {
        u32 n = cand[i];
        if (n < 2 || n > p->ncpu) { continue; }
        bool dup = false;
        for (u32 k = 0; k < ncounts; k++) { dup = dup || counts[k] == n; }
        if (!dup) { counts[ncounts++] = n; }
    }

    for (u32 i = 0; i < ncounts; i++) {
        u32 n = counts[i];
        bool all_p = p->nperf > 0 && n == p->nperf;
        snprintf(name, sizeof(name), "Read DRAM, %u threads%s", n,
                 n == p->ncpu ? " (all)" : all_p ? " (P-cores)" : "");
        par_measure(a, name, n, all_p ? SB_CORE_PERF : SB_CORE_ANY, false, SB_KIND_PEAK);
    }
    if (p->neff > 0) {
#if defined(__APPLE__)
        /* Background QoS runs the E-cores at a reduced clock: not their peak. */
        snprintf(name, sizeof(name), "Read DRAM, %u E-cores, bg QoS", p->neff);
        par_measure(a, name, p->neff, SB_CORE_EFF, false, SB_KIND_MEASURED);
#else
        snprintf(name, sizeof(name), "Read DRAM, %u E-core threads", p->neff);
        par_measure(a, name, p->neff, SB_CORE_EFF, false, SB_KIND_PEAK);
#endif
    }
    if (p->nlpe > 0) {
        snprintf(name, sizeof(name), "Read DRAM, %u LPE-core threads", p->nlpe);
        par_measure(a, name, p->nlpe, SB_CORE_LPE, false, SB_KIND_PEAK);
    }

    sb_report_info("memcpy rows count bytes read + bytes written (2 x bytes copied).");
    par_measure(a, "Copy DRAM (memcpy), 1 thread", 1, SB_CORE_ANY, true, SB_KIND_MEASURED);
    if (p->ncpu > 1) {
        snprintf(name, sizeof(name), "Copy DRAM (memcpy), %u threads", p->ncpu);
        par_measure(a, name, p->ncpu, SB_CORE_ANY, true, SB_KIND_MEASURED);
    }
}

sb_status_e mem_run_bandwidth(const mem_arena *a) {
    read_sweep(a);
    store_sweep(a);
    par_sweep(a);
    return SB_OK;
}
