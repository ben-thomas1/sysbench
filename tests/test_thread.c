/* Core placement: a run on the wrong core type must not produce a number. */
#include "check.h"
#include "core/thread.h"

#if defined(__APPLE__)
#include <pthread/qos.h>
#endif

static u64 spin(void *ctx, u32 tid, u64 chunk) {
    (void)ctx;
    (void)tid;
    for (u64 i = 0; i < chunk; i++) { __asm__ volatile("" : : : "memory"); }
    return chunk;
}

/* Leaves the requested core type once the runner has placed the thread. */
static u64 escape(void *ctx, u32 tid, u64 chunk) {
#if defined(__APPLE__)
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#else
    (void)sb_thread_place_self(SB_CORE_PERF, 0);
#endif
    return spin(ctx, tid, chunk);
}

static sb_status_e run(sb_core_e place, sb_work_fn fn, sb_par_result *r) {
    sb_par_cfg cfg = { .nthreads = 1, .place = place, .warmup_ns = 50'000'000ULL, .window_ns = 50'000'000ULL,
                       .chunk = 100'000, .fn = fn };
    return sb_par_run(&cfg, r);
}

int main(void) {
    const sb_platform *p = sb_platform_get();
    sb_par_result      r;
    CHECK(run(SB_CORE_ANY, spin, &r) == SB_OK && r.units_per_sec > 0 && r.strayed == 0);
    CHECK(p->nperf + p->neff + p->nlpe == 0 || p->nperf + p->neff + p->nlpe == p->ncpu);

    if (p->neff == 0 || p->cpu_type[p->cpu_ids[0]] == SB_CORE_ANY) {
        fprintf(stderr, "not a hybrid CPU: placement checks skipped\n");
        return 77;   /* Meson: skipped */
    }
    u32 count[4] = {0};
    for (u32 i = 0; i < p->ncpu; i++) { count[p->cpu_type[p->cpu_ids[i]]]++; }
    CHECK(count[SB_CORE_PERF] == p->nperf && count[SB_CORE_EFF] == p->neff && count[SB_CORE_LPE] == p->nlpe);
    CHECK(run(SB_CORE_EFF, spin, &r) == SB_OK && r.strayed <= SB_MAX_STRAYED);
    CHECK(run(SB_CORE_EFF, escape, &r) == SB_ERR_PLACEMENT);
    return 0;
}
