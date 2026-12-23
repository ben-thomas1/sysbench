#include "core/platform.h"

#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

void sb_platform_query_os(sb_platform *out);

/* Read the first line of a sysfs/procfs file into buf; returns false if missing. */
static bool read_line(const char *path, char *buf, size_t cap) {
    FILE *f = fopen(path, "r");
    if (f == NULL) { return false; }
    bool ok = fgets(buf, (int)cap, f) != NULL;
    fclose(f);
    if (ok) { buf[strcspn(buf, "\n")] = '\0'; }
    return ok;
}

static u64 read_u64(const char *path) {
    char buf[64];
    if (!read_line(path, buf, sizeof(buf))) { return 0; }
    return strtoull(buf, NULL, 10);
}

/* "512K" / "32M" style sysfs cache sizes. */
static u64 read_size(const char *path) {
    char buf[64];
    if (!read_line(path, buf, sizeof(buf))) { return 0; }
    char *end = NULL;
    u64 v = strtoull(buf, &end, 10);
    if (end != NULL && (*end == 'K' || *end == 'k')) { v *= 1024; }
    if (end != NULL && (*end == 'M' || *end == 'm')) { v *= 1024 * 1024; }
    return v;
}

/* Parse a CPU list like "0-7,16-23" into ids; returns count. */
static u32 parse_cpu_list(const char *s, u16 *ids, u32 cap) {
    u32 n = 0;
    while (*s != '\0' && n < cap) {
        char *end = NULL;
        unsigned long lo = strtoul(s, &end, 10);
        if (end == s) { break; }
        unsigned long hi = lo;
        s = end;
        if (*s == '-') {
            hi = strtoul(s + 1, &end, 10);
            s  = end;
        }
        for (unsigned long c = lo; c <= hi && n < cap; c++) { ids[n++] = (u16)c; }
        if (*s == ',') { s++; }
    }
    return n;
}

static bool cpu_allowed(const sb_platform *p, u16 id) {
    for (u32 i = 0; i < p->ncpu; i++) {
        if (p->cpu_ids[i] == id) { return true; }
    }
    return false;
}

/* Keep only ids that are in the process affinity mask. */
static u32 filter_allowed(const sb_platform *p, u16 *ids, u32 n) {
    u32 k = 0;
    for (u32 i = 0; i < n; i++) {
        if (cpu_allowed(p, ids[i])) { ids[k++] = ids[i]; }
    }
    return k;
}

typedef struct {
    u64 l1d;
    u64 l2;
    u64 l3;
} caches;

static caches read_caches(u16 cpu) {
    caches c = {0};
    for (u32 idx = 0; idx < 8; idx++) {
        char path[160], type[32];
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%u/cache/index%u/type", cpu, idx);
        if (!read_line(path, type, sizeof(type))) { continue; }
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%u/cache/index%u/level", cpu, idx);
        u64 level = read_u64(path);
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%u/cache/index%u/size", cpu, idx);
        u64 size = read_size(path);
        if (level == 1 && strcmp(type, "Data") == 0) { c.l1d = size; }
        if (level == 2) { c.l2 = size; }
        if (level == 3) { c.l3 = size; }
    }
    return c;
}

/* Intel hybrid: the kernel registers one PMU per core type and "cpu_core"
 * lists the P-cores. Every other CPU is an efficiency core, whatever its PMU is
 * called (Arrow Lake-H has a third one). Low-power E-cores sit outside the L3
 * that the P-cores use. Leaves all counts at zero on non-hybrid CPUs. */
static void read_core_types(sb_platform *out) {
    char list[1024];
    if (!read_line("/sys/devices/cpu_core/cpus", list, sizeof(list))) { return; }
    u32 nperf = filter_allowed(out, out->perf_ids, parse_cpu_list(list, out->perf_ids, SB_MAX_CPUS));
    if (nperf == 0 || nperf == out->ncpu) { return; }
    out->nperf = nperf;
    for (u32 i = 0; i < nperf; i++) {
        if (out->perf_ids[i] < SB_MAX_CPUS) { out->cpu_type[out->perf_ids[i]] = SB_CORE_PERF; }
    }

    bool perf_l3 = read_caches(out->perf_ids[0]).l3 > 0;
    for (u32 i = 0; i < out->ncpu; i++) {
        u16 id = out->cpu_ids[i];
        if (id >= SB_MAX_CPUS || out->cpu_type[id] == SB_CORE_PERF) { continue; }
        caches c = read_caches(id);
        if (perf_l3 && c.l3 == 0) {
            out->cpu_type[id]          = SB_CORE_LPE;
            out->lpe_ids[out->nlpe++] = id;
            out->lpe_l1d_bytes        = c.l1d;
            out->lpe_l2_bytes         = c.l2;
        } else {
            out->cpu_type[id]          = SB_CORE_EFF;
            out->eff_ids[out->neff++] = id;
            out->eff_l1d_bytes        = c.l1d;
            out->eff_l2_bytes         = c.l2;
        }
    }
}

void sb_platform_query_os(sb_platform *out) {
    FILE *f = fopen("/proc/cpuinfo", "r");
    if (f != NULL) {
        char line[512];
        while (fgets(line, sizeof(line), f) != NULL) {
            if (strncmp(line, "model name", 10) == 0) {
                char *p = strchr(line, ':');
                if (p != NULL) {
                    p++;
                    while (*p == ' ') { p++; }
                    p[strcspn(p, "\n")] = '\0';
                    snprintf(out->cpu, sizeof(out->cpu), "%s", p);
                }
                break;
            }
        }
        fclose(f);
    }

    char pretty[128];
    f = fopen("/etc/os-release", "r");
    if (f != NULL) {
        char line[256];
        while (fgets(line, sizeof(line), f) != NULL) {
            if (strncmp(line, "PRETTY_NAME=", 12) == 0) {
                char *v = line + 12;
                v[strcspn(v, "\n")] = '\0';
                if (*v == '"') { v++; v[strcspn(v, "\"")] = '\0'; }
                snprintf(pretty, sizeof(pretty), "%s", v);
                snprintf(out->os, sizeof(out->os), "%s", pretty);
                break;
            }
        }
        fclose(f);
    }

    cpu_set_t set;
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        for (u32 c = 0; c < CPU_SETSIZE && out->ncpu < SB_MAX_CPUS; c++) {
            if (CPU_ISSET(c, &set)) { out->cpu_ids[out->ncpu++] = (u16)c; }
        }
    }

    read_core_types(out);

    out->cache_line = (u32)read_u64("/sys/devices/system/cpu/cpu0/cache/index0/coherency_line_size");

    /* Describe the first allowed (performance, if hybrid) CPU. */
    u16 ref = out->nperf > 0 ? out->perf_ids[0] : (out->ncpu > 0 ? out->cpu_ids[0] : 0);
    caches c       = read_caches(ref);
    out->l1d_bytes = c.l1d;
    out->l2_bytes  = c.l2;
    out->l3_bytes  = c.l3;

    char path[128];
    snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%u/cpufreq/cpuinfo_max_freq", ref);
    out->freq_max_hz = read_u64(path) * 1000;

    long pages = sysconf(_SC_PHYS_PAGES);
    if (pages > 0) { out->mem_bytes = (u64)pages * out->page_size; }
}

f64 sb_platform_busy_s(void) {
    char line[256];
    if (!read_line("/proc/stat", line, sizeof(line))) { return 0; }
    /* cpu user nice system idle iowait irq softirq steal */
    unsigned long long user = 0, nice = 0, sys = 0, idle = 0, iowait = 0, irq = 0, soft = 0, steal = 0;
    if (sscanf(line, "cpu %llu %llu %llu %llu %llu %llu %llu %llu", &user, &nice, &sys, &idle, &iowait, &irq, &soft,
               &steal) < 4) { return 0; }
    return (f64)(user + nice + sys + irq + soft + steal) / (f64)sysconf(_SC_CLK_TCK);
}
