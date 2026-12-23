#include "core/platform.h"

#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
#include <mach/mach.h>
#include <stdio.h>
#include <string.h>
#include <sys/sysctl.h>
#include <unistd.h>

void sb_platform_query_os(sb_platform *out);

static u64 sysctl_u64(const char *name) {
    u64    v  = 0;
    size_t sz = sizeof(v);
    if (sysctlbyname(name, &v, &sz, NULL, 0) != 0) { return 0; }
    /* some keys are 32-bit */
    if (sz == sizeof(u32)) { return (u64)(u32)v; }
    return v;
}

/* Core type of one device-tree CPU node, stored at its logical id: the number
 * pthread_cpu_number_np() returns (the node names skip ids). */
static void read_cpu_node(io_registry_entry_t e, u8 type[SB_MAX_CPUS]) {
    CFTypeRef id      = IORegistryEntryCreateCFProperty(e, CFSTR("logical-cpu-id"), kCFAllocatorDefault, 0);
    CFTypeRef cluster = IORegistryEntryCreateCFProperty(e, CFSTR("cluster-type"), kCFAllocatorDefault, 0);
    i32       cpu     = -1;
    if (id != NULL && CFGetTypeID(id) == CFNumberGetTypeID()) { CFNumberGetValue(id, kCFNumberSInt32Type, &cpu); }
    if (cpu >= 0 && cpu < SB_MAX_CPUS && cluster != NULL && CFGetTypeID(cluster) == CFDataGetTypeID() &&
        CFDataGetLength(cluster) > 0) {
        u8 c      = CFDataGetBytePtr(cluster)[0];
        type[cpu] = c == 'P' ? SB_CORE_PERF : c == 'E' ? SB_CORE_EFF : SB_CORE_ANY;
    }
    if (id != NULL)      { CFRelease(id); }
    if (cluster != NULL) { CFRelease(cluster); }
}

/* Only the device tree says which type each CPU is; sysctl has counts alone. */
static void read_cpu_types(u8 type[SB_MAX_CPUS]) {
    io_registry_entry_t cpus = IORegistryEntryFromPath(kIOMainPortDefault, "IODeviceTree:/cpus");
    io_iterator_t       it   = 0;
    if (cpus == 0) { return; }
    if (IORegistryEntryGetChildIterator(cpus, kIODeviceTreePlane, &it) == KERN_SUCCESS) {
        for (io_registry_entry_t e = IOIteratorNext(it); e != 0; e = IOIteratorNext(it)) {
            read_cpu_node(e, type);
            IOObjectRelease(e);
        }
        IOObjectRelease(it);
    }
    IOObjectRelease(cpus);
}

void sb_platform_query_os(sb_platform *out) {
    size_t sz = sizeof(out->cpu);
    if (sysctlbyname("machdep.cpu.brand_string", out->cpu, &sz, NULL, 0) != 0) { out->cpu[0] = '\0'; }
    out->cpu[sizeof(out->cpu) - 1] = '\0';

    char prod[32] = "";
    size_t psz = sizeof(prod);
    if (sysctlbyname("kern.osproductversion", prod, &psz, NULL, 0) == 0) {
        snprintf(out->os, sizeof(out->os), "macOS %s", prod);
    }

    u64 n = sysctl_u64("hw.logicalcpu");
    out->ncpu = n > SB_MAX_CPUS ? SB_MAX_CPUS : (u32)n;
    for (u32 i = 0; i < out->ncpu; i++) { out->cpu_ids[i] = (u16)i; }

    /* Apple Silicon: perflevel0 = performance, perflevel1 = efficiency. */
    if (sysctl_u64("hw.nperflevels") >= 2) {
        out->nperf = (u32)sysctl_u64("hw.perflevel0.logicalcpu");
        out->neff  = (u32)sysctl_u64("hw.perflevel1.logicalcpu");
        read_cpu_types(out->cpu_type);
    }

    out->cache_line = (u32)sysctl_u64("hw.cachelinesize");
    out->l1d_bytes  = sysctl_u64("hw.perflevel0.l1dcachesize");
    out->l2_bytes   = sysctl_u64("hw.perflevel0.l2cachesize");
    if (out->l1d_bytes == 0) { out->l1d_bytes = sysctl_u64("hw.l1dcachesize"); }
    if (out->l2_bytes == 0) { out->l2_bytes = sysctl_u64("hw.l2cachesize"); }
    out->l3_bytes    = sysctl_u64("hw.l3cachesize");
    out->mem_bytes   = sysctl_u64("hw.memsize");
    /* Not exposed on Apple Silicon; present on Intel Macs. */
    out->freq_max_hz = sysctl_u64("hw.cpufrequency_max");
}

f64 sb_platform_busy_s(void) {
    host_cpu_load_info_data_t c;
    mach_msg_type_number_t    n    = HOST_CPU_LOAD_INFO_COUNT;
    mach_port_t               host = mach_host_self();
    kern_return_t             r    = host_statistics(host, HOST_CPU_LOAD_INFO, (host_info_t)&c, &n);
    mach_port_deallocate(mach_task_self(), host);
    if (r != KERN_SUCCESS) { return 0; }
    u64 ticks = (u64)c.cpu_ticks[CPU_STATE_USER] + c.cpu_ticks[CPU_STATE_SYSTEM] + c.cpu_ticks[CPU_STATE_NICE];
    return (f64)ticks / (f64)sysconf(_SC_CLK_TCK);
}
