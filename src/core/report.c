#include "core/report.h"
#include "core/stats.h"

#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#define ROW_FMT  "  %-34s %12.2f %-10s %s\n"
#define ROW_SFMT "  %-34s %12s %s\n"

typedef enum { ENTRY_ROW, ENTRY_GROUP } entry_e;

/* A row holds the outcome of every pass: values, failures, or a skip. */
typedef struct {
    entry_e     type;
    char        test[96];   /* row name or group title; matched across passes, so never truncate */
    char        unit[16];
    char        fail[64];   /* first failure */
    char        skip[64];
    char        note[64];   /* latest sb_report_note */
    sb_kind_e   kind;
    f64        *vals;
    u32         nvals;
    u32         nfail;
    u32         seen;       /* passes that have reported it: pass + 1 */
} entry;

static struct {
    u32    passes;
    u32    pass;
    entry *e;
    u32    len;
    u32    cap;
    u32    group;           /* first row of the current group */
    u32    cursor;          /* entry after the last one reported in this pass */
} g;

static u32 failures;        /* whole run, not reset per section */

static const char *kind_tag(sb_kind_e k);

/* Unit column is padded only when a kind tag follows, so rows carry no trailing spaces. */
static void print_row(const char *test, f64 value, const char *unit, const char *tag) {
    if (tag[0] != '\0') { printf(ROW_FMT, test, value, unit, tag); }
    else                 { printf("  %-34s %12.2f %s\n", test, value, unit); }
}

static const char *kind_tag(sb_kind_e k) {
    switch (k) {
    case SB_KIND_MEASURED:  return "";
    case SB_KIND_PEAK:      return "[peak]";
    case SB_KIND_EFFECTIVE: return "[effective]";
    case SB_KIND_ESTIMATE:  return "[estimate]";
    }
    return "";
}

const char *sb_fmt_size(u64 bytes, char *buf, size_t cap) {
    if (bytes >= (1ULL << 30) && bytes % (1ULL << 30) == 0) {
        snprintf(buf, cap, "%llu GiB", (unsigned long long)(bytes >> 30));
    } else if (bytes >= (1ULL << 20) && bytes % (1ULL << 20) == 0) {
        snprintf(buf, cap, "%llu MiB", (unsigned long long)(bytes >> 20));
    } else if (bytes >= 1024 && bytes % 1024 == 0) {
        snprintf(buf, cap, "%llu KiB", (unsigned long long)(bytes >> 10));
    } else {
        snprintf(buf, cap, "%llu B", (unsigned long long)bytes);
    }
    return buf;
}

static void free_entries(void) {
    for (u32 i = 0; i < g.len; i++) { SB_FREE(g.e[i].vals); }
    SB_FREE(g.e);
    g.e   = NULL;
    g.len = 0;
    g.cap = 0;
}

/* Open a zeroed entry at index `at`, so an entry first seen on a later pass
 * still prints in report order. NULL when out of memory. */
static entry *insert(u32 at, entry_e type, const char *test) {
    if (g.len == g.cap) {
        u32 ncap = g.cap ? g.cap * 2 : 32;
        entry *ne = SB_REALLOC(g.e, (size_t)ncap * sizeof(entry));
        if (ne == NULL) { return NULL; }
        g.e   = ne;
        g.cap = ncap;
    }
    entry *e = &g.e[at];
    memmove(e + 1, e, (g.len - at) * sizeof(*e));
    memset(e, 0, sizeof(*e));
    g.len++;
    e->type = type;
    snprintf(e->test, sizeof(e->test), "%s", test);
    return e;
}

static u32 group_end(void) {
    u32 i = g.group;
    while (i < g.len && g.e[i].type != ENTRY_GROUP) { i++; }
    return i;
}

/* This pass's entry for row `test`: the first one in the current group not yet
 * reported in this pass, since a group may repeat a name (the branch penalties
 * report ns and cycles under one name). Added after the previous row if new. */
static entry *row(const char *test) {
    u32 end = group_end();
    u32 i   = g.group;
    while (i < end && (g.e[i].seen > g.pass || strcmp(g.e[i].test, test) != 0)) { i++; }
    if (i == end) {
        i = g.cursor;
        if (insert(i, ENTRY_ROW, test) == NULL) { return NULL; }
    }
    g.e[i].seen = g.pass + 1;
    g.cursor    = i + 1;
    return &g.e[i];
}

void sb_report_section_begin(const char *title, u32 passes) {
    free_entries();
    g.passes = passes ? passes : 1;
    g.pass   = 0;
    g.group  = 0;
    g.cursor = 0;
    printf("=== %s ===\n", title);
    fflush(stdout);
}

void sb_report_pass_begin(u32 pass) {
    g.pass   = pass;
    g.group  = 0;
    g.cursor = 0;
    if (g.passes > 1) {
        fprintf(stderr, "  [pass %u/%u]\n", pass + 1, g.passes);
    }
}

void sb_report_info(const char *fmt, ...) {
    if (g.pass > 0) { return; }
    va_list ap;
    va_start(ap, fmt);
    fputs("  ", stdout);
    vprintf(fmt, ap);
    fputc('\n', stdout);
    va_end(ap);
    fflush(stdout);
}

void sb_report_group(const char *title) {
    if (g.passes > 1) {
        u32 at = g.group;
        while (at < g.len && !(g.e[at].type == ENTRY_GROUP && strcmp(g.e[at].test, title) == 0)) { at++; }
        if (at == g.len) {
            at = group_end();
            if (insert(at, ENTRY_GROUP, title) == NULL) { return; }
        }
        g.group  = at + 1;
        g.cursor = at + 1;
        return;
    }
    printf("\n  --- %s ---\n", title);
    fflush(stdout);
}

void sb_report_value(const char *test, f64 value, const char *unit, sb_kind_e kind) {
    if (g.passes == 1) {
        print_row(test, value, unit, kind_tag(kind));
        fflush(stdout);
        return;
    }
    entry *e = row(test);
    if (e != NULL && e->vals == NULL) { e->vals = SB_MALLOC((size_t)g.passes * sizeof(f64)); }
    if (e == NULL || e->vals == NULL) {
        failures++;   /* the value is lost */
        return;
    }
    if (e->nvals == 0) {
        snprintf(e->unit, sizeof(e->unit), "%s", unit);
        e->kind = kind;
    }
    if (kind == SB_KIND_ESTIMATE) { e->kind = kind; }  /* one estimated pass makes the median an estimate */
    if (e->nvals < g.passes) { e->vals[e->nvals++] = value; }
}

void sb_report_note(const char *fmt, ...) {
    char    text[64];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(text, sizeof(text), fmt, ap);
    va_end(ap);
    if (g.passes == 1) {
        printf("    ^ %s\n", text);
        fflush(stdout);
        return;
    }
    if (g.cursor > g.group) { memcpy(g.e[g.cursor - 1].note, text, sizeof(text)); }
}

void sb_report_fail(const char *test, const char *why) {
    failures++;
    if (g.passes == 1) {
        printf(ROW_SFMT, test, "error", why);
        fflush(stdout);
        return;
    }
    entry *e = row(test);
    if (e == NULL) { return; }
    if (e->nfail == 0) { snprintf(e->fail, sizeof(e->fail), "%s", why); }
    e->nfail++;
}

void sb_report_error(const char *test, sb_status_e s) { sb_report_fail(test, sb_status_str(s)); }

void sb_report_skip(const char *test, const char *reason) {
    if (g.passes == 1) {
        printf(ROW_SFMT, test, "n/a", reason);
        fflush(stdout);
        return;
    }
    entry *e = row(test);
    if (e != NULL) { snprintf(e->skip, sizeof(e->skip), "%s", reason); }
}

u32 sb_report_failures(void) { return failures; }

static void print_summary(const entry *e) {
    if (e->nvals == 0) {
        if (e->nfail > 0) { printf(ROW_SFMT, e->test, "error", e->fail); }
        else              { printf(ROW_SFMT, e->test, "n/a", e->skip); }
        return;
    }
    sb_stats s;
    if (sb_stats_compute(e->vals, e->nvals, &s) != SB_OK) {
        failures++;
        printf(ROW_SFMT, e->test, "error", "out of memory");
        return;
    }
    const char *tag = kind_tag(e->kind);
    printf("  %-34s %12.2f %12.2f %12.2f %-10s %s%s(n=%u", e->test, s.median, s.min, s.max, e->unit, tag,
           tag[0] ? " " : "", s.n);
    if (e->nfail > 0) { printf(", %u FAILED: %s", e->nfail, e->fail); }
    if (e->note[0] != '\0') { printf(", %s", e->note); }
    printf(")\n");
}

void sb_report_section_end(void) {
    if (g.passes > 1) {
        printf("  %-34s %12s %12s %12s %s\n", "Test", "Median", "Min", "Max", "Unit");
        for (u32 i = 0; i < g.len; i++) {
            const entry *e = &g.e[i];
            if (e->type == ENTRY_GROUP) { printf("\n  --- %s ---\n", e->test); }
            else                        { print_summary(e); }
        }
    }
    free_entries();
    fflush(stdout);
}
