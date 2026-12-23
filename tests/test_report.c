/* --repeat aggregation: no outcome of any pass may disappear from the table. */
#include "check.h"
#include "core/report.h"

#include <string.h>
#include <unistd.h>

static char out[8192];

/* The line of `out` that starts with "  <name>" for the n-th time (0-based). */
static const char *line(const char *name, u32 n) {
    static char buf[256];
    size_t len = strlen(name);
    for (const char *p = out; p != NULL && *p != '\0'; p = strchr(p, '\n'), p = p ? p + 1 : NULL) {
        if (strncmp(p, "  ", 2) != 0 || strncmp(p + 2, name, len) != 0 || p[2 + len] != ' ') { continue; }
        if (n-- > 0) { continue; }
        size_t w = strcspn(p, "\n");
        CHECK(w < sizeof(buf));
        memcpy(buf, p, w);
        buf[w] = '\0';
        return buf;
    }
    return "";
}

static bool has(const char *s, const char *want) { return strstr(s, want) != NULL; }

static void pass(u32 p) {
    sb_report_pass_begin(p);
    sb_report_group("A");
    if (p == 0) { sb_report_value("breaks later", 1500, "GB/s", SB_KIND_PEAK); }
    if (p == 1) { sb_report_fail("breaks later", "WRONG RESULT"); }
    if (p == 2) { sb_report_error("breaks later", SB_ERR_IO); }

    if (p == 0) {
        sb_report_error("recovers", SB_ERR_IO);
    } else {
        sb_report_value("recovers", 42, "us", SB_KIND_MEASURED);
        sb_report_value("only later", 7, "us", SB_KIND_MEASURED);
    }
    /* one name, two units, as in the branch penalties */
    sb_report_value("same", 1 + p, "ns", p == 1 ? SB_KIND_ESTIMATE : SB_KIND_MEASURED);
    sb_report_value("same", 100 + p, "cycles", SB_KIND_MEASURED);
    if (p == 1) { sb_report_note("reads low"); }

    sb_report_group("B");
    sb_report_value("same", 1000 + p, "/1k", SB_KIND_MEASURED);
    sb_report_skip("skipped", "no device");
    sb_report_error("always fails", SB_ERR_TIMEOUT);
}

int main(void) {
    char path[] = "/tmp/sb-test-report-XXXXXX";
    int  fd     = mkstemp(path);
    CHECK(fd >= 0);
    CHECK(unlink(path) == 0);
    fflush(stdout);
    CHECK(dup2(fd, STDOUT_FILENO) >= 0);

    sb_report_section_begin("test", 3);
    for (u32 p = 0; p < 3; p++) { pass(p); }
    sb_report_section_end();
    ssize_t n = pread(fd, out, sizeof(out) - 1, 0);
    CHECK(n > 0);

    CHECK(has(line("breaks later", 0), "n=1, 2 FAILED: WRONG RESULT"));
    CHECK(has(line("recovers", 0), "n=2, 1 FAILED: I/O error"));
    CHECK(has(line("only later", 0), "n=2"));
    CHECK(has(line("same", 0), "2.00") && has(line("same", 0), "ns") && has(line("same", 0), "[estimate]"));
    CHECK(has(line("same", 1), "101.00") && has(line("same", 1), "cycles") && has(line("same", 1), "reads low"));
    CHECK(has(line("same", 2), "1001.00"));
    CHECK(has(line("skipped", 0), "no device"));
    CHECK(has(line("always fails", 0), "error timed out"));
    CHECK(strstr(out, "only later") > strstr(out, "recovers"));   /* report order kept */
    CHECK(strstr(out, "only later") < strstr(out, "--- B ---"));
    CHECK(sb_report_failures() == 6);
    return 0;
}
