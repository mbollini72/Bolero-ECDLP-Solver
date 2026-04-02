/* ============================================================
 * test_dp_buffer.c — Unit tests for DP buffer decoupling (v2.3.2)
 *
 * Tests the accumulation buffer, non-blocking flush, shutdown
 * flush, memory ownership, and JSON serialization — ALL offline,
 * no GPU, no server needed.
 *
 * Build (MSVC):
 *   cl /nologo /O2 /W3 test_dp_buffer.c /Fe:test_dp_buffer.exe
 *
 * Run:
 *   test_dp_buffer.exe
 * ============================================================ */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#ifdef _WIN32
#include <windows.h>
#include <process.h>
#else
/* POSIX stubs for portability (not needed for production) */
#error "These tests require Windows (same as solver_fast.cu)"
#endif

/* ═══════════════════════════════════════════════
 * Replicate the exact types from solver_fast.cu
 * ═══════════════════════════════════════════════ */
typedef struct { uint64_t hi, lo; } fe_t;
typedef struct { uint64_t hi, lo; } sc_t;

typedef struct {
    fe_t  canon_x;
    sc_t  a, b;
    int   frob_idx;
} dp_t;

/* ═══════════════════════════════════════════════
 * Mock HTTP layer — records calls instead of sending
 * ═══════════════════════════════════════════════ */
typedef struct {
    int    status_code;
    char  *body;
} http_response_t;

typedef struct {
    int initialized;
    int open_count;
    int close_count;
} http_persistent_t;

/* Mock state */
static int g_mock_post_count = 0;
static int g_mock_post_fail_next = 0;   /* if >0, next N posts fail */
static char *g_mock_last_json = NULL;
static uint32_t g_mock_last_dp_count = 0;
static int g_mock_respond_solved = 0;
static int g_mock_respond_project_changed = 0;

static void mock_reset(void) {
    g_mock_post_count = 0;
    g_mock_post_fail_next = 0;
    if (g_mock_last_json) { free(g_mock_last_json); g_mock_last_json = NULL; }
    g_mock_last_dp_count = 0;
    g_mock_respond_solved = 0;
    g_mock_respond_project_changed = 0;
}

static int http_persistent_open_inst(http_persistent_t *inst, const char *url) {
    inst->initialized = 1;
    inst->open_count++;
    return 0;
}

static void http_persistent_close_inst(http_persistent_t *inst) {
    inst->close_count++;
    inst->initialized = 0;
}

static int http_persistent_post_json_inst(http_persistent_t *inst, const char *path,
                                           const char *json, http_response_t *resp) {
    (void)inst; (void)path;

    if (g_mock_post_fail_next > 0) {
        g_mock_post_fail_next--;
        resp->status_code = 500;
        resp->body = _strdup("{\"error\":\"mock failure\"}");
        return -1;
    }

    g_mock_post_count++;
    if (g_mock_last_json) free(g_mock_last_json);
    g_mock_last_json = _strdup(json);

    /* Count DPs in JSON by counting "cx_hi" occurrences */
    g_mock_last_dp_count = 0;
    const char *p = json;
    while ((p = strstr(p, "\"cx_hi\"")) != NULL) {
        g_mock_last_dp_count++;
        p += 7;
    }

    resp->status_code = 200;

    if (g_mock_respond_solved) {
        resp->body = _strdup("{\"status\":\"ok\",\"solved\":true,\"solution\":\"MOCK_SOLUTION\"}");
    } else if (g_mock_respond_project_changed) {
        resp->body = _strdup("{\"status\":\"ok\",\"project_id\":\"DIFFERENT_PROJECT\"}");
    } else {
        resp->body = _strdup("{\"status\":\"ok\"}");
    }
    return 0;
}

static void http_free(http_response_t *resp) {
    if (resp->body) { free(resp->body); resp->body = NULL; }
}

/* Minimal json helpers (replicated from solver) */
static int json_get_bool(const char *json, const char *key) {
    char pattern[128];
    snprintf(pattern, sizeof(pattern), "\"%s\":true", key);
    return strstr(json, pattern) != NULL;
}

static char *json_get_string(const char *json, const char *key) {
    char pattern[128];
    snprintf(pattern, sizeof(pattern), "\"%s\":\"", key);
    const char *p = strstr(json, pattern);
    if (!p) return NULL;
    p += strlen(pattern);
    const char *end = strchr(p, '"');
    if (!end) return NULL;
    size_t len = end - p;
    char *out = (char *)malloc(len + 1);
    memcpy(out, p, len);
    out[len] = 0;
    return out;
}

/* ═══════════════════════════════════════════════
 * Replicate the dp_sender from solver_fast.cu
 * (exact copy to test the real logic)
 * ═══════════════════════════════════════════════ */
typedef struct {
    HANDLE          thread;
    HANDLE          wake_event;
    HANDLE          done_event;
    volatile LONG   running;
    volatile LONG   solved;
    volatile LONG   project_changed;
    dp_t           *pending_dps;
    uint32_t        pending_dp_count;
    char            worker_id[128];
    char            project_id[64];
    char            solution[256];
    http_persistent_t http;
    char            server_url[512];
} dp_sender_t;

static dp_sender_t g_dp_sender;

static unsigned __stdcall dp_sender_func(void *arg) {
    (void)arg;
    while (InterlockedCompareExchange(&g_dp_sender.running, 1, 1)) {
        WaitForSingleObject(g_dp_sender.wake_event, 1000);

        dp_t    *dps   = g_dp_sender.pending_dps;
        uint32_t count = g_dp_sender.pending_dp_count;
        if (!dps || count == 0) {
            if (dps) { free(dps); g_dp_sender.pending_dps = NULL; }
            g_dp_sender.pending_dp_count = 0;
            SetEvent(g_dp_sender.done_event);
            continue;
        }

        /* Build JSON from dp_t array */
        size_t json_cap = 256 + (size_t)count * 256;
        char *json = (char *)malloc(json_cap);
        int pos = snprintf(json, json_cap,
            "{\"worker_id\":\"%s\",\"project_id\":\"%s\",\"dps\":[",
            g_dp_sender.worker_id, g_dp_sender.project_id);
        for (uint32_t i = 0; i < count && pos < (int)json_cap - 256; i++) {
            if (i > 0) json[pos++] = ',';
            pos += snprintf(json + pos, json_cap - pos,
                "{\"cx_hi\":\"%016llX\",\"cx_lo\":\"%016llX\","
                "\"a_hi\":\"%016llX\",\"a_lo\":\"%016llX\","
                "\"b_hi\":\"%016llX\",\"b_lo\":\"%016llX\","
                "\"frob\":%d}",
                (unsigned long long)dps[i].canon_x.hi,
                (unsigned long long)dps[i].canon_x.lo,
                (unsigned long long)dps[i].a.hi,
                (unsigned long long)dps[i].a.lo,
                (unsigned long long)dps[i].b.hi,
                (unsigned long long)dps[i].b.lo,
                dps[i].frob_idx);
        }
        pos += snprintf(json + pos, json_cap - pos, "]}");

        http_response_t resp;
        int rc = http_persistent_post_json_inst(&g_dp_sender.http, "/api/dp", json, &resp);

        if (rc != 0 || resp.status_code != 200) {
            http_free(&resp);
            http_persistent_close_inst(&g_dp_sender.http);
            http_persistent_open_inst(&g_dp_sender.http, g_dp_sender.server_url);
            rc = http_persistent_post_json_inst(&g_dp_sender.http, "/api/dp", json, &resp);
        }

        if (rc == 0 && resp.body) {
            if (json_get_bool(resp.body, "solved")) {
                char *sol = json_get_string(resp.body, "solution");
                if (sol) {
                    strncpy(g_dp_sender.solution, sol, sizeof(g_dp_sender.solution) - 1);
                    g_dp_sender.solution[sizeof(g_dp_sender.solution) - 1] = 0;
                    free(sol);
                }
                InterlockedExchange(&g_dp_sender.solved, 1);
            }
            char *new_pid = json_get_string(resp.body, "project_id");
            if (new_pid) {
                if (g_dp_sender.project_id[0] &&
                    strcmp(new_pid, g_dp_sender.project_id) != 0) {
                    InterlockedExchange(&g_dp_sender.project_changed, 1);
                }
                free(new_pid);
            }
        }

        http_free(&resp);
        free(json);
        free(dps);
        g_dp_sender.pending_dps = NULL;
        g_dp_sender.pending_dp_count = 0;
        SetEvent(g_dp_sender.done_event);
    }
    return 0;
}

static int dp_sender_start(const char *project_id, const char *server_url,
                           const char *worker_id) {
    memset(&g_dp_sender, 0, sizeof(g_dp_sender));
    g_dp_sender.wake_event = CreateEvent(NULL, FALSE, FALSE, NULL);
    g_dp_sender.done_event = CreateEvent(NULL, TRUE, TRUE, NULL);
    if (!g_dp_sender.wake_event || !g_dp_sender.done_event) return -1;

    strncpy(g_dp_sender.project_id, project_id ? project_id : "",
            sizeof(g_dp_sender.project_id) - 1);
    strncpy(g_dp_sender.worker_id, worker_id ? worker_id : "",
            sizeof(g_dp_sender.worker_id) - 1);

    strncpy(g_dp_sender.server_url, server_url ? server_url : "",
            sizeof(g_dp_sender.server_url) - 1);
    if (http_persistent_open_inst(&g_dp_sender.http, g_dp_sender.server_url) != 0)
        return -1;

    InterlockedExchange(&g_dp_sender.running, 1);

    g_dp_sender.thread = (HANDLE)_beginthreadex(NULL, 0, dp_sender_func, NULL, 0, NULL);
    if (!g_dp_sender.thread) {
        InterlockedExchange(&g_dp_sender.running, 0);
        http_persistent_close_inst(&g_dp_sender.http);
        return -1;
    }
    return 0;
}

static void dp_sender_stop(void) {
    if (!g_dp_sender.thread) return;
    InterlockedExchange(&g_dp_sender.running, 0);
    SetEvent(g_dp_sender.wake_event);
    WaitForSingleObject(g_dp_sender.thread, 5000);
    CloseHandle(g_dp_sender.thread);
    g_dp_sender.thread = NULL;

    if (g_dp_sender.pending_dps) {
        free(g_dp_sender.pending_dps);
        g_dp_sender.pending_dps = NULL;
    }
    if (g_dp_sender.wake_event) { CloseHandle(g_dp_sender.wake_event); g_dp_sender.wake_event = NULL; }
    if (g_dp_sender.done_event) { CloseHandle(g_dp_sender.done_event); g_dp_sender.done_event = NULL; }
    http_persistent_close_inst(&g_dp_sender.http);
}

/* ═══════════════════════════════════════════════
 * Test framework
 * ═══════════════════════════════════════════════ */
static int g_tests_run = 0;
static int g_tests_pass = 0;
static int g_tests_fail = 0;

#define TEST_BEGIN(name) do { \
    g_tests_run++; \
    const char *_test_name = (name); \
    int _test_ok = 1; \
    printf("[TEST %02d] %-45s ", g_tests_run, _test_name);

#define ASSERT(cond, msg) do { \
    if (!(cond)) { \
        printf("FAIL\n         -> %s (line %d)\n", msg, __LINE__); \
        _test_ok = 0; \
        g_tests_fail++; \
        break; \
    } \
} while(0)

#define ASSERT_EQ_INT(a, b, msg) ASSERT((a) == (b), msg)
#define ASSERT_EQ_U32(a, b, msg) ASSERT((uint32_t)(a) == (uint32_t)(b), msg)

#define TEST_END() \
    if (_test_ok) { printf("PASS\n"); g_tests_pass++; } \
} while(0)

/* ═══════════════════════════════════════════════
 * Helper: create a test DP with recognizable values
 * ═══════════════════════════════════════════════ */
static dp_t make_test_dp(uint32_t idx) {
    dp_t dp;
    dp.canon_x.hi = 0xAAAA000000000000ULL | idx;
    dp.canon_x.lo = 0xBBBB000000000000ULL | (idx * 17);
    dp.a.hi = 0xCCCC000000000000ULL | (idx * 31);
    dp.a.lo = 0xDDDD000000000000ULL | (idx * 37);
    dp.b.hi = 0xEEEE000000000000ULL | (idx * 41);
    dp.b.lo = 0xFFFF000000000000ULL | (idx * 43);
    dp.frob_idx = (int)(idx % 113);
    return dp;
}

#define DP_ACCUM_CAP 4096

/* ═══════════════════════════════════════════════
 * TEST CASES
 * ═══════════════════════════════════════════════ */

static void test_buffer_init(void) {
    TEST_BEGIN("Buffer allocation and init");
    dp_t *dp_accum = (dp_t *)malloc(DP_ACCUM_CAP * sizeof(dp_t));
    uint32_t dp_accum_count = 0;

    ASSERT(dp_accum != NULL, "malloc should succeed");
    ASSERT_EQ_U32(dp_accum_count, 0, "count should be 0");
    ASSERT(DP_ACCUM_CAP == 4096, "capacity should be 4096");

    /* Verify buffer size: 4096 * sizeof(dp_t) */
    size_t expected_size = 4096 * sizeof(dp_t);
    ASSERT(expected_size < 300000, "buffer should be < 300KB");
    ASSERT(expected_size > 100000, "buffer should be > 100KB");

    free(dp_accum);
    TEST_END();
}

static void test_buffer_accumulate_small(void) {
    TEST_BEGIN("Accumulate 10 DPs into buffer");
    dp_t *dp_accum = (dp_t *)malloc(DP_ACCUM_CAP * sizeof(dp_t));
    uint32_t dp_accum_count = 0;

    /* Simulate kernel producing 10 DPs */
    dp_t kernel_out[10];
    for (int i = 0; i < 10; i++) kernel_out[i] = make_test_dp(i);
    uint32_t dp_found = 10;

    /* Accumulate (same logic as solver main loop) */
    uint32_t space = DP_ACCUM_CAP - dp_accum_count;
    uint32_t to_copy = dp_found < space ? dp_found : space;
    if (to_copy > 0) {
        memcpy(dp_accum + dp_accum_count, kernel_out, to_copy * sizeof(dp_t));
        dp_accum_count += to_copy;
    }

    ASSERT_EQ_U32(dp_accum_count, 10, "count should be 10");
    ASSERT(dp_accum[0].canon_x.hi == make_test_dp(0).canon_x.hi, "DP[0] should match");
    ASSERT(dp_accum[9].canon_x.hi == make_test_dp(9).canon_x.hi, "DP[9] should match");
    ASSERT(dp_accum[5].frob_idx == (int)(5 % 113), "DP[5].frob_idx should match");

    free(dp_accum);
    TEST_END();
}

static void test_buffer_accumulate_multiple_rounds(void) {
    TEST_BEGIN("Accumulate multiple kernel rounds");
    dp_t *dp_accum = (dp_t *)malloc(DP_ACCUM_CAP * sizeof(dp_t));
    uint32_t dp_accum_count = 0;

    /* 3 rounds of 100 DPs */
    for (int round = 0; round < 3; round++) {
        dp_t batch[100];
        for (int i = 0; i < 100; i++) batch[i] = make_test_dp(round * 100 + i);
        uint32_t dp_found = 100;

        uint32_t space = DP_ACCUM_CAP - dp_accum_count;
        uint32_t to_copy = dp_found < space ? dp_found : space;
        if (to_copy > 0) {
            memcpy(dp_accum + dp_accum_count, batch, to_copy * sizeof(dp_t));
            dp_accum_count += to_copy;
        }
    }

    ASSERT_EQ_U32(dp_accum_count, 300, "count should be 300 after 3 rounds");
    ASSERT(dp_accum[0].canon_x.hi == make_test_dp(0).canon_x.hi, "first DP correct");
    ASSERT(dp_accum[299].canon_x.hi == make_test_dp(299).canon_x.hi, "last DP correct");

    free(dp_accum);
    TEST_END();
}

static void test_buffer_exact_full(void) {
    TEST_BEGIN("Buffer fills to exact capacity (4096)");
    dp_t *dp_accum = (dp_t *)malloc(DP_ACCUM_CAP * sizeof(dp_t));
    uint32_t dp_accum_count = 0;

    /* Fill with exactly 4096 DPs in chunks of 512 */
    for (int round = 0; round < 8; round++) {
        dp_t batch[512];
        for (int i = 0; i < 512; i++) batch[i] = make_test_dp(round * 512 + i);
        uint32_t dp_found = 512;

        uint32_t space = DP_ACCUM_CAP - dp_accum_count;
        uint32_t to_copy = dp_found < space ? dp_found : space;
        if (to_copy > 0) {
            memcpy(dp_accum + dp_accum_count, batch, to_copy * sizeof(dp_t));
            dp_accum_count += to_copy;
        }
    }

    ASSERT_EQ_U32(dp_accum_count, 4096, "count should be 4096");
    ASSERT(dp_accum[0].canon_x.hi == make_test_dp(0).canon_x.hi, "first DP");
    ASSERT(dp_accum[4095].canon_x.hi == make_test_dp(4095).canon_x.hi, "last DP");

    free(dp_accum);
    TEST_END();
}

static void test_buffer_overflow_handling(void) {
    TEST_BEGIN("Buffer overflow: safety valve triggers");
    /* Simulate: buffer has 4090 DPs, kernel produces 10 more → 6 fit, 4 overflow */
    dp_t *dp_accum = (dp_t *)malloc(DP_ACCUM_CAP * sizeof(dp_t));
    uint32_t dp_accum_count = 4090;

    /* Fill first 4090 with known values */
    for (uint32_t i = 0; i < 4090; i++) dp_accum[i] = make_test_dp(i);

    dp_t kernel_out[10];
    for (int i = 0; i < 10; i++) kernel_out[i] = make_test_dp(10000 + i);
    uint32_t dp_found = 10;

    uint32_t space = DP_ACCUM_CAP - dp_accum_count;
    uint32_t to_copy = dp_found < space ? dp_found : space;

    ASSERT_EQ_U32(space, 6, "space should be 6");
    ASSERT_EQ_U32(to_copy, 6, "to_copy should be 6");

    if (to_copy > 0) {
        memcpy(dp_accum + dp_accum_count, kernel_out, to_copy * sizeof(dp_t));
        dp_accum_count += to_copy;
    }

    ASSERT_EQ_U32(dp_accum_count, 4096, "buffer should be full (4096)");

    /* Overflow path: safety valve would flush then copy remaining */
    if (to_copy < dp_found) {
        /* In real code: WaitForSingleObject + handoff batch to sender */
        /* Simulate: create batch from current buffer */
        dp_t *batch = (dp_t *)malloc(dp_accum_count * sizeof(dp_t));
        ASSERT(batch != NULL, "batch malloc should succeed");
        memcpy(batch, dp_accum, dp_accum_count * sizeof(dp_t));

        /* Verify batch has correct data */
        ASSERT(batch[0].canon_x.hi == make_test_dp(0).canon_x.hi, "batch[0] correct");
        ASSERT(batch[4095].canon_x.hi == make_test_dp(10005).canon_x.hi, "batch[4095] correct");

        /* Copy overflow DPs to start of buffer */
        uint32_t overflow = dp_found - to_copy;
        ASSERT_EQ_U32(overflow, 4, "overflow should be 4");
        memcpy(dp_accum, kernel_out + to_copy, overflow * sizeof(dp_t));
        dp_accum_count = overflow;

        ASSERT_EQ_U32(dp_accum_count, 4, "buffer should have 4 overflow DPs");
        ASSERT(dp_accum[0].canon_x.hi == make_test_dp(10006).canon_x.hi, "overflow[0] correct");
        ASSERT(dp_accum[3].canon_x.hi == make_test_dp(10009).canon_x.hi, "overflow[3] correct");

        free(batch);
    }

    free(dp_accum);
    TEST_END();
}

static void test_nonblocking_flush(void) {
    TEST_BEGIN("Non-blocking flush to sender thread");
    mock_reset();

    ASSERT(dp_sender_start("test_project", "http://mock:32754", "TestWorker-W1") == 0,
           "sender start should succeed");

    dp_t *dp_accum = (dp_t *)malloc(DP_ACCUM_CAP * sizeof(dp_t));
    uint32_t dp_accum_count = 0;

    /* Accumulate 50 DPs */
    for (uint32_t i = 0; i < 50; i++) dp_accum[i] = make_test_dp(i);
    dp_accum_count = 50;

    /* Non-blocking check: sender should be idle (done_event initially signaled) */
    DWORD wait_result = WaitForSingleObject(g_dp_sender.done_event, 0);
    ASSERT(wait_result == WAIT_OBJECT_0, "sender should be idle initially");

    /* Flush */
    if (dp_accum_count > 0) {
        dp_t *batch = (dp_t *)malloc(dp_accum_count * sizeof(dp_t));
        memcpy(batch, dp_accum, dp_accum_count * sizeof(dp_t));
        ResetEvent(g_dp_sender.done_event);
        g_dp_sender.pending_dps = batch;
        g_dp_sender.pending_dp_count = dp_accum_count;
        SetEvent(g_dp_sender.wake_event);
        dp_accum_count = 0;
    }

    /* Wait for sender to complete */
    wait_result = WaitForSingleObject(g_dp_sender.done_event, 5000);
    ASSERT(wait_result == WAIT_OBJECT_0, "sender should complete within 5s");

    /* Verify mock received the DPs */
    ASSERT_EQ_INT(g_mock_post_count, 1, "exactly 1 POST should have been made");
    ASSERT_EQ_U32(g_mock_last_dp_count, 50, "POST should contain 50 DPs");
    ASSERT(dp_accum_count == 0, "buffer should be empty after flush");

    /* Verify JSON contains correct worker/project */
    ASSERT(g_mock_last_json != NULL, "JSON should exist");
    ASSERT(strstr(g_mock_last_json, "\"worker_id\":\"TestWorker-W1\"") != NULL,
           "JSON should contain worker_id");
    ASSERT(strstr(g_mock_last_json, "\"project_id\":\"test_project\"") != NULL,
           "JSON should contain project_id");

    dp_sender_stop();
    free(dp_accum);
    TEST_END();
}

static void test_multiple_flushes(void) {
    TEST_BEGIN("Multiple flush cycles");
    mock_reset();
    dp_sender_start("proj_multi", "http://mock:32754", "Worker-Multi");

    dp_t *dp_accum = (dp_t *)malloc(DP_ACCUM_CAP * sizeof(dp_t));
    uint32_t dp_accum_count = 0;

    for (int cycle = 0; cycle < 5; cycle++) {
        /* Accumulate 20 DPs */
        for (int i = 0; i < 20; i++)
            dp_accum[dp_accum_count++] = make_test_dp(cycle * 100 + i);

        /* Wait for previous send to complete */
        WaitForSingleObject(g_dp_sender.done_event, 5000);

        /* Flush */
        dp_t *batch = (dp_t *)malloc(dp_accum_count * sizeof(dp_t));
        memcpy(batch, dp_accum, dp_accum_count * sizeof(dp_t));
        ResetEvent(g_dp_sender.done_event);
        g_dp_sender.pending_dps = batch;
        g_dp_sender.pending_dp_count = dp_accum_count;
        SetEvent(g_dp_sender.wake_event);
        dp_accum_count = 0;
    }

    /* Wait for last send */
    WaitForSingleObject(g_dp_sender.done_event, 5000);

    ASSERT_EQ_INT(g_mock_post_count, 5, "should have made 5 POSTs");

    dp_sender_stop();
    free(dp_accum);
    TEST_END();
}

static void test_shutdown_flush(void) {
    TEST_BEGIN("Shutdown flushes remaining buffer");
    mock_reset();
    dp_sender_start("proj_shutdown", "http://mock:32754", "Worker-Shutdown");

    dp_t *dp_accum = (dp_t *)malloc(DP_ACCUM_CAP * sizeof(dp_t));
    uint32_t dp_accum_count = 0;

    /* Accumulate 37 DPs (odd number, not flushed yet) */
    for (uint32_t i = 0; i < 37; i++)
        dp_accum[dp_accum_count++] = make_test_dp(i);

    /* Simulate shutdown path (exact code from solver_fast.cu) */
    WaitForSingleObject(g_dp_sender.done_event, 5000);
    if (dp_accum_count > 0) {
        dp_t *batch = (dp_t *)malloc(dp_accum_count * sizeof(dp_t));
        memcpy(batch, dp_accum, dp_accum_count * sizeof(dp_t));
        ResetEvent(g_dp_sender.done_event);
        g_dp_sender.pending_dps = batch;
        g_dp_sender.pending_dp_count = dp_accum_count;
        SetEvent(g_dp_sender.wake_event);
        WaitForSingleObject(g_dp_sender.done_event, 5000);
        dp_accum_count = 0;
    }
    dp_sender_stop();

    ASSERT_EQ_INT(g_mock_post_count, 1, "shutdown should send 1 final batch");
    ASSERT_EQ_U32(g_mock_last_dp_count, 37, "final batch should have 37 DPs");

    free(dp_accum);
    TEST_END();
}

static void test_shutdown_empty_buffer(void) {
    TEST_BEGIN("Shutdown with empty buffer (no extra send)");
    mock_reset();
    dp_sender_start("proj_empty", "http://mock:32754", "Worker-Empty");

    dp_t *dp_accum = (dp_t *)malloc(DP_ACCUM_CAP * sizeof(dp_t));
    uint32_t dp_accum_count = 0;

    /* No DPs accumulated — shutdown should NOT send anything */
    WaitForSingleObject(g_dp_sender.done_event, 5000);
    if (dp_accum_count > 0) {
        /* This block should NOT execute */
        dp_t *batch = (dp_t *)malloc(dp_accum_count * sizeof(dp_t));
        memcpy(batch, dp_accum, dp_accum_count * sizeof(dp_t));
        ResetEvent(g_dp_sender.done_event);
        g_dp_sender.pending_dps = batch;
        g_dp_sender.pending_dp_count = dp_accum_count;
        SetEvent(g_dp_sender.wake_event);
        WaitForSingleObject(g_dp_sender.done_event, 5000);
        dp_accum_count = 0;
    }
    dp_sender_stop();

    ASSERT_EQ_INT(g_mock_post_count, 0, "no POST should be made with empty buffer");

    free(dp_accum);
    TEST_END();
}

static void test_solved_flag_propagation(void) {
    TEST_BEGIN("Solved flag propagates from sender");
    mock_reset();
    g_mock_respond_solved = 1;

    dp_sender_start("proj_solve", "http://mock:32754", "Worker-Solve");

    dp_t *dp_accum = (dp_t *)malloc(DP_ACCUM_CAP * sizeof(dp_t));
    uint32_t dp_accum_count = 0;

    /* Send 1 DP */
    dp_accum[dp_accum_count++] = make_test_dp(42);

    WaitForSingleObject(g_dp_sender.done_event, 5000);
    dp_t *batch = (dp_t *)malloc(dp_accum_count * sizeof(dp_t));
    memcpy(batch, dp_accum, dp_accum_count * sizeof(dp_t));
    ResetEvent(g_dp_sender.done_event);
    g_dp_sender.pending_dps = batch;
    g_dp_sender.pending_dp_count = dp_accum_count;
    SetEvent(g_dp_sender.wake_event);
    dp_accum_count = 0;

    WaitForSingleObject(g_dp_sender.done_event, 5000);

    ASSERT(InterlockedCompareExchange(&g_dp_sender.solved, 0, 0) == 1,
           "solved flag should be set");
    ASSERT(strcmp(g_dp_sender.solution, "MOCK_SOLUTION") == 0,
           "solution string should be 'MOCK_SOLUTION'");

    dp_sender_stop();
    free(dp_accum);
    TEST_END();
}

static void test_project_changed_flag(void) {
    TEST_BEGIN("Project changed flag propagates");
    mock_reset();
    g_mock_respond_project_changed = 1;

    dp_sender_start("proj_original", "http://mock:32754", "Worker-ProjChange");

    dp_t *dp_accum = (dp_t *)malloc(DP_ACCUM_CAP * sizeof(dp_t));
    uint32_t dp_accum_count = 0;

    dp_accum[dp_accum_count++] = make_test_dp(1);

    WaitForSingleObject(g_dp_sender.done_event, 5000);
    dp_t *batch = (dp_t *)malloc(dp_accum_count * sizeof(dp_t));
    memcpy(batch, dp_accum, dp_accum_count * sizeof(dp_t));
    ResetEvent(g_dp_sender.done_event);
    g_dp_sender.pending_dps = batch;
    g_dp_sender.pending_dp_count = dp_accum_count;
    SetEvent(g_dp_sender.wake_event);
    dp_accum_count = 0;

    WaitForSingleObject(g_dp_sender.done_event, 5000);

    ASSERT(InterlockedCompareExchange(&g_dp_sender.project_changed, 0, 0) == 1,
           "project_changed flag should be set");

    dp_sender_stop();
    free(dp_accum);
    TEST_END();
}

static void test_http_retry_on_failure(void) {
    TEST_BEGIN("HTTP retry after first failure");
    mock_reset();
    g_mock_post_fail_next = 1;  /* first POST fails, retry succeeds */

    dp_sender_start("proj_retry", "http://mock:32754", "Worker-Retry");

    dp_t *dp_accum = (dp_t *)malloc(DP_ACCUM_CAP * sizeof(dp_t));
    uint32_t dp_accum_count = 0;

    for (uint32_t i = 0; i < 5; i++)
        dp_accum[dp_accum_count++] = make_test_dp(i);

    WaitForSingleObject(g_dp_sender.done_event, 5000);
    dp_t *batch = (dp_t *)malloc(dp_accum_count * sizeof(dp_t));
    memcpy(batch, dp_accum, dp_accum_count * sizeof(dp_t));
    ResetEvent(g_dp_sender.done_event);
    g_dp_sender.pending_dps = batch;
    g_dp_sender.pending_dp_count = dp_accum_count;
    SetEvent(g_dp_sender.wake_event);
    dp_accum_count = 0;

    WaitForSingleObject(g_dp_sender.done_event, 5000);

    /* First failed, then retry succeeded → g_mock_post_count = 1 (only successful ones counted) */
    ASSERT_EQ_INT(g_mock_post_count, 1, "retry should succeed");
    ASSERT_EQ_U32(g_mock_last_dp_count, 5, "retried POST should have 5 DPs");

    dp_sender_stop();
    free(dp_accum);
    TEST_END();
}

static void test_json_serialization_values(void) {
    TEST_BEGIN("JSON serialization preserves DP values");
    mock_reset();
    dp_sender_start("proj_json", "http://mock:32754", "Worker-JSON");

    dp_t *dp_accum = (dp_t *)malloc(DP_ACCUM_CAP * sizeof(dp_t));
    uint32_t dp_accum_count = 0;

    /* Create DP with known exact values */
    dp_t special;
    special.canon_x.hi = 0x0000123456789ABCULL;
    special.canon_x.lo = 0x0000FEDCBA987654ULL;
    special.a.hi = 0x00000000DEADBEEFULL;
    special.a.lo = 0x00000000CAFEBABE;
    special.b.hi = 0x0000000012345678ULL;
    special.b.lo = 0x0000000087654321ULL;
    special.frob_idx = 42;
    dp_accum[dp_accum_count++] = special;

    WaitForSingleObject(g_dp_sender.done_event, 5000);
    dp_t *batch = (dp_t *)malloc(dp_accum_count * sizeof(dp_t));
    memcpy(batch, dp_accum, dp_accum_count * sizeof(dp_t));
    ResetEvent(g_dp_sender.done_event);
    g_dp_sender.pending_dps = batch;
    g_dp_sender.pending_dp_count = dp_accum_count;
    SetEvent(g_dp_sender.wake_event);
    dp_accum_count = 0;

    WaitForSingleObject(g_dp_sender.done_event, 5000);

    ASSERT(g_mock_last_json != NULL, "JSON should exist");
    ASSERT(strstr(g_mock_last_json, "\"cx_hi\":\"0000123456789ABC\"") != NULL,
           "cx_hi should be correct hex");
    ASSERT(strstr(g_mock_last_json, "\"cx_lo\":\"0000FEDCBA987654\"") != NULL,
           "cx_lo should be correct hex");
    ASSERT(strstr(g_mock_last_json, "\"frob\":42") != NULL,
           "frob_idx should be 42");

    dp_sender_stop();
    free(dp_accum);
    TEST_END();
}

static void test_single_dp(void) {
    TEST_BEGIN("Single DP accumulate + flush");
    mock_reset();
    dp_sender_start("proj_single", "http://mock:32754", "Worker-Single");

    dp_t *dp_accum = (dp_t *)malloc(DP_ACCUM_CAP * sizeof(dp_t));
    uint32_t dp_accum_count = 0;

    dp_accum[dp_accum_count++] = make_test_dp(999);

    WaitForSingleObject(g_dp_sender.done_event, 5000);
    dp_t *batch = (dp_t *)malloc(dp_accum_count * sizeof(dp_t));
    memcpy(batch, dp_accum, dp_accum_count * sizeof(dp_t));
    ResetEvent(g_dp_sender.done_event);
    g_dp_sender.pending_dps = batch;
    g_dp_sender.pending_dp_count = dp_accum_count;
    SetEvent(g_dp_sender.wake_event);
    dp_accum_count = 0;

    WaitForSingleObject(g_dp_sender.done_event, 5000);

    ASSERT_EQ_INT(g_mock_post_count, 1, "1 POST for 1 DP");
    ASSERT_EQ_U32(g_mock_last_dp_count, 1, "POST should contain 1 DP");

    dp_sender_stop();
    free(dp_accum);
    TEST_END();
}

static void test_large_batch_4096(void) {
    TEST_BEGIN("Full 4096-DP batch flush");
    mock_reset();
    dp_sender_start("proj_full", "http://mock:32754", "Worker-Full");

    dp_t *dp_accum = (dp_t *)malloc(DP_ACCUM_CAP * sizeof(dp_t));
    uint32_t dp_accum_count = 0;

    for (uint32_t i = 0; i < DP_ACCUM_CAP; i++)
        dp_accum[dp_accum_count++] = make_test_dp(i);

    ASSERT_EQ_U32(dp_accum_count, 4096, "buffer should be full");

    WaitForSingleObject(g_dp_sender.done_event, 5000);
    dp_t *batch = (dp_t *)malloc(dp_accum_count * sizeof(dp_t));
    memcpy(batch, dp_accum, dp_accum_count * sizeof(dp_t));
    ResetEvent(g_dp_sender.done_event);
    g_dp_sender.pending_dps = batch;
    g_dp_sender.pending_dp_count = dp_accum_count;
    SetEvent(g_dp_sender.wake_event);
    dp_accum_count = 0;

    WaitForSingleObject(g_dp_sender.done_event, 5000);

    ASSERT_EQ_INT(g_mock_post_count, 1, "1 POST for full batch");
    ASSERT_EQ_U32(g_mock_last_dp_count, 4096, "POST should contain 4096 DPs");

    dp_sender_stop();
    free(dp_accum);
    TEST_END();
}

static void test_memory_ownership(void) {
    TEST_BEGIN("Memory ownership: sender frees batch");
    mock_reset();
    dp_sender_start("proj_mem", "http://mock:32754", "Worker-Mem");

    dp_t *dp_accum = (dp_t *)malloc(DP_ACCUM_CAP * sizeof(dp_t));
    uint32_t dp_accum_count = 0;

    for (uint32_t i = 0; i < 10; i++)
        dp_accum[dp_accum_count++] = make_test_dp(i);

    WaitForSingleObject(g_dp_sender.done_event, 5000);

    /* Create batch — main thread allocates, sender will free */
    dp_t *batch = (dp_t *)malloc(dp_accum_count * sizeof(dp_t));
    memcpy(batch, dp_accum, dp_accum_count * sizeof(dp_t));
    ResetEvent(g_dp_sender.done_event);
    g_dp_sender.pending_dps = batch;
    g_dp_sender.pending_dp_count = dp_accum_count;
    SetEvent(g_dp_sender.wake_event);
    dp_accum_count = 0;

    /* Wait for sender to process */
    WaitForSingleObject(g_dp_sender.done_event, 5000);

    /* After sender completes: pending_dps should be NULL (freed by sender) */
    ASSERT(g_dp_sender.pending_dps == NULL, "pending_dps should be NULL after send");
    ASSERT_EQ_U32(g_dp_sender.pending_dp_count, 0, "pending_dp_count should be 0");

    dp_sender_stop();
    free(dp_accum);
    TEST_END();
}

static void test_sender_start_stop_cycle(void) {
    TEST_BEGIN("Sender start/stop cycle (no leaks)");
    mock_reset();

    /* Start and stop 3 times — should not leak handles or memory */
    for (int i = 0; i < 3; i++) {
        int rc = dp_sender_start("proj_cycle", "http://mock:32754", "Worker-Cycle");
        ASSERT(rc == 0, "start should succeed");
        dp_sender_stop();
    }

    ASSERT(g_dp_sender.thread == NULL, "thread should be NULL after stop");
    ASSERT(g_dp_sender.wake_event == NULL, "wake_event should be NULL after stop");
    ASSERT(g_dp_sender.done_event == NULL, "done_event should be NULL after stop");
    ASSERT(g_dp_sender.pending_dps == NULL, "pending_dps should be NULL after stop");

    TEST_END();
}

/* ═══════════════════════════════════════════════
 * MAIN
 * ═══════════════════════════════════════════════ */
int main(void) {
    printf("============================================================\n");
    printf("  DP Buffer Decoupling — Unit Tests (v2.3.2)\n");
    printf("============================================================\n\n");

    /* Buffer logic tests (no threads) */
    test_buffer_init();
    test_buffer_accumulate_small();
    test_buffer_accumulate_multiple_rounds();
    test_buffer_exact_full();
    test_buffer_overflow_handling();

    /* Sender thread integration tests (with mock HTTP) */
    test_nonblocking_flush();
    test_multiple_flushes();
    test_shutdown_flush();
    test_shutdown_empty_buffer();
    test_solved_flag_propagation();
    test_project_changed_flag();
    test_http_retry_on_failure();
    test_json_serialization_values();
    test_single_dp();
    test_large_batch_4096();
    test_memory_ownership();
    test_sender_start_stop_cycle();

    printf("\n============================================================\n");
    printf("  Results: %d/%d PASS", g_tests_pass, g_tests_run);
    if (g_tests_fail > 0)
        printf(", %d FAIL", g_tests_fail);
    printf("\n============================================================\n");

    mock_reset();
    return g_tests_fail > 0 ? 1 : 0;
}
