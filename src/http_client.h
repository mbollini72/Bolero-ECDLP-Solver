/* ============================================================
 * http_client.h — Minimal WinHTTP client for distributed agent mode
 *
 * Zero external dependencies: uses WinHTTP built into Windows.
 * Provides simple GET/POST functions for JSON and binary payloads.
 * ============================================================ */
#ifndef HTTP_CLIENT_H
#define HTTP_CLIENT_H

#ifdef _WIN32
#include <windows.h>
#include <winhttp.h>
#pragma comment(lib, "winhttp.lib")
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Response buffer */
typedef struct {
    char   *body;
    size_t  body_len;
    int     status_code;
} http_response_t;

static void http_free(http_response_t *r) {
    if (r->body) { free(r->body); r->body = NULL; }
    r->body_len = 0;
}

/* ── Parse URL into host:port/path ── */
typedef struct {
    char host[256];
    int  port;
    char path[512];
} parsed_url_t;

static int parse_url(const char *url, parsed_url_t *out) {
    memset(out, 0, sizeof(*out));
    out->port = 80;

    const char *p = url;
    if (strncmp(p, "http://", 7) == 0) p += 7;
    else if (strncmp(p, "https://", 8) == 0) { p += 8; out->port = 443; }

    /* host[:port] */
    const char *slash = strchr(p, '/');
    const char *colon = strchr(p, ':');
    if (colon && (!slash || colon < slash)) {
        int hlen = (int)(colon - p);
        if (hlen >= 256) return -1;
        memcpy(out->host, p, hlen);
        out->host[hlen] = 0;
        out->port = atoi(colon + 1);
        p = slash ? slash : colon + strlen(colon + 1) + 1;
    } else if (slash) {
        int hlen = (int)(slash - p);
        if (hlen >= 256) return -1;
        memcpy(out->host, p, hlen);
        out->host[hlen] = 0;
        p = slash;
    } else {
        strncpy(out->host, p, 255);
        p = p + strlen(p);
    }
    if (*p) strncpy(out->path, p, 511);
    else strcpy(out->path, "/");
    return 0;
}

#ifdef _WIN32

/* ── WinHTTP request (Windows) ── */
static int http_request(const char *method, const char *url,
                        const void *body, size_t body_len,
                        const char *content_type,
                        http_response_t *resp)
{
    memset(resp, 0, sizeof(*resp));
    resp->status_code = -1;

    parsed_url_t u;
    if (parse_url(url, &u) < 0) return -1;

    /* Convert host to wide string */
    wchar_t whost[256];
    MultiByteToWideChar(CP_UTF8, 0, u.host, -1, whost, 256);

    wchar_t wpath[512];
    MultiByteToWideChar(CP_UTF8, 0, u.path, -1, wpath, 512);

    wchar_t wmethod[16];
    MultiByteToWideChar(CP_UTF8, 0, method, -1, wmethod, 16);

    HINTERNET hSession = WinHttpOpen(L"ArmadilloAgent/2.3.8",
                                     WINHTTP_ACCESS_TYPE_DEFAULT_PROXY,
                                     WINHTTP_NO_PROXY_NAME,
                                     WINHTTP_NO_PROXY_BYPASS, 0);
    if (!hSession) return -1;

    /* Set timeouts: 5s resolve, 5s connect, 10s send, 10s receive */
    WinHttpSetTimeouts(hSession, 5000, 5000, 10000, 10000);

    HINTERNET hConnect = WinHttpConnect(hSession, whost, (INTERNET_PORT)u.port, 0);
    if (!hConnect) { WinHttpCloseHandle(hSession); return -1; }

    HINTERNET hRequest = WinHttpOpenRequest(hConnect, wmethod, wpath,
                                            NULL, WINHTTP_NO_REFERER,
                                            WINHTTP_DEFAULT_ACCEPT_TYPES, 0);
    if (!hRequest) {
        WinHttpCloseHandle(hConnect);
        WinHttpCloseHandle(hSession);
        return -1;
    }

    /* Set content type header if specified */
    if (content_type) {
        wchar_t wheader[256];
        char header[256];
        snprintf(header, sizeof(header), "Content-Type: %s", content_type);
        MultiByteToWideChar(CP_UTF8, 0, header, -1, wheader, 256);
        WinHttpAddRequestHeaders(hRequest, wheader, (DWORD)-1,
                                WINHTTP_ADDREQ_FLAG_ADD | WINHTTP_ADDREQ_FLAG_REPLACE);
    }

    /* Send request */
    DWORD dwStatusCode = 0;
    DWORD dwSize = sizeof(dwStatusCode);
    BOOL bResult = WinHttpSendRequest(hRequest,
                                      WINHTTP_NO_ADDITIONAL_HEADERS, 0,
                                      (LPVOID)body, (DWORD)body_len,
                                      (DWORD)body_len, 0);
    if (!bResult) goto cleanup;

    bResult = WinHttpReceiveResponse(hRequest, NULL);
    if (!bResult) goto cleanup;
    WinHttpQueryHeaders(hRequest,
                       WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                       WINHTTP_HEADER_NAME_BY_INDEX,
                       &dwStatusCode, &dwSize, WINHTTP_NO_HEADER_INDEX);
    resp->status_code = (int)dwStatusCode;

    /* Read response body */
    {
        size_t total = 0, cap = 4096;
        resp->body = (char *)malloc(cap);
        if (!resp->body) goto cleanup;

        DWORD dwDownloaded = 0;
        DWORD dwAvailable = 0;
        while (WinHttpQueryDataAvailable(hRequest, &dwAvailable) && dwAvailable > 0) {
            if (total + dwAvailable + 1 > cap) {
                cap = (total + dwAvailable + 1) * 2;
                char *tmp = (char *)realloc(resp->body, cap);
                if (!tmp) break;
                resp->body = tmp;
            }
            WinHttpReadData(hRequest, resp->body + total, dwAvailable, &dwDownloaded);
            total += dwDownloaded;
        }
        resp->body[total] = '\0';
        resp->body_len = total;
    }

cleanup:
    WinHttpCloseHandle(hRequest);
    WinHttpCloseHandle(hConnect);
    WinHttpCloseHandle(hSession);
    return (resp->status_code > 0) ? 0 : -1;
}

#endif /* _WIN32 */

/* ── Convenience functions ── */
static int http_get(const char *url, http_response_t *resp) {
    return http_request("GET", url, NULL, 0, NULL, resp);
}

static int http_post_json(const char *url, const char *json_body, http_response_t *resp) {
    return http_request("POST", url, json_body, strlen(json_body),
                        "application/json", resp);
}

static int http_post_binary(const char *url, const void *data, size_t len, http_response_t *resp) {
    return http_request("POST", url, data, len,
                        "application/octet-stream", resp);
}

/* ── Persistent connection (reuses WinHTTP session/connect across requests) ── */
#ifdef _WIN32

typedef struct {
    HINTERNET hSession;
    HINTERNET hConnect;
    int       initialized;
} http_persistent_t;

static http_persistent_t g_http_persist = {0};

/* ── Instance-based persistent connection API ──
 * Supports multiple independent persistent connections (e.g., main + sender).
 * The global g_http_persist wrappers below call these with &g_http_persist. */

static int http_persistent_open_inst(http_persistent_t *inst, const char *server_url) {
    if (inst->initialized) return 0;

    parsed_url_t u;
    if (parse_url(server_url, &u) < 0) return -1;

    wchar_t whost[256];
    MultiByteToWideChar(CP_UTF8, 0, u.host, -1, whost, 256);

    inst->hSession = WinHttpOpen(L"ArmadilloAgent/2.3.8",
                                 WINHTTP_ACCESS_TYPE_DEFAULT_PROXY,
                                 WINHTTP_NO_PROXY_NAME,
                                 WINHTTP_NO_PROXY_BYPASS, 0);
    if (!inst->hSession) return -1;
    WinHttpSetTimeouts(inst->hSession, 5000, 5000, 10000, 10000);

    inst->hConnect = WinHttpConnect(inst->hSession, whost,
                                    (INTERNET_PORT)u.port, 0);
    if (!inst->hConnect) {
        WinHttpCloseHandle(inst->hSession);
        inst->hSession = NULL;
        return -1;
    }
    inst->initialized = 1;
    return 0;
}

static void http_persistent_close_inst(http_persistent_t *inst) {
    if (inst->hConnect) { WinHttpCloseHandle(inst->hConnect); inst->hConnect = NULL; }
    if (inst->hSession) { WinHttpCloseHandle(inst->hSession); inst->hSession = NULL; }
    inst->initialized = 0;
}

static int http_persistent_request_inst(http_persistent_t *inst,
                                         const char *method, const char *path,
                                         const void *body, size_t body_len,
                                         const char *content_type,
                                         http_response_t *resp)
{
    memset(resp, 0, sizeof(*resp));
    resp->status_code = -1;
    if (!inst->initialized) return -1;

    wchar_t wpath[512], wmethod[16];
    MultiByteToWideChar(CP_UTF8, 0, path, -1, wpath, 512);
    MultiByteToWideChar(CP_UTF8, 0, method, -1, wmethod, 16);

    HINTERNET hRequest = WinHttpOpenRequest(inst->hConnect, wmethod, wpath,
                                            NULL, WINHTTP_NO_REFERER,
                                            WINHTTP_DEFAULT_ACCEPT_TYPES, 0);
    if (!hRequest) return -1;

    if (content_type) {
        wchar_t wheader[256];
        char header[256];
        snprintf(header, sizeof(header), "Content-Type: %s", content_type);
        MultiByteToWideChar(CP_UTF8, 0, header, -1, wheader, 256);
        WinHttpAddRequestHeaders(hRequest, wheader, (DWORD)-1,
                                WINHTTP_ADDREQ_FLAG_ADD | WINHTTP_ADDREQ_FLAG_REPLACE);
    }

    DWORD dwStatusCode = 0, dwSize = sizeof(dwStatusCode);
    BOOL bResult = WinHttpSendRequest(hRequest, WINHTTP_NO_ADDITIONAL_HEADERS, 0,
                                      (LPVOID)body, (DWORD)body_len, (DWORD)body_len, 0);
    if (!bResult) { WinHttpCloseHandle(hRequest); return -1; }

    bResult = WinHttpReceiveResponse(hRequest, NULL);
    if (!bResult) { WinHttpCloseHandle(hRequest); return -1; }

    WinHttpQueryHeaders(hRequest,
                       WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                       WINHTTP_HEADER_NAME_BY_INDEX,
                       &dwStatusCode, &dwSize, WINHTTP_NO_HEADER_INDEX);
    resp->status_code = (int)dwStatusCode;

    {
        size_t total = 0, cap = 4096;
        resp->body = (char *)malloc(cap);
        if (!resp->body) { WinHttpCloseHandle(hRequest); return -1; }
        DWORD dwDownloaded = 0, dwAvailable = 0;
        while (WinHttpQueryDataAvailable(hRequest, &dwAvailable) && dwAvailable > 0) {
            if (total + dwAvailable + 1 > cap) {
                cap = (total + dwAvailable + 1) * 2;
                char *tmp = (char *)realloc(resp->body, cap);
                if (!tmp) break;
                resp->body = tmp;
            }
            WinHttpReadData(hRequest, resp->body + total, dwAvailable, &dwDownloaded);
            total += dwDownloaded;
        }
        resp->body[total] = '\0';
        resp->body_len = total;
    }

    WinHttpCloseHandle(hRequest);
    return (resp->status_code > 0) ? 0 : -1;
}

static int http_persistent_post_json_inst(http_persistent_t *inst, const char *path,
                                           const char *json_body, http_response_t *resp) {
    return http_persistent_request_inst(inst, "POST", path, json_body, strlen(json_body),
                                        "application/json", resp);
}

/* ── Global persistent connection wrappers (backward-compatible) ── */

static int http_persistent_open(const char *server_url) {
    return http_persistent_open_inst(&g_http_persist, server_url);
}

static void http_persistent_close(void) {
    http_persistent_close_inst(&g_http_persist);
}

static int http_persistent_request(const char *method, const char *path,
                                    const void *body, size_t body_len,
                                    const char *content_type,
                                    http_response_t *resp) {
    return http_persistent_request_inst(&g_http_persist, method, path, body, body_len,
                                        content_type, resp);
}

static int http_persistent_post_json(const char *path, const char *json_body, http_response_t *resp) {
    return http_persistent_post_json_inst(&g_http_persist, path, json_body, resp);
}

#endif /* _WIN32 persistent */

/* ── Minimal JSON helpers (no external dependency) ── */

/* Extract a string value from JSON: "key":"value" → value
 * Returns malloc'd string or NULL. Caller must free. */
static char *json_get_string(const char *json, const char *key) {
    char pattern[128];
    snprintf(pattern, sizeof(pattern), "\"%s\":", key);
    const char *start = strstr(json, pattern);
    if (!start) return NULL;
    start += strlen(pattern);
    /* Skip whitespace */
    while (*start == ' ' || *start == '\t') start++;
    if (*start == '"') {
        start++;
        const char *end = start;
        while (*end && *end != '"') {
            if (*end == '\\') end++; /* skip escaped chars */
            end++;
        }
        int len = (int)(end - start);
        char *result = (char *)malloc(len + 1);
        memcpy(result, start, len);
        result[len] = 0;
        return result;
    }
    /* null value */
    if (strncmp(start, "null", 4) == 0) return NULL;
    return NULL;
}

/* Extract an integer value from JSON: "key":123 → 123 */
static int json_get_int(const char *json, const char *key, int def) {
    char pattern[128];
    snprintf(pattern, sizeof(pattern), "\"%s\":", key);
    const char *start = strstr(json, pattern);
    if (!start) return def;
    start += strlen(pattern);
    while (*start == ' ' || *start == '\t') start++;
    if (*start == '-' || (*start >= '0' && *start <= '9'))
        return atoi(start);
    return def;
}

/* Check if JSON has "key":true */
static int json_get_bool(const char *json, const char *key) {
    char pattern[128];
    snprintf(pattern, sizeof(pattern), "\"%s\":", key);
    const char *start = strstr(json, pattern);
    if (!start) return 0;
    start += strlen(pattern);
    while (*start == ' ') start++;
    return (strncmp(start, "true", 4) == 0);
}

/* ── Base64 decode (for walk table) ── */
static const unsigned char b64_table[] = {
    64,64,64,64,64,64,64,64,64,64,64,64,64,64,64,64,
    64,64,64,64,64,64,64,64,64,64,64,64,64,64,64,64,
    64,64,64,64,64,64,64,64,64,64,64,62,64,64,64,63,
    52,53,54,55,56,57,58,59,60,61,64,64,64,0, 64,64,
    64, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
    15,16,17,18,19,20,21,22,23,24,25,64,64,64,64,64,
    64,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
    41,42,43,44,45,46,47,48,49,50,51,64,64,64,64,64,
};

static size_t base64_decode(const char *src, size_t src_len, unsigned char *dst) {
    size_t out = 0;
    unsigned int buf = 0;
    int bits = 0;
    for (size_t i = 0; i < src_len; i++) {
        unsigned char c = (unsigned char)src[i];
        if (c == '=' || c >= 128) continue;
        unsigned char v = b64_table[c];
        if (v == 64) continue;
        buf = (buf << 6) | v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            dst[out++] = (unsigned char)(buf >> bits);
        }
    }
    return out;
}

#endif /* HTTP_CLIENT_H */
