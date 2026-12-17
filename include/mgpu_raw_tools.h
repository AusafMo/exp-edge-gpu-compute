#ifndef MGPU_RAW_TOOLS_H
#define MGPU_RAW_TOOLS_H

/*
 * mgpu_raw_tools.h — Zero-Bloat Native C11 Tooling & Retrieval Engine for Mobile Edge AI
 *
 * Pure C11 + BearSSL static TLS 1.2 + POSIX pthreads (zero Python, zero Node, zero curl):
 *   1. `mgpu_eval_program`: Sub-microsecond (<4 us) 64-bit IEEE-754 recursive-descent
 *      algebra & math interpreter (`s1 = ...`, `ans = ...`, `+ - * / % ^`, `sqrt`, `%`).
 *   2. `mgpu_raw_search`: Parallel multi-thread HTTPS search using in-process DNS caching,
 *      raw `TCP_NODELAY` sockets + BearSSL, querying Wikipedia Full-Text Search + 24 KB
 *      article plaintext with C BM25 sliding-window passage extraction + DuckDuckGo
 *      Instant Answer JSON in ~150-280 ms.
 *   3. `mgpu_local_llm_complete`: Direct keep-alive/raw C HTTP client to local port 8081
 *      `llama-server-mgpu` for multi-stage guided reasoning.
 */

#include <arpa/inet.h>
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#include "bearssl.h"

/* ============================================================================
 * High-Resolution Monotonic Timer
 * ============================================================================ */
static inline double mgpu_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

/* ============================================================================
 * 1. Sub-Microsecond Recursive-Descent C Math & Multi-Step Algebra Engine
 * ============================================================================ */
typedef struct {
    char   name[32];
    double val;
} mgpu_var_t;

typedef struct {
    const char* p;
    int         err;
    mgpu_var_t  vars[64];
    int         nvars;
} mgpu_calc_ctx_t;

static double mgpu_parse_expr(mgpu_calc_ctx_t* c);

static void mgpu_skip_ws(mgpu_calc_ctx_t* c) {
    while (*c->p == ' ' || *c->p == '\t' || *c->p == '$') c->p++;
}

static double mgpu_lookup_var(const mgpu_calc_ctx_t* c, const char* name) {
    for (int i = c->nvars - 1; i >= 0; --i) {
        if (strcasecmp(c->vars[i].name, name) == 0) return c->vars[i].val;
    }
    if (strcasecmp(name, "pi") == 0) return 3.14159265358979323846;
    if (strcasecmp(name, "e") == 0)  return 2.71828182845904523536;
    return NAN;
}

static double mgpu_parse_primary(mgpu_calc_ctx_t* c) {
    mgpu_skip_ws(c);
    if (*c->p == '+') { c->p++; return mgpu_parse_primary(c); }
    if (*c->p == '-') { c->p++; return -mgpu_parse_primary(c); }

    if (*c->p == '(') {
        c->p++;
        double v = mgpu_parse_expr(c);
        mgpu_skip_ws(c);
        if (*c->p == ')') c->p++;
        mgpu_skip_ws(c);
        if (*c->p == '%' && !isdigit((unsigned char)c->p[1])) { c->p++; v *= 0.01; }
        return v;
    }

    if (isdigit((unsigned char)*c->p) || *c->p == '.') {
        char nbuf[64];
        int ni = 0;
        while ((isdigit((unsigned char)*c->p) || *c->p == '.' || *c->p == ',') && ni < 60) {
            if (*c->p != ',') nbuf[ni++] = *c->p;
            c->p++;
        }
        if ((*c->p == 'e' || *c->p == 'E') &&
            (isdigit((unsigned char)c->p[1]) || c->p[1] == '+' || c->p[1] == '-')) {
            nbuf[ni++] = *c->p++;
            if (*c->p == '+' || *c->p == '-') nbuf[ni++] = *c->p++;
            while (isdigit((unsigned char)*c->p) && ni < 62) nbuf[ni++] = *c->p++;
        }
        nbuf[ni] = '\0';
        double v = strtod(nbuf, NULL);
        mgpu_skip_ws(c);
        if (*c->p == '%' && !isdigit((unsigned char)c->p[1]) && c->p[1] != '(') {
            c->p++;
            v *= 0.01;
        }
        return v;
    }

    if (isalpha((unsigned char)*c->p) || *c->p == '_') {
        char id[24];
        int ii = 0;
        while ((isalnum((unsigned char)*c->p) || *c->p == '_') && ii < 23) {
            id[ii++] = *c->p++;
        }
        id[ii] = '\0';
        mgpu_skip_ws(c);
        if (*c->p == '(') {
            c->p++;
            double a = mgpu_parse_expr(c);
            double b = 0.0;
            int has_b = 0;
            mgpu_skip_ws(c);
            if (*c->p == ',') { c->p++; b = mgpu_parse_expr(c); has_b = 1; }
            mgpu_skip_ws(c);
            if (*c->p == ')') c->p++;
            if (strcasecmp(id, "sqrt") == 0)  return sqrt(a);
            if (strcasecmp(id, "abs") == 0 || strcasecmp(id, "fabs") == 0) return fabs(a);
            if (strcasecmp(id, "floor") == 0) return floor(a);
            if (strcasecmp(id, "ceil") == 0)  return ceil(a);
            if (strcasecmp(id, "round") == 0) return round(a);
            if (strcasecmp(id, "ln") == 0 || strcasecmp(id, "log") == 0) return log(a);
            if (strcasecmp(id, "log10") == 0) return log10(a);
            if (strcasecmp(id, "sin") == 0)   return sin(a);
            if (strcasecmp(id, "cos") == 0)   return cos(a);
            if (strcasecmp(id, "pow") == 0 && has_b) return pow(a, b);
            if (strcasecmp(id, "min") == 0 && has_b) return (a < b) ? a : b;
            if (strcasecmp(id, "max") == 0 && has_b) return (a > b) ? a : b;
            c->err = 1;
            return NAN;
        }
        double vv = mgpu_lookup_var(c, id);
        if (isnan(vv)) c->err = 1;
        return vv;
    }

    c->err = 1;
    return NAN;
}

static double mgpu_parse_pow(mgpu_calc_ctx_t* c) {
    double lhs = mgpu_parse_primary(c);
    mgpu_skip_ws(c);
    if (*c->p == '^') {
        c->p++;
        double rhs = mgpu_parse_pow(c);
        return pow(lhs, rhs);
    }
    if (c->p[0] == '*' && c->p[1] == '*') {
        c->p += 2;
        double rhs = mgpu_parse_pow(c);
        return pow(lhs, rhs);
    }
    return lhs;
}

static double mgpu_parse_mul(mgpu_calc_ctx_t* c) {
    double lhs = mgpu_parse_pow(c);
    for (;;) {
        mgpu_skip_ws(c);
        char op = *c->p;
        if (op == '*' && c->p[1] != '*') {
            c->p++;
            lhs *= mgpu_parse_pow(c);
        } else if (op == '/' && c->p[1] == '/') {
            c->p += 2;
            double r = mgpu_parse_pow(c);
            lhs = (r != 0.0) ? floor(lhs / r) : NAN;
        } else if (op == '/') {
            c->p++;
            double r = mgpu_parse_pow(c);
            lhs = (r != 0.0) ? (lhs / r) : NAN;
        } else if (op == '%') {
            c->p++;
            double r = mgpu_parse_pow(c);
            lhs = (r != 0.0) ? fmod(lhs, r) : NAN;
        } else {
            break;
        }
    }
    return lhs;
}

static double mgpu_parse_expr(mgpu_calc_ctx_t* c) {
    double lhs = mgpu_parse_mul(c);
    for (;;) {
        mgpu_skip_ws(c);
        char op = *c->p;
        if (op == '+') {
            c->p++;
            lhs += mgpu_parse_mul(c);
        } else if (op == '-') {
            c->p++;
            lhs -= mgpu_parse_mul(c);
        } else {
            break;
        }
    }
    return lhs;
}

static inline void mgpu_format_num(double v, char* out, size_t cap) {
    if (isnan(v) || isinf(v)) {
        snprintf(out, cap, "NaN");
        return;
    }
    double rv = round(v);
    if (fabs(v - rv) < 1e-7 && fabs(rv) < 1e15) {
        snprintf(out, cap, "%lld", (long long)rv);
    } else {
        snprintf(out, cap, "%.6g", v);
    }
}

/*
 * Evaluates a multi-line algebraic program (`s1 = 16 - 3 - 4`, `s2 = s1 * 2`, `ans = s2`)
 * or raw `@calc(...)` expressions in <4 microseconds, writing a clean execution trace.
 * Returns number of evaluated steps (>0 on success) and populates `final_val_out`.
 */
static inline int mgpu_eval_program(const char* text,
                                    char* trace_out, size_t trace_cap,
                                    char* final_val_out, size_t final_cap) {
    mgpu_calc_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    trace_out[0] = '\0';
    final_val_out[0] = '\0';
    size_t toff = 0;
    int steps = 0;
    double last_val = NAN;

    const char* cur = text;
    while (*cur) {
        const char* nl = strchr(cur, '\n');
        size_t len = nl ? (size_t)(nl - cur) : strlen(cur);
        char line[256];
        if (len >= sizeof(line)) len = sizeof(line) - 1;
        memcpy(line, cur, len);
        line[len] = '\0';
        cur = nl ? (nl + 1) : (cur + len);

        /* Strip comments (`#`, or `//` when followed by prose words rather than floor-div) */
        char* cmt = strstr(line, "//");
        if (cmt) {
            const char* cp2 = cmt + 2;
            while (*cp2 == ' ' || *cp2 == '\t') cp2++;
            if (isalpha((unsigned char)cp2[0]) && isalpha((unsigned char)cp2[1]) &&
                isalpha((unsigned char)cp2[2])) {
                *cmt = '\0';
            }
        }
        cmt = strchr(line, '#');
        if (cmt) *cmt = '\0';

        /* Look for `var = expr` (e.g., `s1 = ...`, `eggs_left = ...`, `ans = ...`) */
        char* eq = strchr(line, '=');
        if (eq && eq > line && eq[1] != '=' && eq[-1] != '!' && eq[-1] != '<' && eq[-1] != '>') {
            /* Extract LHS identifier */
            char* lp = line;
            while (*lp == ' ' || *lp == '\t' || *lp == '-' || *lp == '*') lp++;
            char vname[32];
            int vi = 0;
            while (lp < eq && (isalnum((unsigned char)*lp) || *lp == '_') && vi < 31) {
                vname[vi++] = *lp++;
            }
            vname[vi] = '\0';
            while (lp < eq && (*lp == ' ' || *lp == '\t')) lp++;

            if (vi > 0 && lp == eq && (isalpha((unsigned char)vname[0]) || vname[0] == '_')) {
                ctx.p = eq + 1;
                ctx.err = 0;
                double val = mgpu_parse_expr(&ctx);
                if (!ctx.err && !isnan(val) && !isinf(val)) {
                    int slot = -1;
                    for (int i = 0; i < ctx.nvars; ++i) {
                        if (strcasecmp(ctx.vars[i].name, vname) == 0) { slot = i; break; }
                    }
                    if (slot < 0 && ctx.nvars < 64) slot = ctx.nvars++;
                    if (slot >= 0) {
                        snprintf(ctx.vars[slot].name, sizeof(ctx.vars[slot].name), "%s", vname);
                        ctx.vars[slot].val = val;
                    }
                    char num_s[48];
                    mgpu_format_num(val, num_s, sizeof(num_s));
                    toff += (size_t)snprintf(trace_out + toff,
                                             (toff < trace_cap) ? (trace_cap - toff) : 0,
                                             "%s%s = %s", (steps > 0 ? "; " : ""), vname, num_s);
                    last_val = val;
                    if (strcasecmp(vname, "ans") == 0 || strcasecmp(vname, "answer") == 0 ||
                        strcasecmp(vname, "final") == 0 || strcasecmp(vname, "result") == 0) {
                        snprintf(final_val_out, final_cap, "%s", num_s);
                        steps++;
                        break; /* Stop immediately at first `ans = ...` so trailing babble cannot overwrite it */
                    }
                    steps++;
                }
            }
        }

        /* Also support inline `@calc(expr)` anywhere in the line */
        const char* cp = strstr(line, "@calc(");
        if (!cp) cp = strstr(line, "calc(");
        if (cp) {
            const char* open_p = strchr(cp, '(');
            if (open_p) {
                int depth = 1;
                const char* q = open_p + 1;
                while (*q && depth > 0) {
                    if (*q == '(') depth++;
                    else if (*q == ')') depth--;
                    q++;
                }
                if (depth == 0) {
                    char expr[160];
                    size_t elen = (size_t)((q - 1) - (open_p + 1));
                    if (elen < sizeof(expr)) {
                        memcpy(expr, open_p + 1, elen);
                        expr[elen] = '\0';
                        ctx.p = expr;
                        ctx.err = 0;
                        double val = mgpu_parse_expr(&ctx);
                        if (!ctx.err && !isnan(val) && !isinf(val)) {
                            char num_s[48];
                            mgpu_format_num(val, num_s, sizeof(num_s));
                            toff += (size_t)snprintf(trace_out + toff,
                                                     (toff < trace_cap) ? (trace_cap - toff) : 0,
                                                     "%s%s => %s", (steps > 0 ? "; " : ""), expr, num_s);
                            last_val = val;
                            steps++;
                        }
                    }
                }
            }
        }
    }

    if (final_val_out[0] == '\0' && !isnan(last_val)) {
        mgpu_format_num(last_val, final_val_out, final_cap);
    }
    return steps;
}

/* ============================================================================
 * 2. Verified BearSSL HTTPS Client + In-Process DNS Cache
 *
 * Trust anchors are loaded once from the OS CA store (or an explicit
 * MGPU_CA_BUNDLE PEM file/directory). BearSSL's minimal X.509 engine performs
 * chain signature, validity-date, and hostname verification; any failure
 * aborts the HTTPS request (fail closed).
 * ============================================================================ */
#define MGPU_TA_MAX 320

typedef struct {
    unsigned char* buf;
    size_t len;
    size_t cap;
} mgpu_blob_t;

static void mgpu_blob_append(mgpu_blob_t* b, const void* data, size_t len) {
    if (len == 0) return;
    if (b->len + len + 1 > b->cap) {
        size_t ncap = b->cap ? b->cap : 128;
        while (ncap < b->len + len + 1) ncap *= 2;
        unsigned char* nb = (unsigned char*)realloc(b->buf, ncap);
        if (!nb) return;
        b->buf = nb;
        b->cap = ncap;
    }
    memcpy(b->buf + b->len, data, len);
    b->len += len;
    b->buf[b->len] = '\0';
}

static void mgpu_dn_append(void* ctx, const void* buf, size_t len) {
    mgpu_blob_append((mgpu_blob_t*)ctx, buf, len);
}

static void mgpu_pem_dest_append(void* ctx, const void* buf, size_t len) {
    mgpu_blob_append((mgpu_blob_t*)ctx, buf, len);
}

typedef struct {
    br_x509_trust_anchor* items;
    size_t count;
    size_t cap;
} mgpu_ta_list_t;

static void mgpu_ta_clear(br_x509_trust_anchor* ta) {
    if (!ta) return;
    free(ta->dn.data);
    ta->dn.data = NULL;
    ta->dn.len = 0;
    if (ta->pkey.key_type == BR_KEYTYPE_RSA) {
        free(ta->pkey.key.rsa.n);
        free(ta->pkey.key.rsa.e);
        ta->pkey.key.rsa.n = NULL;
        ta->pkey.key.rsa.e = NULL;
    } else if (ta->pkey.key_type == BR_KEYTYPE_EC) {
        free(ta->pkey.key.ec.q);
        ta->pkey.key.ec.q = NULL;
    }
    ta->pkey.key_type = 0;
}

static unsigned char* mgpu_blob_dup(const void* src, size_t len) {
    unsigned char* p = (unsigned char*)malloc(len ? len : 1);
    if (p && len) memcpy(p, src, len);
    return p;
}

/* Decode one DER certificate into a BearSSL trust anchor (subject DN + pubkey). */
static int mgpu_cert_to_ta(const unsigned char* der, size_t der_len,
                           br_x509_trust_anchor* ta) {
    memset(ta, 0, sizeof(*ta));
    br_x509_decoder_context dc;
    mgpu_blob_t dn = {0};
    br_x509_decoder_init(&dc, mgpu_dn_append, &dn);
    br_x509_decoder_push(&dc, der, der_len);
    const br_x509_pkey* pk = br_x509_decoder_get_pkey(&dc);
    if (br_x509_decoder_last_error(&dc) != 0 || pk == NULL) {
        free(dn.buf);
        return 0;
    }
    ta->dn.data = dn.buf;
    ta->dn.len = dn.len;
    ta->flags = br_x509_decoder_isCA(&dc) ? BR_X509_TA_CA : 0;
    if (pk->key_type == BR_KEYTYPE_RSA) {
        ta->pkey.key_type = BR_KEYTYPE_RSA;
        ta->pkey.key.rsa.n = mgpu_blob_dup(pk->key.rsa.n, pk->key.rsa.nlen);
        ta->pkey.key.rsa.nlen = pk->key.rsa.nlen;
        ta->pkey.key.rsa.e = mgpu_blob_dup(pk->key.rsa.e, pk->key.rsa.elen);
        ta->pkey.key.rsa.elen = pk->key.rsa.elen;
        if (!ta->pkey.key.rsa.n || !ta->pkey.key.rsa.e) {
            mgpu_ta_clear(ta);
            return 0;
        }
    } else if (pk->key_type == BR_KEYTYPE_EC) {
        ta->pkey.key_type = BR_KEYTYPE_EC;
        ta->pkey.key.ec.curve = pk->key.ec.curve;
        ta->pkey.key.ec.q = mgpu_blob_dup(pk->key.ec.q, pk->key.ec.qlen);
        ta->pkey.key.ec.qlen = pk->key.ec.qlen;
        if (!ta->pkey.key.ec.q) {
            mgpu_ta_clear(ta);
            return 0;
        }
    } else {
        mgpu_ta_clear(ta);
        return 0;
    }
    return 1;
}

static int mgpu_ta_add_der(mgpu_ta_list_t* list, const unsigned char* der, size_t der_len) {
    if (list->count >= MGPU_TA_MAX) return 0;
    if (list->count == list->cap) {
        size_t ncap = list->cap ? list->cap * 2 : 64;
        br_x509_trust_anchor* ni =
            (br_x509_trust_anchor*)realloc(list->items, ncap * sizeof(*ni));
        if (!ni) return 0;
        list->items = ni;
        list->cap = ncap;
    }
    if (!mgpu_cert_to_ta(der, der_len, &list->items[list->count])) return 0;
    list->count++;
    return 1;
}

static void mgpu_ta_decode_pem(mgpu_ta_list_t* list, const unsigned char* src, size_t len) {
    br_pem_decoder_context pc;
    br_pem_decoder_init(&pc);
    mgpu_blob_t der = {0};
    const unsigned char* buf = src;
    size_t rem = len;
    int in_cert = 0;
    int failed = 0;
    int extra_nl = 1;
    while (rem > 0 || extra_nl) {
        if (rem == 0) {
            buf = (const unsigned char*)"\n";
            rem = 1;
            extra_nl = 0;
        }
        size_t consumed = br_pem_decoder_push(&pc, buf, rem);
        buf += consumed;
        rem -= consumed;
        switch (br_pem_decoder_event(&pc)) {
        case BR_PEM_BEGIN_OBJ: {
            const char* name = br_pem_decoder_name(&pc);
            in_cert = (name != NULL &&
                       (strcmp(name, "CERTIFICATE") == 0 ||
                        strcmp(name, "X509 CERTIFICATE") == 0));
            der.len = 0;
            br_pem_decoder_setdest(&pc, mgpu_pem_dest_append, &der);
            break;
        }
        case BR_PEM_END_OBJ:
            if (in_cert && der.len > 0) {
                (void)mgpu_ta_add_der(list, der.buf, der.len);
            }
            in_cert = 0;
            der.len = 0;
            break;
        case BR_PEM_ERROR:
            failed = 1;
            break;
        default:
            break;
        }
        if (failed) break;
        if (consumed == 0 && rem > 0) break;
    }
    free(der.buf);
}

static unsigned char* mgpu_read_entire_file(const char* path, size_t* out_len) {
    struct stat st;
    if (stat(path, &st) != 0 || !S_ISREG(st.st_mode)) return NULL;
    if (st.st_size <= 0 || st.st_size > (16 * 1024 * 1024)) return NULL;
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;
    size_t sz = (size_t)st.st_size;
    unsigned char* buf = (unsigned char*)malloc(sz);
    if (!buf) {
        fclose(f);
        return NULL;
    }
    size_t rd = fread(buf, 1, sz, f);
    fclose(f);
    if (rd != sz) {
        free(buf);
        return NULL;
    }
    *out_len = sz;
    return buf;
}

static int mgpu_ta_load_path(mgpu_ta_list_t* list, const char* path) {
    if (!path || !path[0]) return 0;
    struct stat st;
    if (stat(path, &st) != 0) return 0;
    size_t before = list->count;
    if (S_ISDIR(st.st_mode)) {
        DIR* dir = opendir(path);
        if (!dir) return 0;
        struct dirent* ent;
        while ((ent = readdir(dir)) != NULL && list->count < MGPU_TA_MAX) {
            if (ent->d_name[0] == '.') continue;
            char fp[1024];
            int n = snprintf(fp, sizeof(fp), "%s/%s", path, ent->d_name);
            if (n <= 0 || (size_t)n >= sizeof(fp)) continue;
            size_t flen = 0;
            unsigned char* data = mgpu_read_entire_file(fp, &flen);
            if (!data) continue;
            mgpu_ta_decode_pem(list, data, flen);
            free(data);
        }
        closedir(dir);
    } else if (S_ISREG(st.st_mode)) {
        size_t flen = 0;
        unsigned char* data = mgpu_read_entire_file(path, &flen);
        if (!data) return 0;
        mgpu_ta_decode_pem(list, data, flen);
        free(data);
    }
    return list->count > before;
}

static mgpu_ta_list_t g_ta_list = {0};
static int g_ta_state = 0; /* 0 = uninitialised, 1 = ready, -1 = failed */
static pthread_mutex_t g_ta_mu = PTHREAD_MUTEX_INITIALIZER;

static void mgpu_ta_load_all(mgpu_ta_list_t* list) {
    const char* env = getenv("MGPU_CA_BUNDLE");
    if (env && env[0]) {
        if (!mgpu_ta_load_path(list, env)) {
            fprintf(stderr, "[mgpu-tls] MGPU_CA_BUNDLE=%s yielded no usable CA anchors\n", env);
        }
        return;
    }
    static const char* const candidates[] = {
        "/etc/ssl/certs/ca-certificates.crt",
        "/etc/pki/tls/certs/ca-certificates.crt",
        "/etc/ssl/cert.pem",
        "/etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem",
        "/apex/com.android.conscrypt/cacerts",
        "/system/etc/security/cacerts",
        "/system/security/cacerts",
        NULL
    };
    for (int i = 0; candidates[i] != NULL; ++i) {
        if (mgpu_ta_load_path(list, candidates[i])) break;
    }
}

static int mgpu_trust_anchors_ready(void) {
    pthread_mutex_lock(&g_ta_mu);
    if (g_ta_state == 0) {
        mgpu_ta_load_all(&g_ta_list);
        g_ta_state = (g_ta_list.count > 0) ? 1 : -1;
        if (g_ta_state < 0) {
            fprintf(stderr, "[mgpu-tls] no system CA trust anchors found; HTTPS requests disabled (set MGPU_CA_BUNDLE)\n");
        }
    }
    int ok = (g_ta_state == 1);
    pthread_mutex_unlock(&g_ta_mu);
    return ok;
}

typedef struct {
    char            host[64];
    struct in_addr  addr4;
    int             valid;
} mgpu_dns_entry_t;

static mgpu_dns_entry_t g_dns_cache[16];
static pthread_mutex_t  g_dns_mu = PTHREAD_MUTEX_INITIALIZER;

static int mgpu_connect_tcp(const char* host, int port, int timeout_ms) {
    struct in_addr cached_ip;
    int have_cached = 0;

    pthread_mutex_lock(&g_dns_mu);
    for (int i = 0; i < 16; ++i) {
        if (g_dns_cache[i].valid && strcmp(g_dns_cache[i].host, host) == 0) {
            cached_ip = g_dns_cache[i].addr4;
            have_cached = 1;
            break;
        }
    }
    pthread_mutex_unlock(&g_dns_mu);

    if (!have_cached) {
        struct addrinfo hints, *res = NULL;
        memset(&hints, 0, sizeof(hints));
        hints.ai_family   = AF_INET;
        hints.ai_socktype = SOCK_STREAM;
        char pbuf[16];
        snprintf(pbuf, sizeof(pbuf), "%d", port);
        if (getaddrinfo(host, pbuf, &hints, &res) != 0 || !res) {
            return -1;
        }
        cached_ip = ((struct sockaddr_in*)res->ai_addr)->sin_addr;
        freeaddrinfo(res);

        pthread_mutex_lock(&g_dns_mu);
        for (int i = 0; i < 16; ++i) {
            if (!g_dns_cache[i].valid) {
                snprintf(g_dns_cache[i].host, sizeof(g_dns_cache[i].host), "%s", host);
                g_dns_cache[i].addr4 = cached_ip;
                g_dns_cache[i].valid = 1;
                break;
            }
        }
        pthread_mutex_unlock(&g_dns_mu);
    }

    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;

    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

    int flags = fcntl(fd, F_GETFL, 0);
    fcntl(fd, F_SETFL, flags | O_NONBLOCK);

    struct sockaddr_in sa;
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_port   = htons((uint16_t)port);
    sa.sin_addr   = cached_ip;

    int rc = connect(fd, (struct sockaddr*)&sa, sizeof(sa));
    if (rc < 0 && errno != EINPROGRESS) {
        close(fd);
        return -1;
    }
    if (rc < 0) {
        struct pollfd pfd = { .fd = fd, .events = POLLOUT, .revents = 0 };
        if (poll(&pfd, 1, timeout_ms) <= 0) {
            close(fd);
            return -1;
        }
        int so_err = 0;
        socklen_t slen = sizeof(so_err);
        getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &slen);
        if (so_err != 0) {
            close(fd);
            return -1;
        }
    }

    fcntl(fd, F_SETFL, flags);
    struct timeval tv;
    tv.tv_sec  = timeout_ms / 1000;
    tv.tv_usec = (timeout_ms % 1000) * 1000;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    return fd;
}

static int mgpu_br_read(void* ctx, unsigned char* buf, size_t len) {
    int fd = *(int*)ctx;
    for (;;) {
        ssize_t r = read(fd, buf, len);
        if (r < 0 && errno == EINTR) continue;
        return (r <= 0) ? -1 : (int)r;
    }
}

static int mgpu_br_write(void* ctx, const unsigned char* buf, size_t len) {
    int fd = *(int*)ctx;
    for (;;) {
        ssize_t w = write(fd, buf, len);
        if (w < 0 && errno == EINTR) continue;
        return (w <= 0) ? -1 : (int)w;
    }
}

/* Strip HTTP headers and decode `Transfer-Encoding: chunked` in-place */
static size_t mgpu_extract_http_body(char* raw, size_t raw_len, char* out, size_t out_cap) {
    raw[raw_len] = '\0';
    char* body = strstr(raw, "\r\n\r\n");
    if (!body) return 0;
    size_t hdr_len = (size_t)(body - raw);
    body += 4;
    size_t blen = raw_len - (hdr_len + 4);

    int is_chunked = 0;
    for (char* p = raw; p + 7 < body; ++p) {
        if (strncasecmp(p, "chunked", 7) == 0) { is_chunked = 1; break; }
    }

    if (!is_chunked) {
        if (blen >= out_cap) blen = out_cap - 1;
        memcpy(out, body, blen);
        out[blen] = '\0';
        return blen;
    }

    size_t woff = 0;
    char* cur = body;
    char* end = body + blen;
    while (cur < end && woff + 1 < out_cap) {
        char* crlf = strstr(cur, "\r\n");
        if (!crlf) break;
        size_t csz = (size_t)strtoul(cur, NULL, 16);
        if (csz == 0) break;
        cur = crlf + 2;
        if (cur + csz > end) csz = (size_t)(end - cur);
        if (woff + csz >= out_cap) csz = out_cap - 1 - woff;
        memcpy(out + woff, cur, csz);
        woff += csz;
        cur += csz;
        if (cur + 2 <= end && cur[0] == '\r' && cur[1] == '\n') cur += 2;
    }
    out[woff] = '\0';
    return woff;
}

static size_t mgpu_https_request(const char* method,
                                 const char* host,
                                 const char* path,
                                 const char* extra_hdrs,
                                 const char* post_body,
                                 char* out_body, size_t out_cap,
                                 int timeout_ms) {
    out_body[0] = '\0';
    if (!mgpu_trust_anchors_ready()) return 0;
    int fd = mgpu_connect_tcp(host, 443, timeout_ms);
    if (fd < 0) return 0;

    br_ssl_client_context sc;
    br_x509_minimal_context xc;
    unsigned char* iobuf = (unsigned char*)malloc(BR_SSL_BUFSIZE_BIDI);
    char* raw = (char*)malloc(out_cap + 16384U);
    if (!iobuf || !raw) {
        free(iobuf); free(raw); close(fd);
        return 0;
    }

    br_ssl_client_init_full(&sc, &xc, g_ta_list.items, g_ta_list.count);
    br_ssl_engine_set_x509(&sc.eng, &xc.vtable);
    br_ssl_engine_set_buffer(&sc.eng, iobuf, BR_SSL_BUFSIZE_BIDI, 1);

    unsigned char seed[32];
    int ufd = open("/dev/urandom", O_RDONLY);
    if (ufd >= 0) {
        (void)read(ufd, seed, sizeof(seed));
        close(ufd);
        br_ssl_engine_inject_entropy(&sc.eng, seed, sizeof(seed));
    }

    br_ssl_client_reset(&sc, host, 0);

    br_sslio_context ioc;
    br_sslio_init(&ioc, &sc.eng, mgpu_br_read, &fd, mgpu_br_write, &fd);

    size_t body_len = post_body ? strlen(post_body) : 0;
    char req[2048];
    int rlen;
    const char* ua = (strstr(host, "wikipedia.org") || strstr(host, "wikidata.org") || strstr(host, "wikimedia.org"))
        ? "MGPU-BareMetal-Edge/2.0 (https://huggingface.co/MoAusaf/Inkling-2-Distill-Qwen3.5-2B-v2; edge-research)"
        : "Mozilla/5.0 (Linux; Android 13; RMX3151) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Mobile Safari/537.36";

    if (post_body) {
        rlen = snprintf(req, sizeof(req),
                        "%s %s HTTP/1.1\r\n"
                        "Host: %s\r\n"
                        "User-Agent: %s\r\n"
                        "Accept: application/json, text/html, */*\r\n"
                        "Accept-Language: en-US,en;q=0.9\r\n"
                        "Content-Type: application/json\r\n"
                        "%s"
                        "Content-Length: %zu\r\n"
                        "Accept-Encoding: identity\r\n"
                        "Connection: close\r\n\r\n",
                        method, path, host, ua, extra_hdrs ? extra_hdrs : "", body_len);
    } else {
        rlen = snprintf(req, sizeof(req),
                        "%s %s HTTP/1.1\r\n"
                        "Host: %s\r\n"
                        "User-Agent: %s\r\n"
                        "Accept: text/html,application/xhtml+xml,application/json;q=0.9,*/*;q=0.8\r\n"
                        "Accept-Language: en-US,en;q=0.9\r\n"
                        "%s"
                        "Accept-Encoding: identity\r\n"
                        "Connection: close\r\n\r\n",
                        method, path, host, ua, extra_hdrs ? extra_hdrs : "");
    }

    if (br_sslio_write_all(&ioc, req, (size_t)rlen) < 0 ||
        (body_len > 0 && br_sslio_write_all(&ioc, post_body, body_len) < 0) ||
        br_sslio_flush(&ioc) < 0) {
        free(iobuf); free(raw); close(fd);
        return 0;
    }

    size_t total = 0;
    size_t max_raw = out_cap + 16380U;
    while (total < max_raw) {
        int rd = br_sslio_read(&ioc, raw + total, max_raw - total);
        if (rd <= 0) break;
        total += (size_t)rd;
    }
    close(fd);

    /* Follow 1-hop HTTP 301/302/307/308 Location redirect for live webpage scrapes */
    if (!post_body && total > 12 && strncmp(raw, "HTTP/1.1 30", 11) == 0) {
        raw[total] = '\0';
        char* loc = strcasestr(raw, "\r\nLocation:");
        char* hdr_end = strstr(raw, "\r\n\r\n");
        if (loc && (!hdr_end || loc < hdr_end)) {
            loc += 11;
            while (*loc == ' ' || *loc == '\t') loc++;
            if (strncmp(loc, "https://", 8) == 0) {
                char rurl[512];
                size_t ui = 0;
                const char* up = loc + 8;
                while (*up && *up != '\r' && *up != '\n' && ui + 1 < sizeof(rurl)) rurl[ui++] = *up++;
                rurl[ui] = '\0';
                char rhost[128] = {0}, rpath[384] = "/";
                const char* slash = strchr(rurl, '/');
                if (slash) {
                    size_t hlen = (size_t)(slash - rurl);
                    if (hlen < sizeof(rhost)) { memcpy(rhost, rurl, hlen); rhost[hlen] = '\0'; }
                    snprintf(rpath, sizeof(rpath), "%s", slash);
                } else {
                    snprintf(rhost, sizeof(rhost), "%s", rurl);
                }
                free(iobuf);
                free(raw);
                if (rhost[0]) {
                    return mgpu_https_request("GET", rhost, rpath, NULL, NULL, out_body, out_cap, timeout_ms);
                }
                return 0;
            }
        }
    }

    size_t blen = mgpu_extract_http_body(raw, total, out_body, out_cap);
    free(iobuf);
    free(raw);
    return blen;
}

static size_t mgpu_https_get(const char* host, const char* path,
                             char* out_body, size_t out_cap, int timeout_ms) {
    return mgpu_https_request("GET", host, path, NULL, NULL, out_body, out_cap, timeout_ms);
}

/* Load an API key only from the process environment or an explicit MGPU_ENV_FILE.
 * Never reads ~/.env or unrelated repository .env files. */
static int mgpu_load_api_key(const char* name, char* out, size_t cap) {
    out[0] = '\0';
    const char* ev = getenv(name);
    if (ev && ev[0]) {
        snprintf(out, cap, "%s", ev);
        return 1;
    }
    const char* env_file = getenv("MGPU_ENV_FILE");
    if (!env_file || !env_file[0]) return 0;
    FILE* f = fopen(env_file, "r");
    if (!f) return 0;
    size_t nlen = strlen(name);
    char line[512];
    while (fgets(line, sizeof(line), f)) {
        char* p = line;
        while (*p == ' ' || *p == '\t') p++;
        if (strncmp(p, "export ", 7) == 0) p += 7;
        if (strncmp(p, name, nlen) == 0 && p[nlen] == '=') {
            char* v = p + nlen + 1;
            size_t len = strlen(v);
            while (len > 0 && (v[len - 1] == '\n' || v[len - 1] == '\r' || v[len - 1] == ' ')) v[--len] = '\0';
            if (len >= 2 && ((v[0] == '"' && v[len - 1] == '"') || (v[0] == '\'' && v[len - 1] == '\''))) {
                v[len - 1] = '\0';
                v++;
            }
            if (v[0]) {
                snprintf(out, cap, "%s", v);
                fclose(f);
                return 1;
            }
        }
    }
    fclose(f);
    return 0;
}

/* ============================================================================
 * 3. Zero-Alloc C Query Distiller, JSON Unescaper & BM25 Passage Scorer
 * ============================================================================ */
static void mgpu_url_encode(const char* s, char* out, size_t cap) {
    static const char HEX[] = "0123456789ABCDEF";
    size_t o = 0;
    for (; *s && o + 4 < cap; ++s) {
        unsigned char c = (unsigned char)*s;
        if (isalnum(c) || c == '-' || c == '_' || c == '.') {
            out[o++] = (char)c;
        } else if (c == ' ') {
            out[o++] = '+';
        } else {
            out[o++] = '%';
            out[o++] = HEX[c >> 4];
            out[o++] = HEX[c & 15];
        }
    }
    out[o] = '\0';
}

static int mgpu_is_stopword(const char* w) {
    static const char* const STOPS[] = {
        "the","a","an","of","in","on","at","to","for","with","by","from","into",
        "who","what","where","when","which","whom","whose","why","how","many","much",
        "is","are","was","were","be","been","being","do","does","did","has","have","had",
        "that","this","these","those","there","their","they","them","its","his","her",
        "and","or","but","not","can","could","would","should","will","shall","may","might",
        "received","receive","awarded","won","given","named","called","known","following","most","likely",
        "current","currently","present","now","today","recent","recently",
        "explain","concise","sentences","bullet","points","answer","question","find","give",
        NULL
    };
    for (int i = 0; STOPS[i]; ++i) {
        if (strcasecmp(w, STOPS[i]) == 0) return 1;
    }
    return 0;
}

typedef struct {
    char word[40];
    int  weight;
} mgpu_qterm_t;

/* UTF-8 word-byte test: accepts ASCII alnum and UTF-8 letters while excluding UTF-8 General Punctuation
 * (`0xE2 0x80 0x80..0xBF`: en/em-dashes, curly quotes, ellipsis) and NBSP (`0xC2 0xA0`). */
static inline int mgpu_utf8_punct_len(const char* s, size_t rem) {
    unsigned char b0 = (unsigned char)s[0];
    if (rem >= 2 && b0 == 0xC2U && (unsigned char)s[1] == 0xA0U) return 2; /* NBSP */
    if (rem >= 3 && b0 == 0xE2U && (unsigned char)s[1] == 0x80U) {
        unsigned char b2 = (unsigned char)s[2];
        if (b2 >= 0x80U && b2 <= 0xBFU) return 3; /* en-dash, em-dash, curly quotes, bullets */
    }
    return 0;
}

static inline int mgpu_is_word_at(const char* s, size_t rem) {
    if (rem == 0) return 0;
    unsigned char c = (unsigned char)s[0];
    if (c < 0x80U) return isalnum(c) != 0;
    if (mgpu_utf8_punct_len(s, rem) > 0) return 0;
    return 1;
}

static inline int mgpu_is_word_byte(unsigned char c) {
    return isalnum(c) || (c >= 0x80U);
}

/* Rewind incomplete multi-byte UTF-8 tail so capped buffers never end mid-codepoint */
static inline int mgpu_trim_utf8_tail(char* buf, int len) {
    if (len <= 0) { buf[0] = '\0'; return 0; }
    int k = len - 1;
    int cont = 0;
    while (k >= 0 && (((unsigned char)buf[k] & 0xC0U) == 0x80U) && cont < 4) {
        k--;
        cont++;
    }
    if (k >= 0 && (unsigned char)buf[k] >= 0xC0U) {
        unsigned char lead = (unsigned char)buf[k];
        int need = (lead < 0xE0U) ? 2 : ((lead < 0xF0U) ? 3 : 4);
        if (len - k < need) {
            len = k;
        }
    }
    buf[len] = '\0';
    return len;
}

static int mgpu_distill_query(const char* raw_q,
                              char* full_kw, size_t full_cap,
                              char* core_kw, size_t core_cap,
                              mgpu_qterm_t* terms, int max_terms) {
    full_kw[0] = '\0';
    core_kw[0] = '\0';
    size_t foff = 0, coff = 0;
    int nterms = 0;
    int core_words = 0;
    int core_has_entity = 0;
    int entity_locked = 0;

    /* Stop before multiple-choice block (`Choices:` or `\nA)` / `\n(A)`) if present */
    const char* qend = strstr(raw_q, "\nChoices:");
    if (!qend) qend = strstr(raw_q, "\nA)");
    if (!qend) qend = strstr(raw_q, "\n(A)");
    size_t qmax = qend ? (size_t)(qend - raw_q) : strlen(raw_q);

    /* Detect if input is already a short atomic tool query (<= 4 words, no `?`) so names like
     * "The Who drummer" or "most top ten hits" do not have critical tokens stripped as stopwords */
    int raw_word_est = 0, has_qmark = 0;
    for (size_t k = 0; k < qmax; ++k) {
        if (raw_q[k] == '?') has_qmark = 1;
        if ((k == 0 || isspace((unsigned char)raw_q[k - 1])) && !isspace((unsigned char)raw_q[k])) raw_word_est++;
    }
    int is_short_atomic = (!has_qmark && raw_word_est <= 4);

    size_t i = 0;
    int raw_tok_idx = 0;
    while (i < qmax) {
        while (i < qmax) {
            int plen = mgpu_utf8_punct_len(raw_q + i, qmax - i);
            if (plen > 0) { i += (size_t)plen; continue; }
            if (!mgpu_is_word_at(raw_q + i, qmax - i)) { i++; continue; }
            break;
        }
        if (i >= qmax) break;
        char tok[48];
        int ti = 0;
        int has_upper = 0, has_digit = 0;
        while (i < qmax && ti < 38) {
            int plen = mgpu_utf8_punct_len(raw_q + i, qmax - i);
            if (plen > 0) break;
            unsigned char c = (unsigned char)raw_q[i];
            if (mgpu_is_word_at(raw_q + i, qmax - i)) {
                if (c < 0x80U && isupper(c)) has_upper = 1;
                if (c < 0x80U && isdigit(c)) has_digit = 1;
                /* Recognize Latin-1 UTF-8 uppercase lead (`0xC3 0x80..0x9E`: É, Ö, Ü, Å, Ç) */
                if (c == 0xC3U && (i + 1 < qmax)) {
                    unsigned char c2 = (unsigned char)raw_q[i + 1];
                    if (c2 >= 0x80U && c2 <= 0x9EU) has_upper = 1;
                }
                tok[ti++] = (char)c;
                i++;
            } else if ((c == '-' || c == '&' || c == '\'' || c == '.') &&
                       (i + 1 < qmax) && mgpu_is_word_at(raw_q + i + 1, qmax - (i + 1))) {
                tok[ti++] = (char)c;
                i++;
            } else {
                break;
            }
        }
        ti = mgpu_trim_utf8_tail(tok, ti);
        raw_tok_idx++;
        if (ti < 2 && !has_digit) continue;
        if (is_short_atomic) {
            if (strcasecmp(tok, "a") == 0 || strcasecmp(tok, "an") == 0 ||
                (raw_tok_idx == 1 && strcasecmp(tok, "the") == 0 && raw_word_est >= 3)) {
                continue;
            }
        } else if (mgpu_is_stopword(tok)) {
            continue;
        }

        int w = 1;
        if (has_digit) w = 9;       /* Years & numbers (2018, 2010, 1977) are high-precision BM25 needles */
        else if (has_upper) w = 3;  /* Proper nouns / acronyms (Jürgen, Émile, Citibank, S&P) */
        else if (ti >= 7) w = 2;

        if (nterms < max_terms) {
            snprintf(terms[nterms].word, sizeof(terms[nterms].word), "%s", tok);
            mgpu_trim_utf8_tail(terms[nterms].word, (int)strlen(terms[nterms].word));
            terms[nterms].weight = w;
            nterms++;
        }
        /* Cap MediaWiki boolean-AND query string at 6 content terms to avoid multi-hop query-stuffing 0-hit failure */
        if (foff + (size_t)ti + 2 < full_cap && nterms <= 6) {
            foff += (size_t)snprintf(full_kw + foff, full_cap - foff, "%s%s", (foff ? " " : ""), tok);
        }
        /* Build contiguous proper-noun entity anchor (`core_kw`, max 4 terms), preserving entity numbers ("Apollo 11", "iPhone 16")
         * and skipping leading lowercase relation nouns ("president United States" -> "United States") when an entity follows. */
        if (!entity_locked && core_words < 4 && coff + (size_t)ti + 2 < core_cap) {
            if (has_upper) {
                if (!core_has_entity && core_words > 0) {
                    /* Replace leading lowercase relation prefix with the actual capitalized entity span! */
                    core_kw[0] = '\0';
                    coff = 0;
                    core_words = 0;
                }
                coff += (size_t)snprintf(core_kw + coff, core_cap - coff, "%s%s", (coff ? " " : ""), tok);
                core_words++;
                core_has_entity = 1;
            } else if (has_digit && core_has_entity && strlen(tok) <= 3) {
                /* Keep short model/mission numbers attached to proper nouns ("Apollo 11", "World War 2", "iPhone 16") */
                coff += (size_t)snprintf(core_kw + coff, core_cap - coff, " %s", tok);
                core_words++;
                entity_locked = 1;
            } else if (core_has_entity) {
                /* Lowercase word or 4-digit year after proper noun locks the entity anchor */
                entity_locked = 1;
            } else if (core_words < 2) {
                coff += (size_t)snprintf(core_kw + coff, core_cap - coff, "%s%s", (coff ? " " : ""), tok);
                core_words++;
            }
        }
    }

    if (full_kw[0] == '\0') {
        snprintf(full_kw, full_cap, "%.*s", (int)(qmax < 80 ? qmax : 80), raw_q);
    }
    if (core_kw[0] == '\0') {
        snprintf(core_kw, core_cap, "%s", full_kw);
    }
    return nterms;
}

/* Decode JSON string value starting right after opening `"` (preserves `<` and `>` for math/code) */
static const char* mgpu_decode_json_str(const char* p, char* out, size_t cap) {
    size_t o = 0;
    while (*p && *p != '"') {
        char c = *p++;
        if (c == '\\' && *p) {
            char esc = *p++;
            if (esc == 'n') c = '\n';
            else if (esc == 'r') continue;
            else if (esc == 't') c = ' ';
            else if (esc == '"' || esc == '\\' || esc == '/') c = esc;
            else if (esc == 'u' && isxdigit((unsigned char)p[0]) && isxdigit((unsigned char)p[1]) &&
                     isxdigit((unsigned char)p[2]) && isxdigit((unsigned char)p[3])) {
                char h[5] = { p[0], p[1], p[2], p[3], 0 };
                unsigned int cp = (unsigned int)strtoul(h, NULL, 16);
                p += 4;
                if (cp < 0x80U) {
                    c = (char)cp;
                } else if (cp < 0x800U && o + 3 < cap) {
                    out[o++] = (char)(0xC0U | (cp >> 6));
                    out[o++] = (char)(0x80U | (cp & 0x3FU));
                    continue;
                } else if (o + 4 < cap) {
                    out[o++] = (char)(0xE0U | (cp >> 12));
                    out[o++] = (char)(0x80U | ((cp >> 6) & 0x3FU));
                    out[o++] = (char)(0x80U | (cp & 0x3FU));
                    continue;
                } else {
                    continue;
                }
            } else {
                c = esc;
            }
        }
        if (o + 1 < cap) out[o++] = c;
    }
    out[o] = '\0';
    return (*p == '"') ? (p + 1) : p;
}

static void mgpu_strip_html_inplace(char* s) {
    char* r = s;
    char* w = s;
    int in_tag = 0;
    while (*r) {
        if (*r == '<') { in_tag = 1; r++; continue; }
        if (*r == '>' && in_tag) { in_tag = 0; r++; continue; }
        if (!in_tag) {
            if (strncmp(r, "&quot;", 6) == 0) { *w++ = '"'; r += 6; }
            else if (strncmp(r, "&amp;", 5) == 0) { *w++ = '&'; r += 5; }
            else if (strncmp(r, "&#039;", 6) == 0) { *w++ = '\''; r += 6; }
            else { *w++ = *r++; }
        } else {
            r++;
        }
    }
    *w = '\0';
}

static int mgpu_ci_contains(const char* hay, size_t hlen, const char* needle) {
    size_t nlen = strlen(needle);
    if (nlen == 0 || nlen > hlen) return 0;
    for (size_t i = 0; i + nlen <= hlen; ++i) {
        if (strncasecmp(hay + i, needle, nlen) == 0) {
            int left_ok  = (i == 0) || !isalnum((unsigned char)hay[i - 1]);
            int right_ok = (i + nlen == hlen) || !isalnum((unsigned char)hay[i + nlen]);
            if (left_ok && right_ok) return 1;
        }
    }
    return 0;
}

/* Extract exact pinpointed lines matching non-title discriminator terms + top 2 700-char BM25 windows.
 * In C (<15 us), scanning `\n`-delimited lines for terms NOT in `article_title` (e.g. `2010` inside
 * `IEEE Frank Rosenblatt Award`) surfaces `2010: Michio Sugeno` directly ahead of 20-row tables. */
static void mgpu_best_windows(const char* article_title,
                              const char* text,
                              const mgpu_qterm_t* terms, int nterms,
                              char* out, size_t cap) {
    size_t tlen = strlen(text);
    if (tlen <= 900) {
        snprintf(out, cap, "%s", text);
        return;
    }

    size_t title_len = article_title ? strlen(article_title) : 0;
    int term_pts[16];
    int has_non_title = 0;
    for (int t = 0; t < nterms && t < 16; ++t) {
        int in_title = (title_len > 0) ? mgpu_ci_contains(article_title, title_len, terms[t].word) : 0;
        if (!in_title) has_non_title = 1;
        term_pts[t] = in_title ? (terms[t].weight * 2) : (terms[t].weight * 18);
    }

    size_t off = 0;

    /* Pass 1: Line-level C discriminator pinpointer (top 3 matching lines <= 260 chars) */
    if (has_non_title) {
        const char* best_l[3] = { NULL, NULL, NULL };
        size_t      best_llen[3] = { 0, 0, 0 };
        int         best_lsc[3] = { 0, 0, 0 };

        const char* cur = text;
        while (*cur) {
            const char* nl = strchr(cur, '\n');
            size_t llen = nl ? (size_t)(nl - cur) : strlen(cur);
            if (llen >= 6 && llen <= 320) {
                int lsc = 0;
                int non_title_hits = 0;
                for (int t = 0; t < nterms && t < 16; ++t) {
                    int in_title = (title_len > 0) ? mgpu_ci_contains(article_title, title_len, terms[t].word) : 0;
                    if (mgpu_ci_contains(cur, llen, terms[t].word)) {
                        lsc += term_pts[t];
                        if (!in_title) non_title_hits++;
                    }
                }
                if (non_title_hits > 0 && lsc > best_lsc[2]) {
                    if (lsc > best_lsc[0]) {
                        best_l[2] = best_l[1]; best_llen[2] = best_llen[1]; best_lsc[2] = best_lsc[1];
                        best_l[1] = best_l[0]; best_llen[1] = best_llen[0]; best_lsc[1] = best_lsc[0];
                        best_l[0] = cur;       best_llen[0] = llen;         best_lsc[0] = lsc;
                    } else if (lsc > best_lsc[1]) {
                        best_l[2] = best_l[1]; best_llen[2] = best_llen[1]; best_lsc[2] = best_lsc[1];
                        best_l[1] = cur;       best_llen[1] = llen;         best_lsc[1] = lsc;
                    } else {
                        best_l[2] = cur;       best_llen[2] = llen;         best_lsc[2] = lsc;
                    }
                }
            }
            cur = nl ? (nl + 1) : (cur + llen);
        }

        if (best_l[0] != NULL) {
            off += (size_t)snprintf(out + off, cap - off, "Exact Matching Lines:\n");
            for (int k = 0; k < 3 && best_l[k] && off + best_llen[k] + 8 < cap; ++k) {
                off += (size_t)snprintf(out + off, cap - off, "- %.*s\n", (int)best_llen[k], best_l[k]);
            }
            off += (size_t)snprintf(out + off, cap - off, "Context:\n");
        }
    }

    const size_t WIN = 620;
    const size_t STEP = 140;
    int best1_score = -1, best2_score = -1;
    size_t best1_pos = 0, best2_pos = 0;

    for (size_t pos = 0; pos < tlen; pos += STEP) {
        size_t wlen = (pos + WIN < tlen) ? WIN : (tlen - pos);
        int score = (pos == 0) ? 3 : 0;
        for (int t = 0; t < nterms && t < 16; ++t) {
            if (mgpu_ci_contains(text + pos, wlen, terms[t].word)) {
                score += term_pts[t];
            }
        }
        if (score > best1_score) {
            if (pos > best1_pos + WIN || best1_pos > pos + WIN) {
                best2_score = best1_score;
                best2_pos   = best1_pos;
            }
            best1_score = score;
            best1_pos   = pos;
        } else if (score > best2_score && (pos > best1_pos + WIN || best1_pos > pos + WIN)) {
            best2_score = score;
            best2_pos   = pos;
        }
    }

    if (off + 64 < cap) {
        size_t len1 = (best1_pos + WIN < tlen) ? WIN : (tlen - best1_pos);
        off += (size_t)snprintf(out + off, cap - off, "%.*s", (int)len1, text + best1_pos);
        if (best2_score > 3 && off + 20 < cap) {
            size_t len2 = (best2_pos + WIN < tlen) ? WIN : (tlen - best2_pos);
            snprintf(out + off, cap - off, "\n[...] %.*s", (int)len2, text + best2_pos);
        }
    }
}

typedef struct {
    char         query_enc[384];
    char         fallback_enc[384];
    mgpu_qterm_t terms[16];
    int          nterms;
    char         cited_url[384];
    char         result[5200];
} mgpu_wiki_job_t;

typedef struct {
    char         raw_query[384];
    char         query_enc[384];
    mgpu_qterm_t terms[16];
    int          nterms;
    int          allow_hosted_api; /* 0 = Phone-Direct Keyless C only (NO Firecrawl/Serper!), 1 = Allow Firecrawl/Serper */
    char         result[2800];
} mgpu_ddg_job_t;

static void mgpu_json_escape(const char* s, char* out, size_t cap);

/* Pure-C HTML-to-Plaintext extractor (<40 us): strips <script>/<style>/<svg> blocks,
 * converts block tags (<p>, <br>, <li>, <tr>, <h1..6>) to newlines, strips all tags & entities */
static size_t mgpu_html_to_text(const char* html, size_t hlen, char* out, size_t cap) {
    size_t o = 0;
    size_t i = 0;
    int last_space = 1;
    int last_nl = 1;

    while (i < hlen && o + 4 < cap) {
        if (html[i] == '<') {
            if (i + 7 < hlen && strncasecmp(html + i, "<script", 7) == 0) {
                const char* end = strcasestr(html + i + 7, "</script>");
                i = end ? (size_t)((end - html) + 9) : hlen;
                continue;
            }
            if (i + 6 < hlen && strncasecmp(html + i, "<style", 6) == 0) {
                const char* end = strcasestr(html + i + 6, "</style>");
                i = end ? (size_t)((end - html) + 8) : hlen;
                continue;
            }
            if (i + 4 < hlen && strncasecmp(html + i, "<svg", 4) == 0) {
                const char* end = strcasestr(html + i + 4, "</svg>");
                i = end ? (size_t)((end - html) + 6) : hlen;
                continue;
            }
            /* Emit newline on block boundaries so line-level BM25 pinpointer works cleanly */
            if (i + 3 < hlen && (strncasecmp(html + i, "<p", 2) == 0 ||
                                 strncasecmp(html + i, "<br", 3) == 0 ||
                                 strncasecmp(html + i, "<li", 3) == 0 ||
                                 strncasecmp(html + i, "<tr", 3) == 0 ||
                                 strncasecmp(html + i, "<h1", 3) == 0 ||
                                 strncasecmp(html + i, "<h2", 3) == 0 ||
                                 strncasecmp(html + i, "<h3", 3) == 0 ||
                                 strncasecmp(html + i, "</p", 3) == 0 ||
                                 strncasecmp(html + i, "</d", 3) == 0)) {
                if (!last_nl) { out[o++] = '\n'; last_nl = 1; last_space = 1; }
            }
            while (i < hlen && html[i] != '>') i++;
            if (i < hlen) i++;
            continue;
        }

        unsigned char c = (unsigned char)html[i];
        if (c == '&') {
            if (strncasecmp(html + i, "&nbsp;", 6) == 0) { c = ' '; i += 6; }
            else if (strncasecmp(html + i, "&amp;", 5) == 0) { c = '&'; i += 5; }
            else if (strncasecmp(html + i, "&quot;", 6) == 0) { c = '"'; i += 6; }
            else if (strncasecmp(html + i, "&#39;", 5) == 0 || strncasecmp(html + i, "&#039;", 6) == 0) {
                c = '\''; i += (html[i + 2] == '0' ? 6 : 5);
            }
            else if (strncasecmp(html + i, "&ndash;", 7) == 0 || strncasecmp(html + i, "&mdash;", 7) == 0) {
                c = '-'; i += 7;
            }
            else { i++; }
        } else {
            i++;
        }

        if (c == '\n' || c == '\r') {
            if (!last_nl) { out[o++] = '\n'; last_nl = 1; last_space = 1; }
        } else if (c == ' ' || c == '\t') {
            if (!last_space) { out[o++] = ' '; last_space = 1; }
        } else if (c >= 0x20U) {
            out[o++] = (char)c;
            last_space = 0;
            last_nl = 0;
        }
    }
    out[o] = '\0';
    return o;
}

/* Directly scrape any live `https://...` webpage on the open Internet in C + BM25 pinpoint */
static int mgpu_scrape_url_c(const char* url,
                             const mgpu_qterm_t* terms, int nterms,
                             char* out, size_t cap) {
    out[0] = '\0';
    if (strncmp(url, "https://", 8) != 0) return 0;
    const char* p = url + 8;
    char host[128] = {0};
    char path[512] = "/";
    const char* slash = strchr(p, '/');
    if (slash) {
        size_t hlen = (size_t)(slash - p);
        if (hlen == 0 || hlen >= sizeof(host)) return 0;
        memcpy(host, p, hlen);
        host[hlen] = '\0';
        snprintf(path, sizeof(path), "%s", slash);
    } else {
        snprintf(host, sizeof(host), "%s", p);
    }
    /* Skip binary PDFs or Wikipedia (already covered by dedicated Wiki thread) */
    if (strcasestr(host, "wikipedia.org") || strcasestr(path, ".pdf")) return 0;

    char* html = (char*)malloc(196608U);
    char* text = (char*)malloc(131072U);
    if (!html || !text) { free(html); free(text); return 0; }

    size_t hlen = mgpu_https_request("GET", host, path, NULL, NULL, html, 196608U, 2400);
    int ok = 0;
    if (hlen > 120) {
        size_t tlen = mgpu_html_to_text(html, hlen, text, 131072U);
        if (tlen > 80) {
            char win[1100];
            mgpu_best_windows(host, text, terms, nterms, win, sizeof(win));
            snprintf(out, cap, "[Live Web Page: %s]\n%s\n\n", url, win);
            ok = 1;
        }
    }
    free(html);
    free(text);
    return ok;
}

/* Pure-C Wikitext-to-Plaintext cleaner (<35 us): preserves Infoboxes (`appointed_by = ...`),
 * Wikitables (`| 2018 || Annick Bricaud`), and `<ref>` citation quotes (`€120,000`) that MediaWiki
 * `prop=extracts` deletes, while collapsing `[[Target|Label]]` -> `Label` and stripping markup.
 * Also optionally captures the first external `https://...` citation URL for direct phone scraping! */
__attribute__((unused))
static size_t mgpu_wikitext_to_text(const char* wt, char* out, size_t cap,
                                    char* ext_url_out, size_t url_cap) {
    if (ext_url_out && url_cap > 0) ext_url_out[0] = '\0';
    size_t o = 0;
    const char* p = wt;
    int last_sp = 1;
    int last_nl = 1;

    while (*p && o + 4 < cap) {
        /* Capture first cited external `https://` news/journal URL (skipping wikimedia/archive boilerplate) */
        if (ext_url_out && url_cap > 8 && ext_url_out[0] == '\0' && strncmp(p, "https://", 8) == 0) {
            char u[384];
            size_t ui = 0;
            while (p[ui] && !isspace((unsigned char)p[ui]) && p[ui] != '|' && p[ui] != ']' &&
                   p[ui] != '}' && p[ui] != '<' && p[ui] != '"' && ui + 1 < sizeof(u)) {
                u[ui] = p[ui];
                ui++;
            }
            u[ui] = '\0';
            if (ui > 14 && !strcasestr(u, "wikipedia.org") && !strcasestr(u, "wikimedia.org") &&
                !strcasestr(u, "wikidata.org") && !strcasestr(u, "web.archive.org") &&
                !strcasestr(u, ".pdf") && !strcasestr(u, ".svg") && !strcasestr(u, ".jpg")) {
                snprintf(ext_url_out, url_cap, "%s", u);
            }
        }

        /* Skip HTML comments `<!-- ... -->` */
        if (strncmp(p, "<!--", 4) == 0) {
            const char* end = strstr(p + 4, "-->");
            p = end ? (end + 3) : (p + strlen(p));
            continue;
        }
        /* Normalize MediaWiki date templates (`{{start date and age|1812|6|16}}`, `{{birth-date|...}}`, `{{release date|...}}`) -> `1812-06-16`
         * while preserving textual/named dates (`{{birth date|June 16, 1812}}`) instead of silently dropping them! */
        if (p[0] == '{' && p[1] == '{' &&
            (strncasecmp(p + 2, "start date", 10) == 0 ||
             strncasecmp(p + 2, "birth date", 10) == 0 ||
             strncasecmp(p + 2, "birth-date", 10) == 0 ||
             strncasecmp(p + 2, "death date", 10) == 0 ||
             strncasecmp(p + 2, "death-date", 10) == 0 ||
             strncasecmp(p + 2, "release date", 12) == 0 ||
             strncasecmp(p + 2, "film date", 9) == 0 ||
             strncasecmp(p + 2, "end date", 8) == 0)) {
            int nums[3] = {0, 0, 0};
            int nn = 0;
            int depth = 1;
            char raw_inner[96] = {0};
            size_t ri = 0;
            int past_name = 0;
            p += 2;
            while (*p && depth > 0) {
                if (p[0] == '{' && p[1] == '{') { depth++; p += 2; continue; }
                if (p[0] == '}' && p[1] == '}') { depth--; p += 2; continue; }
                if (*p == '|' && depth == 1) {
                    past_name = 1;
                    if (ri > 0 && raw_inner[ri - 1] != ' ' && ri + 2 < sizeof(raw_inner)) raw_inner[ri++] = ' ';
                    p++;
                    while (*p == ' ') p++;
                    /* Skip `df=y` / `mf=yes` flags */
                    if ((strncasecmp(p, "df=", 3) == 0 || strncasecmp(p, "mf=", 3) == 0)) {
                        while (*p && *p != '|' && !(p[0] == '}' && p[1] == '}')) p++;
                        continue;
                    }
                    /* Support `year=1812` / `month=6` / `day=16` named params */
                    if (strncasecmp(p, "year=", 5) == 0 && isdigit((unsigned char)p[5])) p += 5;
                    else if (strncasecmp(p, "month=", 6) == 0 && isdigit((unsigned char)p[6])) p += 6;
                    else if (strncasecmp(p, "day=", 4) == 0 && isdigit((unsigned char)p[4])) p += 4;
                    if (isdigit((unsigned char)*p) && nn < 3) {
                        int v = 0;
                        const char* qd = p;
                        while (isdigit((unsigned char)*qd)) {
                            if (ri + 2 < sizeof(raw_inner)) raw_inner[ri++] = *qd;
                            v = v * 10 + (*qd - '0');
                            qd++;
                        }
                        if (*qd == '|' || *qd == '}' || *qd == ' ') {
                            nums[nn++] = v;
                            p = qd;
                            continue;
                        }
                    }
                    continue;
                }
                if (past_name && ri + 2 < sizeof(raw_inner)) {
                    raw_inner[ri++] = *p;
                }
                p++;
            }
            raw_inner[ri] = '\0';
            if (nn >= 3 && nums[0] >= 1000 && nums[1] >= 1 && nums[1] <= 12 && nums[2] >= 1 && nums[2] <= 31 && o + 14 < cap) {
                o += (size_t)snprintf(out + o, cap - o, "%04d-%02d-%02d", nums[0], nums[1], nums[2]);
                last_sp = 0; last_nl = 0;
            } else if (nn >= 1 && nums[0] >= 1000 && o + 8 < cap) {
                o += (size_t)snprintf(out + o, cap - o, "%d", nums[0]);
                last_sp = 0; last_nl = 0;
            } else if (raw_inner[0] && o + strlen(raw_inner) + 2 < cap) {
                o += (size_t)snprintf(out + o, cap - o, "%s", raw_inner);
                last_sp = 0; last_nl = 0;
            }
            continue;
        }
        /* Skip `{{cite ...}}` / `{{Citation ...}}` URL boilerplate while keeping `<ref>` prose facts! */
        if (p[0] == '{' && p[1] == '{' &&
            (strncasecmp(p + 2, "cite ", 5) == 0 ||
             strncasecmp(p + 2, "citation", 8) == 0 ||
             strncasecmp(p + 2, "short description", 17) == 0 ||
             strncasecmp(p + 2, "use dmy", 7) == 0 ||
             strncasecmp(p + 2, "use mdy", 7) == 0)) {
            int depth = 1;
            p += 2;
            while (*p && depth > 0) {
                if (p[0] == '{' && p[1] == '{') { depth++; p += 2; }
                else if (p[0] == '}' && p[1] == '}') { depth--; p += 2; }
                else p++;
            }
            continue;
        }
        /* Skip `[[File:...]]` / `[[Image:...]]` / `[[Category:...]]` */
        if (p[0] == '[' && p[1] == '[' &&
            (strncasecmp(p + 2, "File:", 5) == 0 ||
             strncasecmp(p + 2, "Image:", 6) == 0 ||
             strncasecmp(p + 2, "Category:", 9) == 0)) {
            int depth = 1;
            p += 2;
            while (*p && depth > 0) {
                if (p[0] == '[' && p[1] == '[') { depth++; p += 2; }
                else if (p[0] == ']' && p[1] == ']') { depth--; p += 2; }
                else p++;
            }
            continue;
        }
        /* Convert `[[Target|Label]]` -> `Label` and `[[Target]]` -> `Target` */
        if (p[0] == '[' && p[1] == '[') {
            p += 2;
            const char* close = strstr(p, "]]");
            if (close && (close - p) < 160) {
                const char* bar = memchr(p, '|', (size_t)(close - p));
                const char* disp = bar ? (bar + 1) : p;
                while (disp < close && o + 2 < cap) {
                    out[o++] = *disp++;
                }
                last_sp = 0; last_nl = 0;
                p = close + 2;
                continue;
            }
        }
        /* Strip bold/italic `'''` / `''` */
        if (p[0] == '\'' && p[1] == '\'') {
            while (*p == '\'') p++;
            continue;
        }
        /* Strip `<ref ...>` / `</ref>` / `<br>` tags while KEEPING the text inside `<ref>...</ref>`! */
        if (*p == '<') {
            if (strncasecmp(p, "<br", 3) == 0) {
                if (!last_nl) { out[o++] = ' '; last_sp = 1; }
            }
            const char* gt = strchr(p, '>');
            if (gt && (gt - p) < 180) { p = gt + 1; continue; }
        }
        /* Convert wikitable cell separators `||` or `{{` / `}}` into clean spaces */
        if ((p[0] == '|' && p[1] == '|') || (p[0] == '{' && p[1] == '{') || (p[0] == '}' && p[1] == '}')) {
            if (!last_sp) { out[o++] = ' '; last_sp = 1; }
            p += 2;
            continue;
        }
        if (*p == '|') {
            if (!last_sp) { out[o++] = ' '; last_sp = 1; }
            p++;
            continue;
        }

        unsigned char c = (unsigned char)*p++;
        if (c == '&') {
            if (strncasecmp(p - 1, "&nbsp;", 6) == 0) { c = ' '; p += 5; }
            else if (strncasecmp(p - 1, "&amp;", 5) == 0) { c = '&'; p += 4; }
            else if (strncasecmp(p - 1, "&ndash;", 7) == 0 || strncasecmp(p - 1, "&mdash;", 7) == 0) { c = '-'; p += 6; }
        }
        if (c == '\n' || c == '\r') {
            if (!last_nl) { out[o++] = '\n'; last_nl = 1; last_sp = 1; }
        } else if (c == ' ' || c == '\t') {
            if (!last_sp) { out[o++] = ' '; last_sp = 1; }
        } else if (c >= 0x20U) {
            out[o++] = (char)c;
            last_sp = 0;
            last_nl = 0;
        }
    }
    out[o] = '\0';
    return o;
}

/* Extract clean `| key = value` structured facts from Section-0 Wikipedia Infobox (<25 us, domain-agnostic) */
static void mgpu_extract_infobox_facts(const char* rv_wt, char* out, size_t cap) {
    out[0] = '\0';
    const char* ib = strcasestr(rv_wt, "{{Infobox");
    if (!ib) return;
    size_t off = 0;
    const char* p = strchr(ib, '\n');
    int lines_kept = 0;
    while (p && *p && lines_kept < 14 && off + 80 < cap) {
        p++;
        while (*p == ' ' || *p == '\t') p++;
        if (p[0] == '}' && p[1] == '}') break;
        const char* nl = strchr(p, '\n');
        size_t llen = nl ? (size_t)(nl - p) : strlen(p);
        if (*p == '|' && llen > 4 && llen < 320) {
            const char* eq = memchr(p + 1, '=', llen - 1);
            if (eq) {
                char kbuf[48] = {0};
                size_t klen = (size_t)(eq - (p + 1));
                if (klen > 0 && klen < sizeof(kbuf)) {
                    size_t ki = 0;
                    for (size_t j = 0; j < klen; ++j) {
                        char c = p[1 + j];
                        if (isalnum((unsigned char)c) || c == '_') kbuf[ki++] = c;
                    }
                    kbuf[ki] = '\0';
                    /* Skip purely visual styling/image keys (`image`, `caption`, `alt`, `width`, `logo`, `flag`, `map`) */
                    if (ki >= 2 &&
                        !strcasestr(kbuf, "image") && !strcasestr(kbuf, "caption") &&
                        !strcasestr(kbuf, "size") && !strcasestr(kbuf, "width") &&
                        !strcasestr(kbuf, "alt") && !strcasestr(kbuf, "logo") &&
                        !strcasestr(kbuf, "seal") && !strcasestr(kbuf, "coat") &&
                        !strcasestr(kbuf, "flag") && !strcasestr(kbuf, "map") &&
                        !strcasestr(kbuf, "signature") && !strcasestr(kbuf, "module")) {
                        char raw_v[320] = {0}, clean_v[240] = {0};
                        size_t vlen = llen - (size_t)(eq - p + 1);
                        if (vlen >= sizeof(raw_v)) vlen = sizeof(raw_v) - 1;
                        memcpy(raw_v, eq + 1, vlen);
                        raw_v[vlen] = '\0';
                        mgpu_wikitext_to_text(raw_v, clean_v, sizeof(clean_v), NULL, 0);
                        char* cv = clean_v;
                        while (*cv == ' ' || *cv == '\n') cv++;
                        for (char* c = cv; *c; ++c) { if (*c == '\n') *c = ' '; }
                        if (strlen(cv) >= 2 && cv[0] != '{' && cv[0] != '<') {
                            off += (size_t)snprintf(out + off, cap - off, "%s%s: %.*s",
                                                    (off ? " | " : "Infobox: "), kbuf, 96, cv);
                            lines_kept++;
                        }
                    }
                }
            }
        }
        p = nl;
    }
}

static int mgpu_wiki_search_once(const char* q_enc,
                                 const mgpu_qterm_t* terms, int nterms,
                                 char* out, size_t cap,
                                 char* cited_url_out, size_t cited_url_cap) {
    out[0] = '\0';
    if (cited_url_out && cited_url_cap > 0) cited_url_out[0] = '\0';
    const size_t JSON_CAP = 262144U;
    char* json = (char*)malloc(JSON_CAP);
    if (!json) return 0;

    /* Single-RTT MediaWiki query with `exchars=65000&exlimit=1` so >245 KB articles (e.g. United States,
     * India, World War II) never overflow `JSON_CAP` and slice `"search":[...]` off the JSON tail! */
    char path[960];
    snprintf(path, sizeof(path),
             "/w/api.php?action=query&list=search&srsearch=%s&srlimit=5&srprop=snippet&srinfo=suggestion"
             "&generator=search&gsrsearch=%s&gsrlimit=1&prop=extracts|revisions&exchars=65000&exlimit=1&explaintext=1&rvprop=content&rvsection=0&redirects=1&format=json",
             q_enc, q_enc);

    size_t jlen = mgpu_https_get("en.wikipedia.org", path, json, JSON_CAP, 3500);
    if (jlen == 0) { free(json); return 0; }

    /* Automatic MediaWiki CirrusSearch typo-suggestion retry when 0 hits come back (preserving revisions/infobox!) */
    if (strstr(json, "\"search\":[]") != NULL) {
        const char* sg = strstr(json, "\"suggestion\":\"");
        if (sg) {
            char sugg_raw[192] = {0}, sugg_enc[384] = {0};
            mgpu_decode_json_str(sg + 14, sugg_raw, sizeof(sugg_raw));
            if (sugg_raw[0]) {
                mgpu_url_encode(sugg_raw, sugg_enc, sizeof(sugg_enc));
                snprintf(path, sizeof(path),
                         "/w/api.php?action=query&list=search&srsearch=%s&srlimit=5&srprop=snippet"
                         "&generator=search&gsrsearch=%s&gsrlimit=1&prop=extracts|revisions&exchars=65000&exlimit=1&explaintext=1&rvprop=content&rvsection=0&redirects=1&format=json",
                         sugg_enc, sugg_enc);
                jlen = mgpu_https_get("en.wikipedia.org", path, json, JSON_CAP, 3500);
                if (jlen == 0) { free(json); return 0; }
            }
        }
    }

    char titles[5][128];
    char snips[5][460];
    int nhits = 0;

    const char* p = strstr(json, "\"search\":[");
    if (p) {
        while (nhits < 5) {
            const char* tk = strstr(p, "\"title\":\"");
            if (!tk) break;
            tk += 9;
            p = mgpu_decode_json_str(tk, titles[nhits], sizeof(titles[nhits]));
            const char* sk = strstr(p, "\"snippet\":\"");
            if (sk) {
                sk += 11;
                p = mgpu_decode_json_str(sk, snips[nhits], sizeof(snips[nhits]));
                mgpu_strip_html_inplace(snips[nhits]);
            } else {
                snips[nhits][0] = '\0';
            }
            nhits++;
        }
    }

    if (nhits == 0) { free(json); return 0; }

    size_t off = 0;
    char passage[1450];
    char infobox[480];
    passage[0] = '\0';
    infobox[0] = '\0';

    const char* rvk = strstr(json, "\"*\":\"");
    if (!rvk) rvk = strstr(json, "\"content\":\"");
    if (rvk) {
        const char* rv_start = (*rvk == '"' && rvk[1] == '*') ? (rvk + 5) : (rvk + 11);
        char* rv_txt = (char*)malloc(65536U);
        if (rv_txt) {
            mgpu_decode_json_str(rv_start, rv_txt, 65536U);
            if (cited_url_out && cited_url_cap > 8) {
                char dummy_clean[4096];
                mgpu_wikitext_to_text(rv_txt, dummy_clean, sizeof(dummy_clean), cited_url_out, cited_url_cap);
            }
            mgpu_extract_infobox_facts(rv_txt, infobox, sizeof(infobox));
            free(rv_txt);
        }
    }

    const char* ek = strstr(json, "\"extract\":\"");
    if (ek) {
        char* full_txt = (char*)malloc(196608U);
        if (full_txt) {
            mgpu_decode_json_str(ek + 11, full_txt, 196608U);
            mgpu_best_windows(titles[0], full_txt, terms, nterms, passage, sizeof(passage));
            free(full_txt);
        }
    }

    if (passage[0] != '\0' || infobox[0] != '\0') {
        off += (size_t)snprintf(out + off, cap - off, "[Wikipedia: %s]\n", titles[0]);
        if (infobox[0] != '\0') {
            off += (size_t)snprintf(out + off, cap - off, "%s\n", infobox);
        }
        if (snips[0][0] != '\0') {
            off += (size_t)snprintf(out + off, cap - off, "Snippet: %s\n", snips[0]);
        }
        if (passage[0] != '\0') {
            off += (size_t)snprintf(out + off, cap - off, "%s\n\n", passage);
        } else {
            off += (size_t)snprintf(out + off, cap - off, "\n");
        }
    } else if (snips[0][0] != '\0') {
        off += (size_t)snprintf(out + off, cap - off,
                                "[Wikipedia: %s] %s\n\n", titles[0], snips[0]);
    }

    /* Also fetch clean untruncated plaintext for Hit #2 when available (~300 ms warm DNS)
     * so disambiguation pairs like Lesley University (#1) + Radcliffe College (#2) both get read! */
    if (nhits >= 2 && off + 550 < cap) {
        char t2_enc[256];
        mgpu_url_encode(titles[1], t2_enc, sizeof(t2_enc));
        snprintf(path, sizeof(path),
                 "/w/api.php?action=query&prop=extracts|revisions&exchars=45000&exlimit=1&explaintext=1&rvprop=content&rvsection=0&redirects=1&titles=%s&format=json",
                 t2_enc);
        if (mgpu_https_get("en.wikipedia.org", path, json, JSON_CAP, 2500) > 0) {
            char ib2[360] = {0};
            const char* rv2 = strstr(json, "\"*\":\"");
            if (!rv2) rv2 = strstr(json, "\"content\":\"");
            if (rv2) {
                const char* rv2_s = (*rv2 == '"' && rv2[1] == '*') ? (rv2 + 5) : (rv2 + 11);
                char* rv2_t = (char*)malloc(65536U);
                if (rv2_t) {
                    mgpu_decode_json_str(rv2_s, rv2_t, 65536U);
                    mgpu_extract_infobox_facts(rv2_t, ib2, sizeof(ib2));
                    free(rv2_t);
                }
            }
            const char* ek2 = strstr(json, "\"extract\":\"");
            if (ek2 || ib2[0]) {
                char pass2[750] = {0};
                if (ek2) {
                    char* full2 = (char*)malloc(131072U);
                    if (full2) {
                        mgpu_decode_json_str(ek2 + 11, full2, 131072U);
                        mgpu_best_windows(titles[1], full2, terms, nterms, pass2, sizeof(pass2));
                        free(full2);
                    }
                }
                if (pass2[0] || ib2[0]) {
                    off += (size_t)snprintf(out + off, cap - off, "[Wikipedia: %s]\n", titles[1]);
                    if (ib2[0]) off += (size_t)snprintf(out + off, cap - off, "%s\n", ib2);
                    if (pass2[0]) off += (size_t)snprintf(out + off, cap - off, "%s\n\n", pass2);
                }
            }
        }
    }

    for (int h = 1; h < nhits && off + 100 < cap; ++h) {
        if (snips[h][0] != '\0') {
            off += (size_t)snprintf(out + off, cap - off,
                                    "[Wiki Hit #%d: %s] %s\n", h + 1, titles[h], snips[h]);
        }
    }

    free(json);
    return nhits;
}

/* Append only lines/sections from `extra` whose `[Wikipedia: Title]` header is not already in `dst` */
static void mgpu_append_dedup_wiki(char* dst, size_t dst_cap, const char* extra) {
    size_t off = strlen(dst);
    const char* p = extra;
    int skip_section = 0;
    while (*p && off + 2 < dst_cap) {
        const char* nl = strchr(p, '\n');
        size_t llen = nl ? (size_t)(nl - p + 1) : strlen(p);
        if (strncmp(p, "[Wikipedia: ", 12) == 0) {
            const char* rb = memchr(p, ']', llen);
            if (rb) {
                char hdr[192];
                size_t hlen = (size_t)(rb - p + 1);
                if (hlen >= sizeof(hdr)) hlen = sizeof(hdr) - 1;
                memcpy(hdr, p, hlen);
                hdr[hlen] = '\0';
                skip_section = (strstr(dst, hdr) != NULL);
            } else {
                skip_section = 0;
            }
        } else if (strncmp(p, "[Wiki Hit #", 11) == 0) {
            const char* col = memchr(p, ':', llen);
            const char* rb  = col ? memchr(col, ']', llen - (size_t)(col - p)) : NULL;
            if (col && rb) {
                char wtitle[192];
                size_t tlen = (size_t)(rb - (col + 2));
                if (tlen >= sizeof(wtitle) - 16) tlen = sizeof(wtitle) - 17;
                snprintf(wtitle, sizeof(wtitle), "[Wikipedia: %.*s]", (int)tlen, col + 2);
                if (strstr(dst, wtitle) != NULL) {
                    p += llen;
                    continue;
                }
            }
            skip_section = 0;
        }
        if (!skip_section) {
            size_t cpy = (off + llen < dst_cap) ? llen : (dst_cap - 1 - off);
            memcpy(dst + off, p, cpy);
            off += cpy;
            dst[off] = '\0';
        }
        p += llen;
    }
}

static void* mgpu_wiki_thread(void* arg) {
    mgpu_wiki_job_t* job = (mgpu_wiki_job_t*)arg;
    /* Balanced two-stage MediaWiki retrieval:
     *   1. Query `query_enc` (<= 6 content terms) first (~1.35 KB) so disambiguated multi-term
     *      queries (e.g. `Sound Music company S&P 500` -> `Best Buy`) surface on Hit #1.
     *   2. When `fallback_enc` (contiguous leading proper-noun entity anchor, e.g. `Operation Torch`
     *      or `Jürgen Warnke`) differs, either recover from 0-hit boolean-AND queries with the full
     *      2.4 KB budget or append deduplicated primary-entity context (~1.05 KB) so stuffed Hop-1
     *      queries never starve the anchor article. */
    int has_distinct_anchor = (job->fallback_enc[0] != '\0' &&
                               strcmp(job->fallback_enc, job->query_enc) != 0);
    size_t primary_cap = has_distinct_anchor ? 1450U : sizeof(job->result);
    int hits = mgpu_wiki_search_once(job->query_enc, job->terms, job->nterms,
                                     job->result, primary_cap,
                                     job->cited_url, sizeof(job->cited_url));
    if (has_distinct_anchor) {
        if (hits == 0 || job->result[0] == '\0') {
            mgpu_wiki_search_once(job->fallback_enc, job->terms, job->nterms,
                                  job->result, sizeof(job->result),
                                  job->cited_url, sizeof(job->cited_url));
        } else if (strlen(job->result) + 350 < sizeof(job->result)) {
            char* extra = (char*)malloc(2048U);
            if (extra) {
                extra[0] = '\0';
                mgpu_wiki_search_once(job->fallback_enc, job->terms, job->nterms,
                                      extra, 1200U,
                                      job->cited_url[0] ? NULL : job->cited_url,
                                      job->cited_url[0] ? 0 : sizeof(job->cited_url));
                mgpu_append_dedup_wiki(job->result, sizeof(job->result), extra);
                free(extra);
            }
        }
    }
    return NULL;
}

static void* mgpu_ddg_thread(void* arg) {
    mgpu_ddg_job_t* job = (mgpu_ddg_job_t*)arg;
    job->result[0] = '\0';
    size_t off = 0;

    /* 0. If user prompt explicitly contains an `https://...` URL, scrape it directly in C! */
    const char* direct_u = strstr(job->raw_query, "https://");
    if (direct_u) {
        char ubuf[512];
        size_t ui = 0;
        while (direct_u[ui] && !isspace((unsigned char)direct_u[ui]) && direct_u[ui] != '"' &&
               direct_u[ui] != '>' && direct_u[ui] != ')' && ui + 1 < sizeof(ubuf)) {
            ubuf[ui] = direct_u[ui];
            ui++;
        }
        ubuf[ui] = '\0';
        char scraped[1300];
        if (mgpu_scrape_url_c(ubuf, job->terms, job->nterms, scraped, sizeof(scraped))) {
            off += (size_t)snprintf(job->result + off, sizeof(job->result) - off, "%s", scraped);
        }
    }

    char api_key[256];

    /* 1. Full Google Search Index via Serper (`SERPER_API_KEY`) — only if hosted API mode enabled */
    if (job->allow_hosted_api && mgpu_load_api_key("SERPER_API_KEY", api_key, sizeof(api_key))) {
        char* json = (char*)malloc(65536U);
        if (json) {
            char hdr[384], esc_q[512], post_b[640];
            snprintf(hdr, sizeof(hdr), "X-API-KEY: %s\r\n", api_key);
            mgpu_json_escape(job->raw_query, esc_q, sizeof(esc_q));
            snprintf(post_b, sizeof(post_b), "{\"q\":\"%s\",\"num\":5}", esc_q);

            size_t jlen = mgpu_https_request("POST", "google.serper.dev", "/search",
                                             hdr, post_b, json, 65536U, 3000);
            if (jlen > 0) {
                /* Extract Google AnswerBox if present */
                const char* ab = strstr(json, "\"answerBox\":{");
                if (ab) {
                    const char* ak = strstr(ab, "\"answer\":\"");
                    if (!ak) ak = strstr(ab, "\"snippet\":\"");
                    if (ak && (ak - ab) < 600) {
                        char ans[420];
                        const char* vstart = strchr(ak + 8, '"');
                        if (vstart) {
                            mgpu_decode_json_str(vstart + 1, ans, sizeof(ans));
                            off += (size_t)snprintf(job->result + off, sizeof(job->result) - off,
                                                    "[Google AnswerBox] %s\n", ans);
                        }
                    }
                }

                /* Extract top 4 Google organic snippets + scrape #1 non-Wiki URL live in C */
                char top_url[384] = {0};
                const char* org = strstr(json, "\"organic\":[");
                const char* p = org ? org : json;
                int hits = 0;
                while (hits < 4 && off + 160 < sizeof(job->result)) {
                    const char* tk = strstr(p, "\"title\":\"");
                    if (!tk) break;
                    char title[160] = {0}, link[384] = {0}, snip[420] = {0};
                    p = mgpu_decode_json_str(tk + 9, title, sizeof(title));
                    const char* lk = strstr(p, "\"link\":\"");
                    if (lk && (lk - p) < 400) p = mgpu_decode_json_str(lk + 8, link, sizeof(link));
                    const char* sk = strstr(p, "\"snippet\":\"");
                    if (sk && (sk - p) < 500) p = mgpu_decode_json_str(sk + 11, snip, sizeof(snip));
                    if (top_url[0] == '\0' && strncmp(link, "https://", 8) == 0 &&
                        !strcasestr(link, "wikipedia.org") && !strcasestr(link, ".pdf")) {
                        snprintf(top_url, sizeof(top_url), "%s", link);
                    }
                    off += (size_t)snprintf(job->result + off, sizeof(job->result) - off,
                                            "[Google #%d: %s] %s (%s)\n", hits + 1, title, snip, link);
                    hits++;
                }

                if (top_url[0] && off + 400 < sizeof(job->result)) {
                    char scraped[1200];
                    if (mgpu_scrape_url_c(top_url, job->terms, job->nterms, scraped, sizeof(scraped))) {
                        off += (size_t)snprintf(job->result + off, sizeof(job->result) - off, "%s", scraped);
                    }
                }
            }
            free(json);
            if (off > 0) return NULL;
        }
    }

    /* 2. Full Web Search via Firecrawl (`FIRECRAWL_API_KEY`) — only if hosted API mode enabled */
    if (job->allow_hosted_api && mgpu_load_api_key("FIRECRAWL_API_KEY", api_key, sizeof(api_key))) {
        char* json = (char*)malloc(98304U);
        if (json) {
            char hdr[384], esc_q[512], post_b[768];
            snprintf(hdr, sizeof(hdr), "Authorization: Bearer %s\r\n", api_key);
            mgpu_json_escape(job->raw_query, esc_q, sizeof(esc_q));
            snprintf(post_b, sizeof(post_b),
                     "{\"query\":\"%s\",\"limit\":6,\"sources\":[{\"type\":\"web\"}]}",
                     esc_q);
            size_t jlen = mgpu_https_request("POST", "api.firecrawl.dev", "/v2/search",
                                             hdr, post_b, json, 98304U, 3500);
            if (jlen > 0) {
                const char* p = strstr(json, "\"web\":[");
                if (!p) p = json;
                char cand_urls[2][384] = {{0}, {0}};
                int n_cands = 0;
                int hits = 0;
                while (hits < 6 && off + 180 < sizeof(job->result)) {
                    const char* uk = strstr(p, "\"url\":\"");
                    if (!uk) break;
                    char url[384] = {0}, title[160] = {0}, desc[440] = {0};
                    p = mgpu_decode_json_str(uk + 7, url, sizeof(url));
                    const char* tk = strstr(p, "\"title\":\"");
                    if (tk && (tk - p) < 600) p = mgpu_decode_json_str(tk + 9, title, sizeof(title));
                    const char* dk = strstr(p, "\"description\":\"");
                    if (dk && (dk - p) < 700) p = mgpu_decode_json_str(dk + 15, desc, sizeof(desc));
                    if (n_cands < 2 && strncmp(url, "https://", 8) == 0 &&
                        !strcasestr(url, "wikipedia.org") && !strcasestr(url, ".pdf") &&
                        !strcasestr(url, "youtube.com")) {
                        snprintf(cand_urls[n_cands++], 384, "%s", url);
                    }
                    off += (size_t)snprintf(job->result + off, sizeof(job->result) - off,
                                            "[Web #%d: %s] %s (%s)\n", hits + 1, title, desc, url);
                    hits++;
                }
                /* Directly scrape top live webpage in pure C BearSSL + BM25 pinpoint! */
                for (int c = 0; c < n_cands && off + 350 < sizeof(job->result); ++c) {
                    char scraped[1250];
                    if (mgpu_scrape_url_c(cand_urls[c], job->terms, job->nterms, scraped, sizeof(scraped))) {
                        off += (size_t)snprintf(job->result + off, sizeof(job->result) - off, "%s", scraped);
                        break;
                    }
                }
            }
            free(json);
            if (off > 0) return NULL;
        }
    }

    /* 3. Keyless Fallback: DuckDuckGo Instant Answer JSON */
    char* json = (char*)malloc(32768U);
    if (!json) return NULL;

    char path[512];
    snprintf(path, sizeof(path), "/?q=%s&format=json&no_html=1&skip_disambig=1", job->query_enc);
    size_t jlen = mgpu_https_get("api.duckduckgo.com", path, json, 32768U, 950);
    if (jlen > 0) {
        char ans[320] = {0}, abs_txt[520] = {0};
        const char* ak = strstr(json, "\"Answer\":\"");
        if (ak) mgpu_decode_json_str(ak + 10, ans, sizeof(ans));
        const char* abk = strstr(json, "\"AbstractText\":\"");
        if (abk) mgpu_decode_json_str(abk + 16, abs_txt, sizeof(abs_txt));

        if (ans[0] && off + 32 < sizeof(job->result)) {
            off += (size_t)snprintf(job->result + off, sizeof(job->result) - off,
                                    "[Direct Answer] %s\n", ans);
        }
        if (abs_txt[0] && off + 32 < sizeof(job->result)) {
            snprintf(job->result + off, sizeof(job->result) - off,
                     "[Summary] %s\n", abs_txt);
        }
    }
    free(json);
    return NULL;
}

/* `allow_hosted_api`: 0 = 100% On-Phone Direct C-TLS + Mobile Headers (NO Firecrawl/Serper SaaS!),
 *                     1 = Hosted Search API + Direct C Webpage Scraper */
static inline double mgpu_raw_search_ex(const char* raw_question,
                                        int allow_hosted_api,
                                        char* query_used_out, size_t qcap,
                                        char* evidence_out, size_t ecap) {
    double t0 = mgpu_now_ms();
    evidence_out[0] = '\0';

    char full_kw[256], core_kw[192];
    mgpu_wiki_job_t wjob;
    mgpu_ddg_job_t  djob;
    memset(&wjob, 0, sizeof(wjob));
    memset(&djob, 0, sizeof(djob));

    wjob.nterms = mgpu_distill_query(raw_question,
                                     full_kw, sizeof(full_kw),
                                     core_kw, sizeof(core_kw),
                                     wjob.terms, 16);
    snprintf(query_used_out, qcap, "%s", full_kw);

    mgpu_url_encode(full_kw, wjob.query_enc, sizeof(wjob.query_enc));
    mgpu_url_encode(core_kw, wjob.fallback_enc, sizeof(wjob.fallback_enc));
    snprintf(djob.raw_query, sizeof(djob.raw_query), "%.*s", 380, raw_question);
    mgpu_url_encode(core_kw, djob.query_enc, sizeof(djob.query_enc));
    memcpy(djob.terms, wjob.terms, sizeof(wjob.terms));
    djob.nterms = wjob.nterms;
    djob.allow_hosted_api = allow_hosted_api;

    pthread_t th_w, th_d;
    int ok_w = (pthread_create(&th_w, NULL, mgpu_wiki_thread, &wjob) == 0);
    int ok_d = (pthread_create(&th_d, NULL, mgpu_ddg_thread,  &djob) == 0);
    if (ok_w) pthread_join(th_w, NULL);
    if (ok_d) pthread_join(th_d, NULL);

    size_t off = 0;
    if (djob.result[0]) {
        off += (size_t)snprintf(evidence_out + off, ecap - off, "%s", djob.result);
    }
    if (wjob.result[0] && off + 16 < ecap) {
        off += (size_t)snprintf(evidence_out + off, ecap - off, "%s", wjob.result);
    }
    /* In Phone-Direct keyless mode, if Wikipedia returned thin results (<450 B) but cited an external
     * news/reference URL, scrape that external website directly from the phone with mobile headers! */
    if (!allow_hosted_api && off < 450 && wjob.cited_url[0] != '\0' && off + 300 < ecap) {
        char scraped[1100];
        if (mgpu_scrape_url_c(wjob.cited_url, wjob.terms, wjob.nterms, scraped, sizeof(scraped))) {
            snprintf(evidence_out + off, ecap - off, "%s", scraped);
        }
    }
    return mgpu_now_ms() - t0;
}

static inline double mgpu_raw_search(const char* raw_question,
                                     char* query_used_out, size_t qcap,
                                     char* evidence_out, size_t ecap) {
    return mgpu_raw_search_ex(raw_question, 0, query_used_out, qcap, evidence_out, ecap);
}

/* ============================================================================
 * 4. Raw Local C HTTP Client to `127.0.0.1:8081` (`llama-server-mgpu`)
 * ============================================================================ */
static void mgpu_json_escape(const char* s, char* out, size_t cap) {
    size_t o = 0;
    const unsigned char* u = (const unsigned char*)s;
    while (*u && o + 8 < cap) {
        unsigned char c = *u;
        if (c == '"')       { out[o++] = '\\'; out[o++] = '"'; u++; }
        else if (c == '\\') { out[o++] = '\\'; out[o++] = '\\'; u++; }
        else if (c == '\n') { out[o++] = '\\'; out[o++] = 'n'; u++; }
        else if (c == '\r') { out[o++] = '\\'; out[o++] = 'r'; u++; }
        else if (c == '\t') { out[o++] = '\\'; out[o++] = 't'; u++; }
        else if (c >= 0x20U && c < 0x7FU) {
            out[o++] = (char)c;
            u++;
        } else if ((c & 0xE0U) == 0xC0U && (u[1] & 0xC0U) == 0x80U) {
            /* Valid 2-byte UTF-8 sequence */
            out[o++] = (char)u[0];
            out[o++] = (char)u[1];
            u += 2;
        } else if ((c & 0xF0U) == 0xE0U && (u[1] & 0xC0U) == 0x80U && (u[2] & 0xC0U) == 0x80U) {
            /* Valid 3-byte UTF-8 sequence */
            out[o++] = (char)u[0];
            out[o++] = (char)u[1];
            out[o++] = (char)u[2];
            u += 3;
        } else if ((c & 0xF8U) == 0xF0U && (u[1] & 0xC0U) == 0x80U &&
                   (u[2] & 0xC0U) == 0x80U && (u[3] & 0xC0U) == 0x80U) {
            /* Valid 4-byte UTF-8 sequence */
            out[o++] = (char)u[0];
            out[o++] = (char)u[1];
            out[o++] = (char)u[2];
            out[o++] = (char)u[3];
            u += 4;
        } else {
            /* Drop truncated/orphan UTF-8 byte from `%.*s` window boundary so nlohmann::json never 400s */
            u++;
        }
    }
    out[o] = '\0';
}

static inline int mgpu_local_llm_chat_ex(int engine_port,
                                          const char* sys_prompt,
                                          const char* user_prompt,
                                          int max_tokens,
                                          double temp,
                                          const char* extra_stop,
                                          char* content_out, size_t content_cap,
                                          int* stopped_on_extra_out,
                                          double* prefill_tps_out,
                                          double* decode_tps_out) {
    content_out[0] = '\0';
    if (stopped_on_extra_out) *stopped_on_extra_out = 0;
    if (prefill_tps_out) *prefill_tps_out = 0.0;
    if (decode_tps_out)  *decode_tps_out  = 0.0;

    int fd = mgpu_connect_tcp("127.0.0.1", engine_port, 10000);
    if (fd < 0) return -1;
    struct timeval tv = { .tv_sec = 90, .tv_usec = 0 };
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    char* esc_sys  = (char*)malloc(8192U);
    char* esc_user = (char*)malloc(16384U);
    char* body     = (char*)malloc(28672U);
    char* resp_raw = (char*)malloc(32768U);
    char* resp_b   = (char*)malloc(32768U);
    if (!esc_sys || !esc_user || !body || !resp_raw || !resp_b) {
        free(esc_sys); free(esc_user); free(body); free(resp_raw); free(resp_b);
        close(fd);
        return -1;
    }

    mgpu_json_escape(sys_prompt,  esc_sys,  8192U);
    mgpu_json_escape(user_prompt, esc_user, 16384U);

    char stop_json[128];
    const char* tmpl_kw = "";
    if (extra_stop && extra_stop[0]) {
        char esc_st[64];
        mgpu_json_escape(extra_stop, esc_st, sizeof(esc_st));
        snprintf(stop_json, sizeof(stop_json), "[\"%s\",\"\\nProblem:\",\"\\nQuestion:\"]", esc_st);
        /* Disable `<think>` wrapper when streaming mid-step `<<expr=...>>` FPU stops */
        tmpl_kw = "\"chat_template_kwargs\":{\"enable_thinking\":false},";
    } else {
        snprintf(stop_json, sizeof(stop_json), "[\"\\nProblem:\",\"\\nQuestion:\"]");
    }

    int blen = snprintf(body, 28672U,
                        "{\"messages\":[{\"role\":\"system\",\"content\":\"%s\"},"
                        "{\"role\":\"user\",\"content\":\"%s\"}],"
                        "%s"
                        "\"stream\":false,\"max_tokens\":%d,\"temperature\":%.2f,"
                        "\"stop\":%s,"
                        "\"top_p\":0.9,\"repeat_penalty\":1.12,\"dry_multiplier\":0.8}",
                        esc_sys, esc_user, tmpl_kw, max_tokens, temp, stop_json);

    char hdr[512];
    int hlen = snprintf(hdr, sizeof(hdr),
                        "POST /v1/chat/completions HTTP/1.1\r\n"
                        "Host: 127.0.0.1:%d\r\n"
                        "Content-Type: application/json\r\n"
                        "Content-Length: %d\r\n"
                        "Connection: close\r\n\r\n",
                        engine_port, blen);

    (void)write(fd, hdr, (size_t)hlen);
    size_t woff = 0;
    while (woff < (size_t)blen) {
        ssize_t w = write(fd, body + woff, (size_t)blen - woff);
        if (w <= 0) break;
        woff += (size_t)w;
    }

    size_t total = 0;
    while (total < 32760U) {
        ssize_t r = read(fd, resp_raw + total, 32760U - total);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) break;
        total += (size_t)r;
    }
    close(fd);

    size_t rblen = mgpu_extract_http_body(resp_raw, total, resp_b, 32768U);
    int rc = -1;
    if (rblen > 0) {
        char* rsn_buf = (char*)malloc(content_cap);
        char* cnt_buf = (char*)malloc(content_cap);
        if (rsn_buf && cnt_buf) {
            rsn_buf[0] = '\0';
            cnt_buf[0] = '\0';
            const char* rk = strstr(resp_b, "\"reasoning_content\":\"");
            if (rk) mgpu_decode_json_str(rk + 21, rsn_buf, content_cap);
            const char* ck = strstr(resp_b, "\"content\":\"");
            if (ck) mgpu_decode_json_str(ck + 11, cnt_buf, content_cap);

            if (rsn_buf[0] && cnt_buf[0]) {
                snprintf(content_out, content_cap, "<think>\n%s\n</think>\n%s", rsn_buf, cnt_buf);
                rc = 0;
            } else if (cnt_buf[0]) {
                snprintf(content_out, content_cap, "%s", cnt_buf);
                rc = 0;
            } else if (rsn_buf[0]) {
                snprintf(content_out, content_cap, "%s", rsn_buf);
                rc = 0;
            }
        }
        free(rsn_buf);
        free(cnt_buf);
        const char* pk = strstr(resp_b, "\"prompt_per_second\":");
        if (pk && prefill_tps_out) *prefill_tps_out = strtod(pk + 20, NULL);
        const char* dk = strstr(resp_b, "\"predicted_per_second\":");
        if (dk && decode_tps_out)  *decode_tps_out  = strtod(dk + 23, NULL);
        if (stopped_on_extra_out && extra_stop && extra_stop[0]) {
            char sp_pat[96];
            char esc_st[64];
            mgpu_json_escape(extra_stop, esc_st, sizeof(esc_st));
            snprintf(sp_pat, sizeof(sp_pat), "\"stopping_word\":\"%s\"", esc_st);
            if (strstr(resp_b, sp_pat) != NULL) *stopped_on_extra_out = 1;
        }
    }

    free(esc_sys); free(esc_user); free(body); free(resp_raw); free(resp_b);
    return rc;
}

static inline int mgpu_local_llm_route_fast(int engine_port,
                                            const char* sys_prompt,
                                            const char* user_prompt,
                                            char* content_out, size_t content_cap) {
    content_out[0] = '\0';
    int fd = mgpu_connect_tcp("127.0.0.1", engine_port, 3000);
    if (fd < 0) return -1;

    char* esc_sys  = (char*)malloc(4096U);
    char* esc_user = (char*)malloc(8192U);
    char* body     = (char*)malloc(16384U);
    char* resp_raw = (char*)malloc(16384U);
    char* resp_b   = (char*)malloc(16384U);
    if (!esc_sys || !esc_user || !body || !resp_raw || !resp_b) {
        free(esc_sys); free(esc_user); free(body); free(resp_raw); free(resp_b);
        close(fd);
        return -1;
    }
    mgpu_json_escape(sys_prompt,  esc_sys,  4096U);
    mgpu_json_escape(user_prompt, esc_user, 8192U);
    int blen = snprintf(body, 16384U,
                        "{\"messages\":[{\"role\":\"system\",\"content\":\"%s\"},"
                        "{\"role\":\"user\",\"content\":\"%s\"}],"
                        "\"chat_template_kwargs\":{\"enable_thinking\":false},"
                        "\"stream\":false,\"max_tokens\":36,\"temperature\":0.0,"
                        "\"stop\":[\"\\n\"]}",
                        esc_sys, esc_user);
    char hdr[512];
    int hlen = snprintf(hdr, sizeof(hdr),
                        "POST /v1/chat/completions HTTP/1.1\r\n"
                        "Host: 127.0.0.1:%d\r\n"
                        "Content-Type: application/json\r\n"
                        "Content-Length: %d\r\n"
                        "Connection: close\r\n\r\n",
                        engine_port, blen);
    (void)write(fd, hdr, (size_t)hlen);
    (void)write(fd, body, (size_t)blen);
    size_t total = 0;
    while (total < 16380U) {
        ssize_t r = read(fd, resp_raw + total, 16380U - total);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) break;
        total += (size_t)r;
    }
    close(fd);
    if (mgpu_extract_http_body(resp_raw, total, resp_b, 16384U) > 0) {
        const char* ck = strstr(resp_b, "\"content\":\"");
        if (ck) mgpu_decode_json_str(ck + 11, content_out, content_cap);
    }
    free(esc_sys); free(esc_user); free(body); free(resp_raw); free(resp_b);
    return content_out[0] ? 0 : -1;
}

/* Canonical OpenAI JSON-Schema definitions for Qwen3.5 native `<tools>` / `<tool_call>` routing */
#define MGPU_NATIVE_TOOLS_JSON \
    "[{\"type\":\"function\",\"function\":{\"name\":\"web_search\"," \
    "\"description\":\"Search Wikipedia and live web snippets (<=2.4 KB micro-packet) for external, entity-specific, or time-sensitive facts. Issue short atomic entity queries (2-5 words).\"," \
    "\"parameters\":{\"type\":\"object\",\"properties\":{\"query\":{\"type\":\"string\",\"description\":\"Concise neutral entity or topic search query (2-5 words).\"}},\"required\":[\"query\"]}}}," \
    "{\"type\":\"function\",\"function\":{\"name\":\"calc\"," \
    "\"description\":\"Evaluate an exact 64-bit rational arithmetic expression (+, -, *, /, parentheses).\"," \
    "\"parameters\":{\"type\":\"object\",\"properties\":{\"expression\":{\"type\":\"string\",\"description\":\"Arithmetic expression such as (1812 - 1776) / 4.\"}},\"required\":[\"expression\"]}}}]"

#define MGPU_CALC_ONLY_TOOLS_JSON \
    "[{\"type\":\"function\",\"function\":{\"name\":\"calc\"," \
    "\"description\":\"Evaluate an exact 64-bit rational arithmetic expression (+, -, *, /, parentheses).\"," \
    "\"parameters\":{\"type\":\"object\",\"properties\":{\"expression\":{\"type\":\"string\",\"description\":\"Arithmetic expression such as (1812 - 1776) / 4.\"}},\"required\":[\"expression\"]}}}]"

/* Multi-turn OpenAI `/v1/chat/completions` client supporting BOTH native `Qwen3.5` OpenAI `tools` / `tool_calls`
 * AND legacy `<search>...</search>` loops while preserving `reasoning_content`. */
static inline int mgpu_local_llm_messages_tools_ex(int engine_port,
                                                   const char* messages_json,
                                                   const char* tools_json_schema,
                                                   int max_tokens,
                                                   double temp,
                                                   const char* search_stop,
                                                   int disable_thinking,
                                                   char* reasoning_out, size_t reasoning_cap,
                                                   char* content_out, size_t content_cap,
                                                   char* tool_name_out, size_t tname_cap,
                                                   char* tool_arg_out, size_t targ_cap,
                                                   char* tool_id_out, size_t tid_cap,
                                                   int* hit_stop_out,
                                                   double* prefill_tps_out,
                                                   double* decode_tps_out) {
    static unsigned int s_tc_seq = 0;
    if (reasoning_out && reasoning_cap > 0) reasoning_out[0] = '\0';
    if (content_out && content_cap > 0)     content_out[0] = '\0';
    if (tool_name_out && tname_cap > 0)     tool_name_out[0] = '\0';
    if (tool_arg_out && targ_cap > 0)       tool_arg_out[0] = '\0';
    if (tool_id_out && tid_cap > 0)         tool_id_out[0] = '\0';
    if (hit_stop_out)    *hit_stop_out = 0;
    if (prefill_tps_out) *prefill_tps_out = 0.0;
    if (decode_tps_out)  *decode_tps_out = 0.0;

    int fd = mgpu_connect_tcp("127.0.0.1", engine_port, 10000);
    if (fd < 0) return -1;
    struct timeval tv = { .tv_sec = 90, .tv_usec = 0 };
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    const size_t RESP_CAP = 131072U;
    size_t mlen = strlen(messages_json);
    size_t tlen = (tools_json_schema && tools_json_schema[0]) ? strlen(tools_json_schema) : 0U;
    size_t bcap = mlen + tlen + 1280U;
    char* body     = (char*)malloc(bcap);
    char* resp_raw = (char*)malloc(RESP_CAP);
    char* resp_b   = (char*)malloc(RESP_CAP);
    if (!body || !resp_raw || !resp_b) {
        free(body); free(resp_raw); free(resp_b);
        close(fd);
        return -1;
    }

    char stop_json[128];
    if (search_stop && search_stop[0]) {
        char esc_st[64];
        mgpu_json_escape(search_stop, esc_st, sizeof(esc_st));
        snprintf(stop_json, sizeof(stop_json), "[\"%s\"]", esc_st);
    } else {
        snprintf(stop_json, sizeof(stop_json), "[]");
    }

    /* Omit `repeat_penalty` / `top_p` under greedy `temp == 0` so C11 argmax logits match Python `bench_industry.py` 1:1 */
    const char* samp_tail = (temp > 0.01) ? ",\"top_p\":0.9,\"repeat_penalty\":1.05" : "";
    const char* think_tail = disable_thinking ? ",\"chat_template_kwargs\":{\"enable_thinking\":false}" : "";
    int blen;
    if (tlen > 0) {
        blen = snprintf(body, bcap,
                        "{\"messages\":%s,\"tools\":%s,"
                        "\"stream\":false,\"max_tokens\":%d,\"temperature\":%.2f,"
                        "\"stop\":%s%s%s}",
                        messages_json, tools_json_schema, max_tokens, temp, stop_json, samp_tail, think_tail);
    } else {
        blen = snprintf(body, bcap,
                        "{\"messages\":%s,"
                        "\"stream\":false,\"max_tokens\":%d,\"temperature\":%.2f,"
                        "\"stop\":%s%s%s}",
                        messages_json, max_tokens, temp, stop_json, samp_tail, think_tail);
    }

    char hdr[512];
    int hlen = snprintf(hdr, sizeof(hdr),
                        "POST /v1/chat/completions HTTP/1.1\r\n"
                        "Host: 127.0.0.1:%d\r\n"
                        "Content-Type: application/json\r\n"
                        "Content-Length: %d\r\n"
                        "Connection: close\r\n\r\n",
                        engine_port, blen);

    (void)write(fd, hdr, (size_t)hlen);
    size_t woff = 0;
    while (woff < (size_t)blen) {
        ssize_t w = write(fd, body + woff, (size_t)blen - woff);
        if (w <= 0) break;
        woff += (size_t)w;
    }

    size_t total = 0;
    while (total < RESP_CAP - 8U) {
        ssize_t r = read(fd, resp_raw + total, (RESP_CAP - 8U) - total);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) break;
        total += (size_t)r;
    }
    close(fd);

    size_t rblen = mgpu_extract_http_body(resp_raw, total, resp_b, RESP_CAP);
    int rc = -1;
    if (rblen > 0) {
        const char* rk = strstr(resp_b, "\"reasoning_content\":\"");
        if (rk && reasoning_out && reasoning_cap > 0) {
            mgpu_decode_json_str(rk + 21, reasoning_out, reasoning_cap);
            rc = 0;
        }
        const char* ck = strstr(resp_b, "\"content\":\"");
        if (ck && content_out && content_cap > 0) {
            mgpu_decode_json_str(ck + 11, content_out, content_cap);
            rc = 0;
        }
        /* Parse OpenAI structured `"tool_calls":[{...}]`, bounding all lookups strictly within the array */
        const char* tck = strstr(resp_b, "\"tool_calls\":");
        if (tck && tool_name_out && tname_cap > 0) {
            const char* arr = tck + 13;
            while (*arr == ' ' || *arr == '\t' || *arr == '\n') arr++;
            if (*arr == '[' && arr[1] != ']') {
                /* Locate matching closing `]` of `tool_calls` array respecting JSON string escapes */
                int bdepth = 1, in_str = 0;
                const char* p_end = arr + 1;
                while (*p_end && bdepth > 0) {
                    if (in_str) {
                        if (*p_end == '\\' && p_end[1]) { p_end += 2; continue; }
                        if (*p_end == '"') in_str = 0;
                    } else {
                        if (*p_end == '"') in_str = 1;
                        else if (*p_end == '[') bdepth++;
                        else if (*p_end == ']') { bdepth--; if (bdepth == 0) break; }
                    }
                    p_end++;
                }
                const char* fnk = strstr(arr, "\"function\":");
                if (fnk && fnk < p_end) {
                    const char* nk = strstr(fnk, "\"name\":");
                    if (nk && nk < p_end) {
                        const char* nq = strchr(nk + 7, '"');
                        if (nq && nq < p_end) {
                            mgpu_decode_json_str(nq + 1, tool_name_out, tname_cap);
                            rc = 0;
                        }
                    }
                    const char* ak = strstr(fnk, "\"arguments\":");
                    if (ak && ak < p_end && tool_arg_out && targ_cap > 0) {
                        const char* av = ak + 12;
                        while (av < p_end && (*av == ' ' || *av == '\t')) av++;
                        char args_json[1024] = {0};
                        if (*av == '"') {
                            mgpu_decode_json_str(av + 1, args_json, sizeof(args_json));
                        } else if (*av == '{') {
                            size_t olen = (size_t)(p_end - av);
                            if (olen >= sizeof(args_json)) olen = sizeof(args_json) - 1;
                            memcpy(args_json, av, olen);
                            args_json[olen] = '\0';
                        }
                        const char* want_key = (strcmp(tool_name_out, "calc") == 0) ? "\"expression\"" : "\"query\"";
                        const char* qk = strstr(args_json, want_key);
                        if (!qk) qk = strstr(args_json, "\"query\"");
                        if (!qk) qk = strstr(args_json, "\"expression\"");
                        if (qk) {
                            const char* col = strchr(qk, ':');
                            const char* q1 = col ? strchr(col, '"') : NULL;
                            if (q1) mgpu_decode_json_str(q1 + 1, tool_arg_out, targ_cap);
                        }
                    }
                }
                const char* idk = strstr(arr, "\"id\":");
                if (idk && idk < p_end && tool_id_out && tid_cap > 0) {
                    const char* iq = strchr(idk + 5, '"');
                    if (iq && iq < p_end) mgpu_decode_json_str(iq + 1, tool_id_out, tid_cap);
                }
                if (tool_id_out && tid_cap > 0 && tool_id_out[0] == '\0') {
                    snprintf(tool_id_out, tid_cap, "call_mgpu_%u", __atomic_add_fetch(&s_tc_seq, 1U, __ATOMIC_RELAXED));
                }
            }
        }
        /* Fallback: parse raw Qwen3.5 `<tool_call><function=NAME><parameter=K>V</parameter>...</tool_call>` after `</think>` */
        if (tool_name_out && tname_cap > 0 && (tool_name_out[0] == '\0' || (tool_arg_out && tool_arg_out[0] == '\0')) &&
            content_out && content_out[0]) {
            const char* after_th = strstr(content_out, "</think>");
            const char* scan_src = after_th ? (after_th + 8) : content_out;
            const char* xtc = strstr(scan_src, "<tool_call>");
            const char* xtc_cl = xtc ? strstr(xtc + 11, "</tool_call>") : NULL;
            const char* xfn = (xtc && xtc_cl) ? strstr(xtc, "<function=") : NULL;
            if (xfn && xfn < xtc_cl) {
                xfn += 10;
                const char* fn_gt = strchr(xfn, '>');
                if (fn_gt && fn_gt < xtc_cl && (size_t)(fn_gt - xfn) < tname_cap) {
                    size_t fnl = (size_t)(fn_gt - xfn);
                    memcpy(tool_name_out, xfn, fnl);
                    tool_name_out[fnl] = '\0';
                    const char* want_p = (strcmp(tool_name_out, "calc") == 0) ? "<parameter=expression>" : "<parameter=query>";
                    const char* xp = strstr(fn_gt, want_p);
                    if (!xp || xp >= xtc_cl) xp = strstr(fn_gt, "<parameter=");
                    const char* xp_gt = (xp && xp < xtc_cl) ? strchr(xp, '>') : NULL;
                    const char* xp_cl = (xp_gt && xp_gt < xtc_cl) ? strstr(xp_gt + 1, "</parameter>") : NULL;
                    if (xp_gt && xp_cl && xp_cl < xtc_cl && tool_arg_out && targ_cap > 0) {
                        const char* vs = xp_gt + 1;
                        while (vs < xp_cl && (*vs == '\n' || *vs == '\r' || *vs == ' ')) vs++;
                        const char* ve = xp_cl;
                        while (ve > vs && (ve[-1] == '\n' || ve[-1] == '\r' || ve[-1] == ' ')) ve--;
                        size_t vl = (size_t)(ve - vs);
                        if (vl >= targ_cap) vl = targ_cap - 1;
                        memcpy(tool_arg_out, vs, vl);
                        tool_arg_out[vl] = '\0';
                    }
                    if (tool_id_out && tid_cap > 0 && tool_id_out[0] == '\0') {
                        snprintf(tool_id_out, tid_cap, "call_mgpu_xml_%u", __atomic_add_fetch(&s_tc_seq, 1U, __ATOMIC_RELAXED));
                    }
                }
            }
        }
        const char* pk = strstr(resp_b, "\"prompt_per_second\":");
        if (pk && prefill_tps_out) *prefill_tps_out = strtod(pk + 20, NULL);
        const char* dk = strstr(resp_b, "\"predicted_per_second\":");
        if (dk && decode_tps_out)  *decode_tps_out  = strtod(dk + 23, NULL);
        if (hit_stop_out && search_stop && search_stop[0]) {
            char sp_pat[96], esc_st[64];
            mgpu_json_escape(search_stop, esc_st, sizeof(esc_st));
            snprintf(sp_pat, sizeof(sp_pat), "\"stopping_word\":\"%s\"", esc_st);
            if (strstr(resp_b, sp_pat) != NULL) *hit_stop_out = 1;
        }
    }

    free(body); free(resp_raw); free(resp_b);
    return rc;
}

static inline int mgpu_local_llm_messages_tools(int engine_port,
                                                const char* messages_json,
                                                const char* tools_json_schema,
                                                int max_tokens,
                                                double temp,
                                                const char* search_stop,
                                                char* reasoning_out, size_t reasoning_cap,
                                                char* content_out, size_t content_cap,
                                                char* tool_name_out, size_t tname_cap,
                                                char* tool_arg_out, size_t targ_cap,
                                                char* tool_id_out, size_t tid_cap,
                                                int* hit_stop_out,
                                                double* prefill_tps_out,
                                                double* decode_tps_out) {
    return mgpu_local_llm_messages_tools_ex(engine_port, messages_json, tools_json_schema,
                                            max_tokens, temp, search_stop, 0,
                                            reasoning_out, reasoning_cap,
                                            content_out, content_cap,
                                            tool_name_out, tname_cap,
                                            tool_arg_out, targ_cap,
                                            tool_id_out, tid_cap,
                                            hit_stop_out, prefill_tps_out, decode_tps_out);
}

static inline int mgpu_local_llm_messages(int engine_port,
                                          const char* messages_json,
                                          int max_tokens,
                                          double temp,
                                          const char* search_stop,
                                          char* reasoning_out, size_t reasoning_cap,
                                          char* content_out, size_t content_cap,
                                          int* hit_stop_out,
                                          double* prefill_tps_out,
                                          double* decode_tps_out) {
    return mgpu_local_llm_messages_tools(engine_port, messages_json, NULL,
                                         max_tokens, temp, search_stop,
                                         reasoning_out, reasoning_cap,
                                         content_out, content_cap,
                                         NULL, 0, NULL, 0, NULL, 0,
                                         hit_stop_out, prefill_tps_out, decode_tps_out);
}

static inline int mgpu_local_llm_chat(int engine_port,
                                      const char* sys_prompt,
                                      const char* user_prompt,
                                      int max_tokens,
                                      double temp,
                                      char* content_out, size_t content_cap,
                                      double* prefill_tps_out,
                                      double* decode_tps_out) {
    return mgpu_local_llm_chat_ex(engine_port, sys_prompt, user_prompt,
                                  max_tokens, temp, NULL, content_out, content_cap,
                                  NULL, prefill_tps_out, decode_tps_out);
}

/* Heuristic classifier: returns 1 if prompt is a math/word-calculation problem */
static inline int mgpu_looks_quantitative(const char* q) {
    int digits = 0, math_words = 0;
    for (const char* p = q; *p; ++p) {
        if (isdigit((unsigned char)*p)) digits++;
    }
    static const char* const MW[] = {
        "how many","how much","calculate","compute","percent","%","dollars","$",
        "total","remainder","average","ratio","speed","miles","hours","minutes",
        "profit","cost","price","twice","half","three times","equation","solve",
        NULL
    };
    for (int i = 0; MW[i]; ++i) {
        if (strcasestr(q, MW[i]) != NULL) math_words++;
    }
    /* Do not treat pure 4-digit year SimpleQA questions ("in 2010?") as math! */
    if (math_words >= 1 && digits >= 1) return 1;
    if (digits >= 4 && strstr(q, "?") && !strcasestr(q, "who ") && !strcasestr(q, "where ") && !strcasestr(q, "which ")) return 1;
    return 0;
}

#endif /* MGPU_RAW_TOOLS_H */
