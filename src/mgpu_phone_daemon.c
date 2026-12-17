#define _GNU_SOURCE
/*
 * mgpu_phone_daemon.c — Bare-Metal C11 Edge AI Supervisor, Tool Engine & UI Host
 *
 * Listens on 127.0.0.1:8080 (loopback only; survives USB disconnect via SIGHUP ignore):
 *   - Serves `/data/local/tmp/webui/index.html` & `/manifest.json` instantaneously.
 *   - `GET  /api/status`: Live `/proc/meminfo` MemAvailable, battery °C, `/dev/mali0` RW,
 *                         active model ID, and inference backend port (8081).
 *   - `POST /api/select`: Cleanly switches single-slot `llama-server-mgpu` (`qwen` | `olmoe`).
 *   - `POST /api/calc`:   Sub-microsecond (<8 µs) 64-bit Exact Rational + Grounding/Fit solver.
 *   - `POST /api/search`: Parallel pthread BearSSL C-TLS Phone-Direct Wikitext+Tables + Web scraper.
 *   - `POST /api/agent`:  End-to-end Bare-Metal Tool + Rechengeist Fail-Closed Guided-Reasoning
 *                         pipeline (`chat`, `simpleqa`, `mmlu_pro`, `gsm8k`).
 */

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#ifdef __APPLE__
#include <sys/sysctl.h>
#endif

#include "mgpu_raw_tools.h"
#include "mgpu_rechen.h"

static pid_t           g_child_pid = -1;
static char            g_active_model[64] = "none";
static int             g_mali_split = 0;
static pthread_mutex_t g_proc_mu = PTHREAD_MUTEX_INITIALIZER;

/* Order-invariant content-token signature for multi-hop search deduplication (UTF-8 safe) */
static void mgpu_query_bag_sig(const char* raw_q, char* sig_out, size_t sig_cap) {
    char toks[12][40];
    int nt = 0;
    size_t i = 0, n = strlen(raw_q);
    while (i < n && nt < 12) {
        while (i < n && !mgpu_is_word_byte((unsigned char)raw_q[i])) i++;
        if (i >= n) break;
        char w[40];
        int wi = 0;
        while (i < n && wi < 38) {
            unsigned char c = (unsigned char)raw_q[i];
            if (mgpu_is_word_byte(c)) {
                w[wi++] = (c < 0x80U) ? (char)tolower(c) : (char)c;
                i++;
            } else if ((c == '-' || c == '&' || c == '\'' || c == '.') &&
                       (i + 1 < n) && mgpu_is_word_byte((unsigned char)raw_q[i + 1])) {
                w[wi++] = (char)c;
                i++;
            } else {
                break;
            }
        }
        w[wi] = '\0';
        if (wi < 2 || mgpu_is_stopword(w)) continue;
        int dup = 0;
        for (int k = 0; k < nt; ++k) {
            if (strcmp(toks[k], w) == 0) { dup = 1; break; }
        }
        if (!dup) snprintf(toks[nt++], sizeof(toks[0]), "%s", w);
    }
    /* Insertion-sort tokens alphabetically so word reorderings collapse to one signature */
    for (int a = 1; a < nt; ++a) {
        char key[40];
        snprintf(key, sizeof(key), "%s", toks[a]);
        int b = a - 1;
        while (b >= 0 && strcmp(toks[b], key) > 0) {
            snprintf(toks[b + 1], sizeof(toks[0]), "%s", toks[b]);
            b--;
        }
        snprintf(toks[b + 1], sizeof(toks[0]), "%s", key);
    }
    size_t off = 0;
    sig_out[0] = '\0';
    for (int k = 0; k < nt && off + 42 < sig_cap; ++k) {
        off += (size_t)snprintf(sig_out + off, sig_cap - off, "%s%s", (k ? " " : ""), toks[k]);
    }
}

static const char* mgpu_data_dir(void) {
    const char* d = getenv("MGPU_DATA_DIR");
    return (d && d[0]) ? d : "/data/local/tmp";
}

static const char* mgpu_webui_dir(void) {
    const char* d = getenv("MGPU_WEBUI_DIR");
    return (d && d[0]) ? d : "/data/local/tmp/webui";
}

static const char* mgpu_server_bin(void) {
    const char* b = getenv("MGPU_SERVER_BIN");
    return (b && b[0]) ? b : "/data/local/tmp/llama-server-mgpu";
}

/* Hosted Serper/Firecrawl search is opt-in only (MGPU_ENABLE_HOSTED=1). */
static int mgpu_hosted_enabled(void) {
    const char* e = getenv("MGPU_ENABLE_HOSTED");
    return e && (strcmp(e, "1") == 0 || strcasecmp(e, "true") == 0);
}

static long read_mem_avail_mb(void) {
#ifdef __APPLE__
    uint64_t mem_bytes = 0;
    size_t len = sizeof(mem_bytes);
    if (sysctlbyname("hw.memsize", &mem_bytes, &len, NULL, 0) == 0 && mem_bytes > 0) {
        return (long)(mem_bytes / (1024ULL * 1024ULL));
    }
    return -1;
#else
    FILE* f = fopen("/proc/meminfo", "r");
    if (!f) return -1;
    char line[128];
    unsigned long long kb = 0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "MemAvailable:", 13) == 0) {
            sscanf(line + 13, "%llu", &kb);
            break;
        }
    }
    fclose(f);
    return (long)(kb / 1024ULL);
#endif
}

static double read_batt_temp_c(void) {
    FILE* f = fopen("/sys/class/power_supply/battery/temp", "r");
    if (!f) return 0.0;
    int raw = 0;
    if (fscanf(f, "%d", &raw) != 1) raw = 0;
    fclose(f);
    return (double)raw / 10.0;
}

static void drop_file_cache(const char* path) {
#ifdef POSIX_FADV_DONTNEED
    int fd = open(path, O_RDONLY);
    if (fd >= 0) {
        (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        close(fd);
    }
#else
    (void)path;
#endif
}

static void stop_child_locked(void) {
    if (g_child_pid > 0) {
        kill(g_child_pid, SIGTERM);
        for (int i = 0; i < 25; ++i) {
            int status = 0;
            pid_t r = waitpid(g_child_pid, &status, WNOHANG);
            if (r == g_child_pid || r < 0) {
                g_child_pid = -1;
                break;
            }
            usleep(40000);
        }
        if (g_child_pid > 0) {
            kill(g_child_pid, SIGKILL);
            waitpid(g_child_pid, NULL, 0);
            g_child_pid = -1;
        }
    }
    char pbuf[512];
    snprintf(pbuf, sizeof(pbuf), "%s/olmoe-1b-7b-q4_k_m.gguf", mgpu_data_dir());
    drop_file_cache(pbuf);
}

static int start_model(const char* model_key, int mali_split) {
    char gguf_path[512];
    const char* fname   = NULL;
    const char* alias   = NULL;
    const char* threads = "2";
    const char* ctx_sz  = "2048";

    if (strstr(model_key, "inkling2b")) {
        fname   = "inkling-2-distill-qwen3.5-2b-q4_k_m.gguf";
        alias   = "inkling-2-distill-qwen3.5-2b-q4_k_m";
        threads = "4";
        ctx_sz  = "4096";
    } else if (strstr(model_key, "inkling")) {
        fname   = "inkling-2-distill-qwen3.5-0.8b-q4_k_m.gguf";
        alias   = "inkling-2-distill-qwen3.5-0.8b-q4_k_m";
        threads = "4";
        ctx_sz  = "4096";
    } else if (strstr(model_key, "qwen35_2b")) {
        fname   = "qwen3.5-2b-base-q4_k_m.gguf";
        alias   = "qwen3.5-2b-base-q4_k_m";
        threads = "4";
        ctx_sz  = "4096";
    } else if (strstr(model_key, "qwen35")) {
        fname   = "qwen3.5-0.8b-base-q4_k_m.gguf";
        alias   = "qwen3.5-0.8b-base-q4_k_m";
        threads = "4";
        ctx_sz  = "4096";
    } else if (strstr(model_key, "olmoe")) {
        fname   = "olmoe-1b-7b-q4_k_m.gguf";
        alias   = "olmoe-1b-7b-q4_k_m";
        threads = "4";
        ctx_sz  = "2048";
    } else {
        fname   = "qwen2.5-0.5b-q8_0.gguf";
        alias   = "qwen2.5-0.5b-q8_0";
        threads = "2";
        ctx_sz  = "2048";
    }

    snprintf(gguf_path, sizeof(gguf_path), "%s/%s", mgpu_data_dir(), fname);
    if (access(gguf_path, R_OK) != 0) {
        return -1;
    }

    pthread_mutex_lock(&g_proc_mu);
    stop_child_locked();

    pid_t pid = fork();
    if (pid < 0) {
        pthread_mutex_unlock(&g_proc_mu);
        return -1;
    }
    if (pid == 0) {
        char split_buf[16], log_path[512];
        snprintf(split_buf, sizeof(split_buf), "%d", mali_split);
        setenv("MGPU_MALI_SPLIT", split_buf, 1);
        setenv("MGPU_FLASH_MOE", "1", 1);

        snprintf(log_path, sizeof(log_path), "%s/mgpu-engine.log", mgpu_data_dir());
        int log_fd = open(log_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (log_fd >= 0) {
            dup2(log_fd, STDOUT_FILENO);
            dup2(log_fd, STDERR_FILENO);
            if (log_fd > 2) close(log_fd);
        }

        const char* srv_bin = mgpu_server_bin();
#ifdef __APPLE__
        execl(srv_bin,
              "llama-server",
              "-m", gguf_path,
              "--alias", alias,
              "--host", "127.0.0.1",
              "--port", "8081",
              "-ngl", "99",
              "-np", "1",
              "-t", threads,
              "-c", ctx_sz,
              (char*)NULL);
#else
        execl(srv_bin,
              "llama-server-mgpu",
              "-m", gguf_path,
              "--alias", alias,
              "--host", "127.0.0.1",
              "--port", "8081",
              "-np", "1",
              "-fit", "off",
              "-t", threads,
              "-tb", "8",
              "-c", ctx_sz,
              "--no-warmup",
              (char*)NULL);
#endif
        _exit(127);
    }

    g_child_pid  = pid;
    g_mali_split = mali_split;
    snprintf(g_active_model, sizeof(g_active_model), "%s", alias);
    pthread_mutex_unlock(&g_proc_mu);
    return 0;
}

static void check_child_alive(void) {
    pthread_mutex_lock(&g_proc_mu);
    if (g_child_pid > 0) {
        int st = 0;
        pid_t r = waitpid(g_child_pid, &st, WNOHANG);
        if (r == g_child_pid || r < 0) {
            g_child_pid = -1;
        }
    }
    pthread_mutex_unlock(&g_proc_mu);
}

static int wait_engine_healthy(int port, int max_wait_ms) {
    double deadline = mgpu_now_ms() + (double)max_wait_ms;
    while (mgpu_now_ms() < deadline) {
        int fd = mgpu_connect_tcp("127.0.0.1", port, 1500);
        if (fd >= 0) {
            const char* req = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
            (void)write(fd, req, strlen(req));
            char resp[256];
            ssize_t r = read(fd, resp, sizeof(resp) - 1);
            close(fd);
            if (r > 0) {
                resp[r] = '\0';
                if (strstr(resp, "200 OK")) return 1;
            }
        }
        usleep(250000);
    }
    return 0;
}

static void send_resp(int fd, int code, const char* status,
                      const char* ctype, const void* body, size_t len) {
    char hdr[512];
    int hlen = snprintf(hdr, sizeof(hdr),
                        "HTTP/1.1 %d %s\r\n"
                        "Content-Type: %s\r\n"
                        "Content-Length: %zu\r\n"
                        "Cache-Control: no-store\r\n"
                        "Connection: close\r\n\r\n",
                        code, status, ctype, len);
    (void)write(fd, hdr, (size_t)hlen);
    if (body && len > 0) {
        size_t off = 0;
        while (off < len) {
            ssize_t w = write(fd, (const char*)body + off, len - off);
            if (w <= 0) break;
            off += (size_t)w;
        }
    }
}

static void serve_file(int fd, const char* path, const char* ctype) {
    int f = open(path, O_RDONLY);
    if (f < 0) {
        const char* msg = "Not Found";
        send_resp(fd, 404, "Not Found", "text/plain", msg, strlen(msg));
        return;
    }
    struct stat st;
    fstat(f, &st);
    size_t sz = (size_t)st.st_size;
    char* buf = (char*)malloc(sz ? sz : 1);
    if (!buf) { close(f); return; }
    ssize_t rd = read(f, buf, sz);
    close(f);
    if (rd < 0) rd = 0;
    send_resp(fd, 200, "OK", ctype, buf, (size_t)rd);
    free(buf);
}

static ssize_t read_full_http_req(int cfd, char* buf, size_t cap) {
    struct timeval tv = { .tv_sec = 10, .tv_usec = 0 };
    setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    size_t total = 0;
    size_t hdr_end = 0;
    size_t content_len = 0;
    int have_hdr = 0;

    while (total + 1 < cap) {
        ssize_t r = read(cfd, buf + total, cap - 1 - total);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) break;
        total += (size_t)r;
        buf[total] = '\0';

        if (!have_hdr) {
            char* he = strstr(buf, "\r\n\r\n");
            if (he) {
                have_hdr = 1;
                hdr_end = (size_t)(he - buf) + 4;
                char* cl = strcasestr(buf, "Content-Length:");
                if (cl && cl < he) {
                    content_len = (size_t)strtoul(cl + 15, NULL, 10);
                }
            }
        }
        if (have_hdr && total >= hdr_end + content_len) {
            break;
        }
    }
    buf[total] = '\0';
    return (ssize_t)total;
}

static int json_get_str_field(const char* json, const char* key, char* out, size_t cap) {
    out[0] = '\0';
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char* p = strstr(json, pat);
    if (!p) return 0;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
    if (*p != ':') return 0;
    p++;
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
    if (*p != '"') return 0;
    mgpu_decode_json_str(p + 1, out, cap);
    return 1;
}

static int json_get_bool_field(const char* json, const char* key, int def_val) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char* p = strstr(json, pat);
    if (!p) return def_val;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t' || *p == ':') p++;
    if (strncasecmp(p, "true", 4) == 0 || *p == '1') return 1;
    if (strncasecmp(p, "false", 5) == 0 || *p == '0') return 0;
    return def_val;
}

/* Run one full mid-stream Exact-Q64 `<<expr=...>>` pass and audit Grounding, Fit, Sign & Integrality */
static void run_rechen_q64_stream_pass(const char* prompt,
                                       const char* evidence,
                                       const char* audit_hint,
                                       double temp,
                                       const mgpu_qprofile_t* qprof,
                                       char* scratch_out, size_t scratch_cap,
                                       mgpu_rechen_res_t* res_out,
                                       double* calc_ms_accum,
                                       double* pp_tps_out,
                                       double* tg_tps_out) {
    const char* fpu_sys =
        "Solve the math problem step by step, one simple calculation per step.\n"
        "Write EVERY arithmetic calculation inside double angle brackets like `<<16 - 3 - 4 = 9>>`.\n"
        "A 64-bit hardware C FPU intercepts every `<<...>>` and verifies the exact result.\n"
        "After the final step, output `#### <final_number>` on the last line.\n\n"
        "Example:\n"
        "Problem: A bakery bakes 30 loaves a day. It keeps 4 loaves and donates 6 loaves, then sells the rest for $5 each. How much does it make daily?\n"
        "Step 1: Remaining loaves = <<30 - 4 - 6 = 20>> loaves.\n"
        "Step 2: Daily revenue = <<20 * 5 = 100>> dollars.\n"
        "#### 100";

    memset(res_out, 0, sizeof(*res_out));
    mgpu_qprofile_t qp = *qprof;
    scratch_out[0] = '\0';
    size_t sc_off = 0;
    size_t tr_off = 0;
    mgpu_rat_t step_vals[32];
    int n_step_vals = 0;
    char ungrounded_tok[32] = {0};
    mgpu_rat_t last_rat = {0, 0};

    char* umsg = (char*)malloc(16384U);
    char* chunk = (char*)malloc(8192U);
    if (!umsg || !chunk) { free(umsg); free(chunk); return; }

    for (int hop = 0; hop < 7; ++hop) {
        if (sc_off == 0) {
            snprintf(umsg, 16384U, "%s%sProblem: %s%s%s",
                     evidence[0] ? "Context:\n" : "",
                     evidence[0] ? evidence : "",
                     prompt,
                     (audit_hint && audit_hint[0]) ? "\n\nNote (fix previous error): " : "",
                     (audit_hint && audit_hint[0]) ? audit_hint : "");
        } else {
            snprintf(umsg, 16384U,
                     "%s%sProblem: %s%s%s\n\nVerified steps so far (do NOT repeat these steps; continue immediately from the next step and finish with `#### <number>`):\n%s",
                     evidence[0] ? "Context:\n" : "",
                     evidence[0] ? evidence : "",
                     prompt,
                     (audit_hint && audit_hint[0]) ? "\nNote: " : "",
                     (audit_hint && audit_hint[0]) ? audit_hint : "",
                     scratch_out);
        }

        int hit_stop = 0;
        double pp1 = 0.0, tg1 = 0.0;
        (void)mgpu_local_llm_chat_ex(8081, fpu_sys, umsg, 160, temp, ">>",
                                     chunk, 8192U, &hit_stop, &pp1, &tg1);
        if (pp1 > 0 && pp_tps_out) *pp_tps_out = pp1;
        if (tg1 > 0 && tg_tps_out) *tg_tps_out = tg1;

        char* last_open = NULL;
        for (char* p = chunk; (p = strstr(p, "<<")) != NULL; p += 2) {
            if (strstr(p + 2, ">>") == NULL) last_open = p;
        }

        if (last_open != NULL) {
            char* expr_start = last_open + 2;
            char* eq_pos = strchr(expr_start, '=');
            size_t elen = eq_pos ? (size_t)(eq_pos - expr_start) : strlen(expr_start);
            char expr_buf[192];
            if (elen >= sizeof(expr_buf)) elen = sizeof(expr_buf) - 1;
            memcpy(expr_buf, expr_start, elen);
            expr_buf[elen] = '\0';

            double c_t0 = mgpu_now_ms();
            mgpu_rctx_t rctx;
            memset(&rctx, 0, sizeof(rctx));
            rctx.p = expr_buf;
            mgpu_rat_t rval = mgpu_rparse_expr(&rctx);
            *calc_ms_accum += (mgpu_now_ms() - c_t0);

            /* Rechengeist Grounding Check on every literal in `expr_buf` BEFORE recording `rval`! */
            for (int k = 0; k < rctx.nlits; ++k) {
                mgpu_rat_t lv = rctx.lits[k];
                int grounded = 0;
                for (int q = 0; q < qp.nq; ++q) {
                    if (qp.q[q].val.num == lv.num && qp.q[q].val.den == lv.den) {
                        qp.q[q].used = 1;
                        grounded = 1;
                    }
                    if (qp.q[q].val.den == 1 && qp.q[q].val.num > 0 && qp.q[q].val.num < 100) {
                        int64_t comp = 100 - qp.q[q].val.num;
                        mgpu_rat_t cf = mgpu_rat_norm(comp, 100);
                        if ((lv.den == 1 && lv.num == comp) || (lv.num == cf.num && lv.den == cf.den)) {
                            qp.q[q].used = 1;
                            grounded = 1;
                        }
                    }
                }
                for (int s = 0; !grounded && s < n_step_vals; ++s) {
                    if (step_vals[s].num == lv.num && step_vals[s].den == lv.den) grounded = 1;
                }
                if (!grounded && lv.den == 1 && (lv.num == 0 || lv.num == 1 || lv.num == 100)) {
                    grounded = 1;
                }
                if (!grounded) {
                    res_out->ungrounded_count++;
                    if (ungrounded_tok[0] == '\0') mgpu_rat_format(lv, ungrounded_tok, sizeof(ungrounded_tok));
                }
            }

            size_t prefix_len = (size_t)(last_open - chunk);
            if (sc_off + prefix_len + 96 < scratch_cap) {
                memcpy(scratch_out + sc_off, chunk, prefix_len);
                sc_off += prefix_len;
                scratch_out[sc_off] = '\0';
            }

            if (!rctx.err && mgpu_rat_ok(rval)) {
                if (n_step_vals < 32) step_vals[n_step_vals++] = rval;
                char num_s[48];
                mgpu_rat_format(rval, num_s, sizeof(num_s));
                last_rat = rval;
                snprintf(res_out->ans_str, sizeof(res_out->ans_str), "%s", num_s);
                sc_off += (size_t)snprintf(scratch_out + sc_off, scratch_cap - sc_off,
                                           "<<%s = %s>>", expr_buf, num_s);
                tr_off += (size_t)snprintf(res_out->trace + tr_off, sizeof(res_out->trace) - tr_off,
                                           "%s%s = %s", (res_out->steps > 0 ? "; " : ""), expr_buf, num_s);
                res_out->steps++;
            } else {
                sc_off += (size_t)snprintf(scratch_out + sc_off, scratch_cap - sc_off,
                                           "%s>>", last_open);
            }
            continue;
        }

        if (sc_off + strlen(chunk) + 2 < scratch_cap) {
            sc_off += (size_t)snprintf(scratch_out + sc_off, scratch_cap - sc_off,
                                       "%s%s",
                                       (sc_off > 0 && scratch_out[sc_off - 1] != ' ' && chunk[0] != '\n' && chunk[0] != ' ') ? " " : "",
                                       chunk);
        }
        if (strstr(scratch_out, "####") != NULL || !hit_stop) break;
    }

    /* Extract LAST `#### <num>` if emitted, else use last Q64 computed value */
    const char* hashes = NULL;
    for (const char* hp = scratch_out; (hp = strstr(hp, "####")) != NULL; hp += 4) {
        hashes = hp;
    }
    if (hashes) {
        const char* np = hashes + 4;
        while (*np == ' ' || *np == '$') np++;
        mgpu_rat_t parsed_final = mgpu_rat_from_str(np, NULL);
        if (mgpu_rat_ok(parsed_final)) {
            res_out->ans = parsed_final;
            mgpu_rat_format(parsed_final, res_out->ans_str, sizeof(res_out->ans_str));
            res_out->ok = 1;
        }
    }
    if (!res_out->ok && mgpu_rat_ok(last_rat)) {
        res_out->ans = last_rat;
        mgpu_rat_format(last_rat, res_out->ans_str, sizeof(res_out->ans_str));
        res_out->ok = 1;
    }

    /* Run Rechengeist Fail-Closed Grounding + Fit + Sign + Integer Audit (<3 us) */
    double c_t0 = mgpu_now_ms();
    if (res_out->ok) {
        const char* sp = scratch_out;
        while (*sp) {
            if (isdigit((unsigned char)*sp)) {
                const char* ep = NULL;
                mgpu_rat_t sv = mgpu_rat_from_str(sp, &ep);
                if (mgpu_rat_ok(sv) && ep > sp) {
                    for (int q = 0; q < qp.nq; ++q) {
                        if (qp.q[q].val.num == sv.num && qp.q[q].val.den == sv.den) qp.q[q].used = 1;
                    }
                    sp = ep;
                    continue;
                }
            }
            sp++;
        }
        char missing_list[192] = {0};
        size_t moff = 0;
        for (int q = 0; q < qp.nq; ++q) {
            if (qp.q[q].is_core && !qp.q[q].used) {
                res_out->missing_core_count++;
                if (moff + 28 < sizeof(missing_list)) {
                    moff += (size_t)snprintf(missing_list + moff, sizeof(missing_list) - moff,
                                             "%s%s", (moff ? ", " : ""), qp.q[q].raw);
                }
            }
        }
        if (qp.expects_nonneg && res_out->ans.num <= 0) res_out->sign_violation = 1;
        if (qp.expects_integer && res_out->ans.den != 1) res_out->int_violation = 1;

        res_out->score = 100 - res_out->ungrounded_count * 35 - res_out->missing_core_count * 30
                             - res_out->sign_violation * 120 - res_out->int_violation * 40;
        size_t roff = 0;
        if (res_out->ungrounded_count > 0) {
            roff += (size_t)snprintf(res_out->refusal_reason + roff, sizeof(res_out->refusal_reason) - roff,
                                     "do NOT invent number %s (use only numbers from the problem); ", ungrounded_tok);
        }
        if (res_out->sign_violation) {
            roff += (size_t)snprintf(res_out->refusal_reason + roff, sizeof(res_out->refusal_reason) - roff,
                                     "answer must be positive (not %s); ", res_out->ans_str);
        }
        if (res_out->int_violation) {
            roff += (size_t)snprintf(res_out->refusal_reason + roff, sizeof(res_out->refusal_reason) - roff,
                                     "answer must be a whole integer (not %s); ", res_out->ans_str);
        }
        if (res_out->missing_core_count > 0) {
            snprintf(res_out->refusal_reason + roff, sizeof(res_out->refusal_reason) - roff,
                     "you forgot to include given quantity [%s] from the problem!", missing_list);
        }
        res_out->audit_pass = (res_out->ungrounded_count == 0 &&
                               res_out->sign_violation == 0 &&
                               res_out->int_violation == 0 &&
                               res_out->missing_core_count == 0);
    } else {
        res_out->score = -1000;
    }
    *calc_ms_accum += (mgpu_now_ms() - c_t0);
    free(umsg);
    free(chunk);
}

/* ============================================================================
 * Bare-Metal C Agent Pipeline (`POST /api/agent`)
 * ============================================================================ */
static void handle_agent_post(int cfd, const char* body) {
    double t_start = mgpu_now_ms();

    char* prompt = (char*)malloc(12288U);
    char  mode[32];
    char  search_mode[24];
    if (!prompt) {
        const char* err = "{\"ok\":false,\"error\":\"oom\"}";
        send_resp(cfd, 500, "Error", "application/json", err, strlen(err));
        return;
    }

    json_get_str_field(body, "prompt", prompt, 12288U);
    if (!json_get_str_field(body, "mode", mode, sizeof(mode)) || mode[0] == '\0') {
        snprintf(mode, sizeof(mode), "chat");
    }
    /* Default is `phone`: 100% On-Phone Direct BearSSL + Android 13 Mobile Headers (NO Firecrawl!) */
    if (!json_get_str_field(body, "search_mode", search_mode, sizeof(search_mode)) || search_mode[0] == '\0') {
        snprintf(search_mode, sizeof(search_mode), "phone");
    }
    int do_search = json_get_bool_field(body, "search", 1);
    if (strcasecmp(search_mode, "off") == 0) do_search = 0;
    int allow_hosted = mgpu_hosted_enabled() &&
                       (strcasecmp(search_mode, "hosted") == 0 || strcasecmp(search_mode, "firecrawl") == 0);
    int do_reason = json_get_bool_field(body, "reason", 1);

    if (prompt[0] == '\0') {
        free(prompt);
        const char* err = "{\"ok\":false,\"error\":\"empty prompt\"}";
        send_resp(cfd, 400, "Bad Request", "application/json", err, strlen(err));
        return;
    }

    (void)wait_engine_healthy(8081, 25000);

    char* evidence    = (char*)malloc(6144U);
    char* llm_out1    = (char*)malloc(8192U);
    char* llm_out2    = (char*)malloc(8192U);
    char* final_ans   = (char*)malloc(8192U);
    char* reason_txt  = (char*)malloc(8192U);
    char* user_msg    = (char*)malloc(16384U);
    char* tools_json  = (char*)malloc(8192U);
    char* resp_json   = (char*)malloc(49152U);

    if (!evidence || !llm_out1 || !llm_out2 || !final_ans ||
        !reason_txt || !user_msg || !tools_json || !resp_json) {
        free(prompt); free(evidence); free(llm_out1); free(llm_out2);
        free(final_ans); free(reason_txt); free(user_msg); free(tools_json); free(resp_json);
        const char* err = "{\"ok\":false,\"error\":\"oom\"}";
        send_resp(cfd, 500, "Error", "application/json", err, strlen(err));
        return;
    }

    evidence[0] = '\0';
    llm_out1[0] = '\0';
    llm_out2[0] = '\0';
    final_ans[0] = '\0';
    reason_txt[0] = '\0';
    size_t tj_off = 0;
    int n_tools = 0;
    double pp_tps = 0.0, tg_tps = 0.0;

    int is_gsm8k    = (strcasecmp(mode, "gsm8k") == 0);
    int is_simpleqa = (strcasecmp(mode, "simpleqa") == 0);
    int is_mmlu     = (strcasecmp(mode, "mmlu_pro") == 0);
    int is_chat     = (!is_gsm8k && !is_simpleqa && !is_mmlu);
    int is_quant    = is_gsm8k;

    /* ------------------------------------------------------------------------
     * Stage 1: Benchmark Retrieval (`simpleqa` / `mmlu_pro` only).
     * Interactive `chat` mode delegates search decisions + typo-corrected query
     * formulation to the Orchestrator Router in Stage 2D so greetings ("sup whatup")
     * burn 0 wire bytes while factual queries get clean multi-hop retrieval!
     * ------------------------------------------------------------------------ */
    int skip_mmlu_search = is_mmlu && (strstr(prompt, "____") != NULL || strchr(prompt, '$') != NULL || strlen(prompt) > 750);
    if (do_search && !is_chat && !is_gsm8k && !skip_mmlu_search) {
        char q_used[256] = {0};
        double s_ms = mgpu_raw_search_ex(prompt, allow_hosted, q_used, sizeof(q_used), evidence, 6144U);
        char esc_q[512], esc_prev[768], prev_raw[320];
        snprintf(prev_raw, sizeof(prev_raw), "%.*s", 260, evidence[0] ? evidence : "(no matching passage)");
        mgpu_json_escape(q_used, esc_q, sizeof(esc_q));
        mgpu_json_escape(prev_raw, esc_prev, sizeof(esc_prev));
        tj_off += (size_t)snprintf(tools_json + tj_off, 8192U - tj_off,
                                   "%s{\"type\":\"search\",\"provider\":\"%s\",\"query\":\"%s\",\"ms\":%.1f,\"bytes\":%zu,\"preview\":\"%s\"}",
                                   (n_tools++ > 0 ? "," : ""), allow_hosted ? "hosted" : "phone_c",
                                   esc_q, s_ms, strlen(evidence), esc_prev);
    }

    /* ------------------------------------------------------------------------
     * Stage 2A: Exact-Q64 Mid-Stream Rational Engine + Rechengeist Fail-Closed
     *           Grounding, Fit, Sign & Integrality Audit (`mgpu_rechen.h`)
     * ------------------------------------------------------------------------ */
    if (do_reason && is_quant) {
        mgpu_qprofile_t qprof;
        double c_t0 = mgpu_now_ms();
        mgpu_profile_question(prompt, &qprof);
        double calc_total_ms = mgpu_now_ms() - c_t0;

        char best_scratch[6144] = {0};
        mgpu_rechen_res_t best_res;
        int beam_widened = 0;

        /* Pass 1: Greedy (`temp = 0.0`) Exact-Q64 mid-stream evaluation */
        run_rechen_q64_stream_pass(prompt, evidence, NULL, 0.0, &qprof,
                                   best_scratch, sizeof(best_scratch), &best_res,
                                   &calc_total_ms, &pp_tps, &tg_tps);

        /* Fail-Closed Beam Widening: ONLY runs when Pass 1 fails Fit, Sign, or Integrality! */
        if (!best_res.ok || !best_res.audit_pass) {
            beam_widened = 1;
            char cand_scratch[6144] = {0};
            mgpu_rechen_res_t cand_res;
            run_rechen_q64_stream_pass(prompt, evidence, best_res.refusal_reason, 0.30, &qprof,
                                       cand_scratch, sizeof(cand_scratch), &cand_res,
                                       &calc_total_ms, &pp_tps, &tg_tps);
            if (cand_res.ok && (!best_res.ok || cand_res.score > best_res.score)) {
                best_res = cand_res;
                snprintf(best_scratch, sizeof(best_scratch), "%s", cand_scratch);
            }
        }

        if (best_res.ok) {
            char esc_tr[2048], esc_v[128], audit_tag[96];
            snprintf(audit_tag, sizeof(audit_tag), "%s%s",
                     best_res.audit_pass ? "fit-verified" : "partial-fit",
                     beam_widened ? "+beam" : "");
            mgpu_json_escape(best_res.trace, esc_tr, sizeof(esc_tr));
            mgpu_json_escape(best_res.ans_str, esc_v, sizeof(esc_v));
            tj_off += (size_t)snprintf(tools_json + tj_off, 8192U - tj_off,
                                       "%s{\"type\":\"calc\",\"engine\":\"rechen_q64\",\"audit\":\"%s\","
                                       "\"beam\":%d,\"steps\":%d,\"trace\":\"%s\",\"val\":\"%s\",\"ms\":%.4f}",
                                       (n_tools++ > 0 ? "," : ""), audit_tag, beam_widened,
                                       best_res.steps, esc_tr, esc_v, calc_total_ms);
            if (strstr(best_scratch, "####") == NULL && is_gsm8k) {
                snprintf(final_ans, 8192U, "%s\n#### %s", best_scratch, best_res.ans_str);
            } else {
                snprintf(final_ans, 8192U, "%s", best_scratch);
            }
        } else {
            snprintf(final_ans, 8192U, "%s", best_scratch);
        }
        snprintf(reason_txt, 8192U, "%s", best_scratch);
    }
    /* ------------------------------------------------------------------------
     * Stage 2B: SimpleQA Grounded Factual Extraction + Optional 2nd-Hop Search
     * ------------------------------------------------------------------------ */
    else if (is_simpleqa) {
        const char* sqa_sys =
            "Answer the factual question using ONLY the Retrieved Web Evidence.\n"
            "First write `Quote: <matching line from evidence>`, then on a new line write `Final Answer: <exact entity, date, or number only>`.\n"
            "If the evidence is about a completely different topic and lacks the answer, write `SEARCH: <2-4 word entity query>` instead.";

        if (evidence[0]) {
            snprintf(user_msg, 16384U, "Retrieved Web Evidence:\n%s\nQuestion: %s", evidence, prompt);
        } else {
            snprintf(user_msg, 16384U, "Question: %s\nReply with `Final Answer: <exact short answer>`.", prompt);
        }

        (void)mgpu_local_llm_chat(8081, sqa_sys, user_msg, 140, 0.05, llm_out1, 8192U, &pp_tps, &tg_tps);

        const char* srch_cmd = strstr(llm_out1, "SEARCH:");
        if (do_search && srch_cmd && (srch_cmd - llm_out1) < 24) {
            char q2_raw[192] = {0};
            const char* qp = srch_cmd + 7;
            while (*qp == ' ') qp++;
            size_t qi = 0;
            while (*qp && *qp != '\n' && *qp != '\r' && qi + 1 < sizeof(q2_raw)) {
                q2_raw[qi++] = *qp++;
            }
            q2_raw[qi] = '\0';
            if (qi >= 2) {
                char q2_used[256] = {0};
                char* ev2 = (char*)malloc(4096U);
                if (ev2) {
                    double s2_ms = mgpu_raw_search_ex(q2_raw, allow_hosted, q2_used, sizeof(q2_used), ev2, 4096U);
                    char esc_q[512], esc_prev[512], prev_raw[220];
                    snprintf(prev_raw, sizeof(prev_raw), "%.*s", 180, ev2[0] ? ev2 : "(empty)");
                    mgpu_json_escape(q2_used, esc_q, sizeof(esc_q));
                    mgpu_json_escape(prev_raw, esc_prev, sizeof(esc_prev));
                    tj_off += (size_t)snprintf(tools_json + tj_off, 8192U - tj_off,
                                               "%s{\"type\":\"search\",\"provider\":\"%s\",\"query\":\"%s (hop 2)\",\"ms\":%.1f,\"bytes\":%zu,\"preview\":\"%s\"}",
                                               (n_tools++ > 0 ? "," : ""), allow_hosted ? "hosted" : "phone_c",
                                               esc_q, s2_ms, strlen(ev2), esc_prev);
                    snprintf(user_msg, 16384U,
                             "Retrieved Web Evidence (Hop 1 & 2):\n%.2800s\n%.2800s\nQuestion: %s\n"
                             "Give `Evidence Check: ...` then `Final Answer: <exact short answer only>`.",
                             evidence, ev2, prompt);
                    double pp2 = 0.0, tg2 = 0.0;
                    (void)mgpu_local_llm_chat(8081,
                                              "Extract the exact factual answer from the evidence. End with `Final Answer: <exact short entity/date/number>`.",
                                              user_msg, 120, 0.05, llm_out1, 8192U, &pp2, &tg2);
                    if (pp2 > 0) pp_tps = pp2;
                    if (tg2 > 0) tg_tps = tg2;
                    free(ev2);
                }
            }
        }
        snprintf(reason_txt, 8192U, "%s", llm_out1);
        snprintf(final_ans, 8192U, "%s", llm_out1);
    }
    /* ------------------------------------------------------------------------
     * Stage 2C: MMLU-Pro 10-Choice Guided Elimination + C-FPU64 Verification
     * ------------------------------------------------------------------------ */
    else if (is_mmlu) {
        const char* mmlu_sys =
            "You are solving a 10-choice college/graduate exam question (options A through J).\n"
            "1. State the exact formula, theorem, or factual rule (use Reference Evidence if relevant).\n"
            "2. If calculation is needed, write explicit equations `s1 = ...`, `ans = ...` using numbers and `+ - * / ^ sqrt()`.\n"
            "3. Compare carefully against options A-J and end your response with `Final Answer: X` (where X is a single letter A-J).";

        if (evidence[0]) {
            snprintf(user_msg, 16384U, "Reference Evidence:\n%.2000s\n\n%s", evidence, prompt);
        } else {
            snprintf(user_msg, 16384U, "%s", prompt);
        }

        (void)mgpu_local_llm_chat(8081, mmlu_sys, user_msg, 180, 0.05, llm_out1, 8192U, &pp_tps, &tg_tps);

        if (do_reason) {
            char trace[1536] = {0}, val_str[64] = {0};
            double c_t0 = mgpu_now_ms();
            int steps = mgpu_eval_program(llm_out1, trace, sizeof(trace), val_str, sizeof(val_str));
            double c_ms = mgpu_now_ms() - c_t0;
            if (steps > 0 && val_str[0] != '\0') {
                char esc_tr[1536], esc_v[128];
                mgpu_json_escape(trace, esc_tr, sizeof(esc_tr));
                mgpu_json_escape(val_str, esc_v, sizeof(esc_v));
                tj_off += (size_t)snprintf(tools_json + tj_off, 8192U - tj_off,
                                           "%s{\"type\":\"calc\",\"steps\":%d,\"trace\":\"%s\",\"val\":\"%s\",\"ms\":%.4f}",
                                           (n_tools++ > 0 ? "," : ""), steps, esc_tr, esc_v, c_ms);

                snprintf(user_msg, 16384U,
                         "%s\n\n64-bit Hardware C Solver evaluated your equations to: %s (Final computed value = %s).\n"
                         "Which single option letter (A through J) best matches %s? Output ONLY `Final Answer: <letter>`.",
                         prompt, trace, val_str, val_str);
                double pp2 = 0.0, tg2 = 0.0;
                if (mgpu_local_llm_chat(8081, "Select the exact matching option letter A-J.",
                                        user_msg, 24, 0.0, llm_out2, 8192U, &pp2, &tg2) == 0 && llm_out2[0]) {
                    snprintf(final_ans, 8192U, "%s\n[C-FPU64 Verified: %s]\n%s", llm_out1, trace, llm_out2);
                }
            }
        }
        if (final_ans[0] == '\0') {
            snprintf(final_ans, 8192U, "%s", llm_out1);
        }
        snprintf(reason_txt, 8192U, "%s", llm_out1);
    }
    /* ------------------------------------------------------------------------
     * Stage 2D: Zero-Hardcoding Multi-Turn Agentic Loop (`mode == "chat"`, Search-R1 Protocol)
     *   - Zero keyword heuristics, zero prompt-stuffed examples, zero separate router hacks.
     *   - Model natively decides on Turn 1 whether to respond directly (0 wire bytes) or emit
     *     `<search>query</search>`, receives `<tool_response>...</tool_response>` (<= 2.4 KB),
     *     and optionally issues a follow-up `<search>` on Turn 2 before final synthesis.
     * ------------------------------------------------------------------------ */
    else {
        time_t now_t = time(NULL);
        struct tm tm_now;
        localtime_r(&now_t, &tm_now);
        char date_buf[64];
        strftime(date_buf, sizeof(date_buf), "%A, %B %d, %Y", &tm_now);

        char agent_sys[512];
        snprintf(agent_sys, sizeof(agent_sys),
                 "System Clock: %s.\n"
                 "You are MGPU-Edge, a compact local assistant.\n"
                 "Use `web_search` only when external or time-sensitive facts are needed, issuing short atomic entity queries (2-5 words) one hop at a time.\n"
                 "Use `calc` for exact multi-step arithmetic. When no external lookup is needed, reply directly and follow any user formatting rules strictly.",
                 date_buf);

        size_t mcap = 65536U;
        char* msgs_json = (char*)malloc(mcap);
        char* esc_sys   = (char*)malloc(2048U);
        char* esc_usr   = (char*)malloc(16384U);
        char* hop_rsn   = (char*)malloc(8192U);
        char* hop_cnt   = (char*)malloc(8192U);
        if (msgs_json && esc_sys && esc_usr && hop_rsn && hop_cnt) {
            mgpu_json_escape(agent_sys, esc_sys, 2048U);
            mgpu_json_escape(prompt,    esc_usr, 16384U);
            size_t moff = (size_t)snprintf(msgs_json, mcap,
                                           "[{\"role\":\"system\",\"content\":\"%s\"},"
                                           "{\"role\":\"user\",\"content\":\"%s\"}]",
                                           esc_sys, esc_usr);

            size_t rsn_off = 0;
            char seen_sigs[4][240];
            int  n_seen_sigs = 0;
            int  n_calc_calls = 0;
            int  forced_synth = 0;
            memset(seen_sigs, 0, sizeof(seen_sigs));
            reason_txt[0] = '\0';
            final_ans[0]  = '\0';

            for (int hop = 0; hop < 6; ++hop) {
                int hit_search_stop = 0;
                double pp_h = 0.0, tg_h = 0.0;
                char t_name[64] = {0}, t_arg[384] = {0}, t_id[96] = {0};
                const char* active_tools = forced_synth ? NULL : (do_search ? MGPU_NATIVE_TOOLS_JSON : MGPU_CALC_ONLY_TOOLS_JSON);

                (void)mgpu_local_llm_messages_tools_ex(8081, msgs_json, active_tools,
                                                       1024, 0.0, NULL, forced_synth,
                                                       hop_rsn, 8192U, hop_cnt, 8192U,
                                                       t_name, sizeof(t_name),
                                                       t_arg, sizeof(t_arg),
                                                       t_id, sizeof(t_id),
                                                       &hit_search_stop, &pp_h, &tg_h);
                if (pp_h > 0) pp_tps = pp_h;
                if (tg_h > 0) tg_tps = tg_h;

                if (hop_rsn[0] && rsn_off + 128 < 8192U) {
                    rsn_off += (size_t)snprintf(reason_txt + rsn_off, 8192U - rsn_off,
                                                "%s<think>\n%.*s\n</think>\n",
                                                (rsn_off > 0 ? "\n" : ""), 2400, hop_rsn);
                }

                /* 1. Native `calc(expression)` execution via Rechen-Q64 (<1 us, 0 wire bytes) */
                if (strcmp(t_name, "calc") == 0 && t_arg[0] && n_calc_calls < 4 && !forced_synth) {
                    n_calc_calls++;
                    double c_t0 = mgpu_now_ms();
                    char ebuf[256] = {0}, c_res[128] = {0};
                    size_t eo = 0, elen = strlen(t_arg);
                    for (size_t ei = 0; ei < elen && eo + 2 < sizeof(ebuf); ) {
                        unsigned char c0 = (unsigned char)t_arg[ei];
                        if (c0 == 0xC3 && ei + 1 < elen && (unsigned char)t_arg[ei + 1] == 0x97) {
                            ebuf[eo++] = '*'; ei += 2;
                        } else if (c0 == 0xC3 && ei + 1 < elen && (unsigned char)t_arg[ei + 1] == 0xB7) {
                            ebuf[eo++] = '/'; ei += 2;
                        } else if (c0 == 0xE2 && ei + 2 < elen &&
                                   (unsigned char)t_arg[ei + 1] == 0x88 && (unsigned char)t_arg[ei + 2] == 0x92) {
                            ebuf[eo++] = '-'; ei += 3;
                        } else if (c0 == '$' || c0 == ',') {
                            ei++;
                        } else {
                            ebuf[eo++] = (char)c0; ei++;
                        }
                    }
                    ebuf[eo] = '\0';
                    mgpu_rctx_t rctx;
                    memset(&rctx, 0, sizeof(rctx));
                    rctx.p = ebuf;
                    mgpu_rat_t rv = mgpu_rparse_expr(&rctx);
                    if (!rctx.err && mgpu_rat_ok(rv)) {
                        mgpu_rat_format(rv, c_res, sizeof(c_res));
                    } else {
                        char tr_tmp[256] = {0};
                        if (mgpu_eval_program(ebuf, tr_tmp, sizeof(tr_tmp), c_res, sizeof(c_res)) <= 0 || !c_res[0]) {
                            snprintf(c_res, sizeof(c_res), "error: invalid arithmetic expression");
                        }
                    }
                    double c_ms = mgpu_now_ms() - c_t0;
                    char esc_e[384], esc_cr[256], esc_ar[8192], esc_id[128], args_raw[512], esc_args[768];
                    mgpu_json_escape(ebuf, esc_e, sizeof(esc_e));
                    mgpu_json_escape(c_res, esc_cr, sizeof(esc_cr));
                    mgpu_json_escape(hop_rsn, esc_ar, sizeof(esc_ar));
                    mgpu_json_escape(t_id[0] ? t_id : "call_calc", esc_id, sizeof(esc_id));
                    snprintf(args_raw, sizeof(args_raw), "{\"expression\":\"%s\"}", esc_e);
                    mgpu_json_escape(args_raw, esc_args, sizeof(esc_args));

                    tj_off += (size_t)snprintf(tools_json + tj_off, 8192U - tj_off,
                                               "%s{\"type\":\"calc\",\"provider\":\"rechen_q64\",\"steps\":1,\"trace\":\"%s = %s\",\"query\":\"%s = %s\",\"ms\":%.3f,\"bytes\":0,\"preview\":\"%s\"}",
                                               (n_tools++ > 0 ? "," : ""), esc_e, esc_cr, esc_e, esc_cr, c_ms, esc_cr);
                    if (moff > 2 && moff + strlen(esc_ar) + strlen(esc_args) + strlen(esc_cr) + 256U < mcap) {
                        moff -= 1;
                        moff += (size_t)snprintf(msgs_json + moff, mcap - moff,
                                                 ",{\"role\":\"assistant\",\"reasoning_content\":\"%s\",\"content\":\"\","
                                                 "\"tool_calls\":[{\"id\":\"%s\",\"type\":\"function\",\"function\":{\"name\":\"calc\",\"arguments\":\"%s\"}}]}"
                                                 ",{\"role\":\"tool\",\"tool_call_id\":\"%s\",\"name\":\"calc\",\"content\":\"%s\"}]",
                                                 esc_ar, esc_id, esc_args, esc_id, esc_cr);
                        continue;
                    }
                }

                /* 2. Native `web_search(query)` OR legacy `<search>query</search>` execution */
                int is_native_search = (strcmp(t_name, "web_search") == 0 && t_arg[0] != '\0');
                const char* s_open  = (!is_native_search) ? strstr(hop_cnt, "<search>") : NULL;
                const char* s_close = s_open ? strstr(s_open + 8, "</search>") : NULL;

                if (do_search && (is_native_search || (s_open && s_close && s_close > s_open + 8))) {
                    char q_raw[280];
                    if (is_native_search) {
                        snprintf(q_raw, sizeof(q_raw), "%.*s", 275, t_arg);
                    } else {
                        size_t qlen = (size_t)(s_close - (s_open + 8));
                        if (qlen >= sizeof(q_raw)) qlen = sizeof(q_raw) - 1;
                        memcpy(q_raw, s_open + 8, qlen);
                        q_raw[qlen] = '\0';
                    }
                    char* qs = q_raw;
                    while (*qs == ' ' || *qs == '\n' || *qs == '\r' || *qs == '\t') qs++;
                    size_t qslen = strlen(qs);
                    while (qslen > 0 && (qs[qslen - 1] == ' ' || qs[qslen - 1] == '\n' || qs[qslen - 1] == '\r')) {
                        qs[--qslen] = '\0';
                    }

                    char q_sig[240] = {0};
                    mgpu_query_bag_sig(qs, q_sig, sizeof(q_sig));
                    int is_dup = 0;
                    for (int si = 0; si < n_seen_sigs; ++si) {
                        if (q_sig[0] && strcmp(seen_sigs[si], q_sig) == 0) {
                            is_dup = 1;
                            break;
                        }
                    }

                    if (qslen >= 2 && !is_dup && n_seen_sigs < 3 && !forced_synth) {
                        snprintf(seen_sigs[n_seen_sigs++], sizeof(seen_sigs[0]), "%s", q_sig[0] ? q_sig : qs);
                        char q_used[256] = {0};
                        char* hop_ev = (char*)malloc(4096U);
                        char* esc_ar = (char*)malloc(8192U);
                        char* esc_ac = (char*)malloc(1024U);
                        char* esc_tr = (char*)malloc(8192U);
                        if (hop_ev && esc_ar && esc_ac && esc_tr) {
                            hop_ev[0] = '\0';
                            double s_ms = mgpu_raw_search_ex(qs, allow_hosted, q_used, sizeof(q_used), hop_ev, 4096U);
                            /* Clamp strictly to <= 2400 bytes on clean word boundary */
                            if (strlen(hop_ev) > 2400U) {
                                size_t cut = 2400U;
                                while (cut > 2200U && hop_ev[cut] != ' ' && hop_ev[cut] != '\n') cut--;
                                hop_ev[cut] = '\0';
                            }

                            char esc_q[512], esc_prev[768], prev_raw[300];
                            snprintf(prev_raw, sizeof(prev_raw), "%.*s", 240, hop_ev[0] ? hop_ev : "(no matching passage)");
                            mgpu_json_escape(q_used[0] ? q_used : qs, esc_q, sizeof(esc_q));
                            mgpu_json_escape(prev_raw, esc_prev, sizeof(esc_prev));
                            tj_off += (size_t)snprintf(tools_json + tj_off, 8192U - tj_off,
                                                       "%s{\"type\":\"search\",\"provider\":\"%s\",\"query\":\"%s%s\",\"ms\":%.1f,\"bytes\":%zu,\"preview\":\"%s\"}",
                                                       (n_tools++ > 0 ? "," : ""), allow_hosted ? "hosted" : "phone_c",
                                                       esc_q, (n_seen_sigs > 1 ? " (hop 2)" : ""), s_ms, strlen(hop_ev), esc_prev);

                            char act_tag[320];
                            snprintf(act_tag, sizeof(act_tag), "<search>%s</search>", qs);
                            if (rsn_off + strlen(act_tag) + 8 < 8192U) {
                                rsn_off += (size_t)snprintf(reason_txt + rsn_off, 8192U - rsn_off, "%s\n", act_tag);
                            }

                            mgpu_json_escape(hop_rsn, esc_ar, 8192U);
                            if (is_native_search) {
                                char esc_qs[512], args_raw[640], esc_id[128];
                                mgpu_json_escape(qs, esc_qs, sizeof(esc_qs));
                                snprintf(args_raw, sizeof(args_raw), "{\"query\":\"%s\"}", esc_qs);
                                mgpu_json_escape(args_raw, esc_ac, 1024U);
                                mgpu_json_escape(hop_ev[0] ? hop_ev : "(no matching passage found)", esc_tr, 8192U);
                                mgpu_json_escape(t_id[0] ? t_id : "call_search", esc_id, sizeof(esc_id));
                                if (moff > 2 && moff + strlen(esc_ar) + strlen(esc_ac) + strlen(esc_tr) + 256U < mcap) {
                                    moff -= 1;
                                    moff += (size_t)snprintf(msgs_json + moff, mcap - moff,
                                                             ",{\"role\":\"assistant\",\"reasoning_content\":\"%s\",\"content\":\"\","
                                                             "\"tool_calls\":[{\"id\":\"%s\",\"type\":\"function\",\"function\":{\"name\":\"web_search\",\"arguments\":\"%s\"}}]}"
                                                             ",{\"role\":\"tool\",\"tool_call_id\":\"%s\",\"name\":\"web_search\",\"content\":\"%s\"}]",
                                                             esc_ar, esc_id, esc_ac, esc_id, esc_tr);
                                }
                            } else {
                                char tool_wrap[2600];
                                snprintf(tool_wrap, sizeof(tool_wrap),
                                         "<tool_response>\n%s\n</tool_response>",
                                         hop_ev[0] ? hop_ev : "(no matching passage found)");
                                mgpu_json_escape(act_tag,   esc_ac, 1024U);
                                mgpu_json_escape(tool_wrap, esc_tr, 8192U);
                                if (moff > 2 && moff + strlen(esc_ar) + strlen(esc_ac) + strlen(esc_tr) + 160U < mcap) {
                                    moff -= 1;
                                    moff += (size_t)snprintf(msgs_json + moff, mcap - moff,
                                                             ",{\"role\":\"assistant\",\"reasoning_content\":\"%s\",\"content\":\"%s\"}"
                                                             ",{\"role\":\"user\",\"content\":\"%s\"}]",
                                                             esc_ar, esc_ac, esc_tr);
                                }
                            }
                            free(hop_ev); free(esc_ar); free(esc_ac); free(esc_tr);
                            continue;
                        }
                        free(hop_ev); free(esc_ar); free(esc_ac); free(esc_tr);
                    } else if (!forced_synth) {
                        /* Search budget exhausted or duplicate query bag: disable tools on next turn for clean synthesis */
                        forced_synth = 1;
                        continue;
                    }
                }

                /* Final answer turn: strip any residual `<search>...</search>` or `<tool_call>...</tool_call>` anywhere in text */
                const char* clean_p = strstr(hop_cnt, "</think>");
                clean_p = clean_p ? (clean_p + 8) : hop_cnt;
                char* scrubbed = (char*)malloc(8192U);
                if (scrubbed) {
                    size_t so = 0;
                    const char* sp = clean_p;
                    while (*sp && so + 2 < 8192U) {
                        if (strncmp(sp, "<tool_call>", 11) == 0) {
                            const char* cl = strstr(sp + 11, "</tool_call>");
                            sp = cl ? (cl + 12) : (sp + strlen(sp));
                            continue;
                        }
                        if (strncmp(sp, "<search>", 8) == 0) {
                            const char* cl = strstr(sp + 8, "</search>");
                            sp = cl ? (cl + 9) : (sp + strlen(sp));
                            continue;
                        }
                        scrubbed[so++] = *sp++;
                    }
                    scrubbed[so] = '\0';
                    const char* trm = scrubbed;
                    while (*trm == '\n' || *trm == '\r' || *trm == ' ') trm++;
                    size_t tlen_s = strlen(trm);
                    while (tlen_s > 0 && (trm[tlen_s - 1] == '\n' || trm[tlen_s - 1] == '\r' || trm[tlen_s - 1] == ' ')) tlen_s--;
                    if (tlen_s == 0 && !forced_synth) {
                        free(scrubbed);
                        forced_synth = 1;
                        continue;
                    }
                    if (tlen_s > 0) {
                        snprintf(final_ans, 8192U, "%.*s", (int)tlen_s, trm);
                    } else {
                        snprintf(final_ans, 8192U, "%s", "The retrieved 2.4 KB excerpts did not contain enough information to answer definitively.");
                    }
                    free(scrubbed);
                }
                if (rsn_off + strlen(final_ans) + 4 < 8192U) {
                    rsn_off += (size_t)snprintf(reason_txt + rsn_off, 8192U - rsn_off, "%s", final_ans);
                }
                break;
            }
        }
        free(msgs_json); free(esc_sys); free(esc_usr); free(hop_rsn); free(hop_cnt);

        /* Sub-microsecond Rechen-Q64 inline `<<expr = ...>>` rational audit & exact correction */
        if (do_reason && strstr(final_ans, "<<") != NULL) {
            char* fixed_ans = (char*)malloc(8192U);
            char q64_trace[1536] = {0}, q64_last[64] = {0};
            if (fixed_ans) {
                double c_t0 = mgpu_now_ms();
                size_t f_off = 0, t_off = 0;
                int q_steps = 0;
                const char* cur = final_ans;
                while (*cur && f_off + 96 < 8192U) {
                    const char* op = strstr(cur, "<<");
                    const char* cl = op ? strstr(op + 2, ">>") : NULL;
                    if (!op || !cl) {
                        size_t rem = strlen(cur);
                        if (f_off + rem >= 8192U) rem = 8191U - f_off;
                        memcpy(fixed_ans + f_off, cur, rem);
                        f_off += rem;
                        break;
                    }
                    size_t plen = (size_t)(op - cur);
                    if (f_off + plen < 8192U) {
                        memcpy(fixed_ans + f_off, cur, plen);
                        f_off += plen;
                    }
                    const char* es = op + 2;
                    const char* eq = memchr(es, '=', (size_t)(cl - es));
                    size_t elen = eq ? (size_t)(eq - es) : (size_t)(cl - es);
                    char ebuf[192];
                    size_t eo = 0;
                    for (size_t ei = 0; ei < elen && eo + 2 < sizeof(ebuf); ) {
                        unsigned char c0 = (unsigned char)es[ei];
                        if (c0 == 0xC3 && ei + 1 < elen && (unsigned char)es[ei + 1] == 0x97) {
                            ebuf[eo++] = '*'; ei += 2; /* UTF-8 '×' */
                        } else if (c0 == 0xC3 && ei + 1 < elen && (unsigned char)es[ei + 1] == 0xB7) {
                            ebuf[eo++] = '/'; ei += 2; /* UTF-8 '÷' */
                        } else if (c0 == 0xE2 && ei + 2 < elen &&
                                   (unsigned char)es[ei + 1] == 0x88 && (unsigned char)es[ei + 2] == 0x92) {
                            ebuf[eo++] = '-'; ei += 3; /* UTF-8 '−' */
                        } else if (c0 == '$' || c0 == ',') {
                            ei++;
                        } else {
                            ebuf[eo++] = (char)c0; ei++;
                        }
                    }
                    ebuf[eo] = '\0';
                    mgpu_rctx_t rctx;
                    memset(&rctx, 0, sizeof(rctx));
                    rctx.p = ebuf;
                    mgpu_rat_t rv = mgpu_rparse_expr(&rctx);
                    if (!rctx.err && mgpu_rat_ok(rv)) {
                        mgpu_rat_format(rv, q64_last, sizeof(q64_last));
                        f_off += (size_t)snprintf(fixed_ans + f_off, 8192U - f_off, "<<%s = %s>>", ebuf, q64_last);
                        t_off += (size_t)snprintf(q64_trace + t_off, sizeof(q64_trace) - t_off,
                                                  "%s%s = %s", (q_steps > 0 ? "; " : ""), ebuf, q64_last);
                        q_steps++;
                    } else {
                        size_t raw_l = (size_t)((cl + 2) - op);
                        memcpy(fixed_ans + f_off, op, raw_l);
                        f_off += raw_l;
                    }
                    cur = cl + 2;
                }
                fixed_ans[f_off] = '\0';
                double c_ms = mgpu_now_ms() - c_t0;
                if (q_steps > 0) {
                    snprintf(final_ans, 8192U, "%s", fixed_ans);
                    char esc_tr[1536], esc_v[128];
                    mgpu_json_escape(q64_trace, esc_tr, sizeof(esc_tr));
                    mgpu_json_escape(q64_last, esc_v, sizeof(esc_v));
                    tj_off += (size_t)snprintf(tools_json + tj_off, 8192U - tj_off,
                                               "%s{\"type\":\"calc\",\"engine\":\"rechen_q64\",\"audit\":\"inline-q64\","
                                               "\"steps\":%d,\"trace\":\"%s\",\"val\":\"%s\",\"ms\":%.4f}",
                                               (n_tools++ > 0 ? "," : ""), q_steps, esc_tr, esc_v, c_ms);
                }
                free(fixed_ans);
            }
        }
    }

    double total_ms = mgpu_now_ms() - t_start;
    char* esc_ans = (char*)malloc(16384U);
    char* esc_rsn = (char*)malloc(16384U);
    if (esc_ans && esc_rsn) {
        mgpu_json_escape(final_ans, esc_ans, 16384U);
        mgpu_json_escape(reason_txt, esc_rsn, 16384U);
        int jlen = snprintf(resp_json, 49152U,
                            "{\"ok\":true,\"model\":\"%s\",\"answer\":\"%s\",\"reasoning\":\"%s\","
                            "\"tools\":[%s],\"prefill_tps\":%.1f,\"decode_tps\":%.1f,\"total_ms\":%.1f}",
                            g_active_model, esc_ans, esc_rsn,
                            n_tools > 0 ? tools_json : "",
                            pp_tps, tg_tps, total_ms);
        send_resp(cfd, 200, "OK", "application/json; charset=utf-8", resp_json, (size_t)jlen);
    } else {
        const char* err = "{\"ok\":false,\"error\":\"oom_encode\"}";
        send_resp(cfd, 500, "Error", "application/json", err, strlen(err));
    }

    free(esc_ans); free(esc_rsn);
    free(prompt); free(evidence); free(llm_out1); free(llm_out2);
    free(final_ans); free(reason_txt); free(user_msg); free(tools_json); free(resp_json);
}

static void handle_client(int cfd) {
    char* req = (char*)malloc(32768U);
    if (!req) return;
    ssize_t n = read_full_http_req(cfd, req, 32768U);
    if (n <= 0) { free(req); return; }

    if (strncmp(req, "OPTIONS ", 8) == 0) {
        send_resp(cfd, 204, "No Content", "text/plain", "", 0);
        free(req);
        return;
    }

    if (strncmp(req, "GET /api/status", 15) == 0) {
        check_child_alive();
        char p_ink2b[512], p_ink[512], p_q35[512], p_qwen[512], p_olmoe[512];
        snprintf(p_ink2b, sizeof(p_ink2b), "%s/inkling-2-distill-qwen3.5-2b-q4_k_m.gguf", mgpu_data_dir());
        snprintf(p_ink,   sizeof(p_ink),   "%s/inkling-2-distill-qwen3.5-0.8b-q4_k_m.gguf", mgpu_data_dir());
        snprintf(p_q35,   sizeof(p_q35),   "%s/qwen3.5-0.8b-base-q4_k_m.gguf", mgpu_data_dir());
        snprintf(p_qwen,  sizeof(p_qwen),  "%s/qwen2.5-0.5b-q8_0.gguf", mgpu_data_dir());
        snprintf(p_olmoe, sizeof(p_olmoe), "%s/olmoe-1b-7b-q4_k_m.gguf", mgpu_data_dir());
        int has_ink2b = (access(p_ink2b, R_OK) == 0);
        int has_ink   = (access(p_ink, R_OK) == 0);
        int has_q35   = (access(p_q35, R_OK) == 0);
        int has_qwen  = (access(p_qwen, R_OK) == 0);
        int has_olmoe = (access(p_olmoe, R_OK) == 0);
        int has_mali  = (access("/dev/mali0", R_OK | W_OK) == 0);
        char json[896];
        int jlen = snprintf(json, sizeof(json),
                            "{\"ok\":true,\"active_model\":\"%s\",\"engine_pid\":%d,"
                            "\"engine_port\":8081,\"mali_split\":%d,\"mali0_rw\":%s,"
                            "\"raw_tools\":true,\"rechen_q64\":true,"
                            "\"mem_avail_mb\":%ld,\"temp_c\":%.1f,"
                            "\"models\":{\"inkling2b\":%s,\"inkling\":%s,\"qwen35\":%s,\"qwen\":%s,\"olmoe\":%s}}",
                            g_active_model, (int)g_child_pid,
                            g_mali_split, has_mali ? "true" : "false",
                            read_mem_avail_mb(), read_batt_temp_c(),
                            has_ink2b ? "true" : "false",
                            has_ink ? "true" : "false",
                            has_q35 ? "true" : "false",
                            has_qwen ? "true" : "false",
                            has_olmoe ? "true" : "false");
        send_resp(cfd, 200, "OK", "application/json; charset=utf-8", json, (size_t)jlen);
        free(req);
        return;
    }

    const char* body = strstr(req, "\r\n\r\n");
    body = body ? (body + 4) : req;

    if (strncmp(req, "POST /api/select", 16) == 0) {
        const char* target = "qwen";
        if (strstr(body, "inkling2b"))     target = "inkling2b";
        else if (strstr(body, "inkling"))   target = "inkling";
        else if (strstr(body, "qwen35_2b")) target = "qwen35_2b";
        else if (strstr(body, "qwen35"))    target = "qwen35";
        else if (strstr(body, "olmoe"))     target = "olmoe";
        int split = 0;
        const char* sp = strstr(body, "\"split\":");
        if (sp) split = atoi(sp + 8);
        if (split < 0) split = 0;
        if (split > 100) split = 100;

        int rc = start_model(target, split);
        char json[256];
        int jlen = snprintf(json, sizeof(json),
                            "{\"ok\":%s,\"active_model\":\"%s\",\"mali_split\":%d,\"engine_port\":8081}",
                            (rc == 0) ? "true" : "false", g_active_model, g_mali_split);
        send_resp(cfd, (rc == 0) ? 200 : 500, (rc == 0) ? "OK" : "Error",
                  "application/json; charset=utf-8", json, (size_t)jlen);
        free(req);
        return;
    }

    if (strncmp(req, "POST /api/calc", 14) == 0) {
        char expr[2048] = {0};
        if (json_get_str_field(body, "expr", expr, sizeof(expr)) && expr[0]) {
            char val[64] = {0}, esc_val[128] = {0}, ejson[256];
            int ok = mgpu_rechen_eval_expr_str(expr, val, sizeof(val));
            if (ok) mgpu_json_escape(val, esc_val, sizeof(esc_val));
            int elen = snprintf(ejson, sizeof(ejson), "{\"ok\":%s,\"val\":\"%s\"}",
                                ok ? "true" : "false", ok ? esc_val : "");
            send_resp(cfd, 200, "OK", "application/json; charset=utf-8", ejson, (size_t)elen);
            free(req);
            return;
        }
        char code[4096], q_txt[2048] = {0}, esc_tr[2048], esc_v[128], json[3072];
        if (!json_get_str_field(body, "code", code, sizeof(code))) {
            snprintf(code, sizeof(code), "%s", body);
        }
        json_get_str_field(body, "question", q_txt, sizeof(q_txt));
        mgpu_qprofile_t qp;
        double t0 = mgpu_now_ms();
        mgpu_profile_question(q_txt, &qp);
        mgpu_rechen_res_t rres;
        mgpu_rechen_solve_and_audit(q_txt, &qp, code, &rres);
        double dt_ms = mgpu_now_ms() - t0;
        mgpu_json_escape(rres.trace, esc_tr, sizeof(esc_tr));
        mgpu_json_escape(rres.ans_str, esc_v, sizeof(esc_v));
        int jlen = snprintf(json, sizeof(json),
                            "{\"ok\":%s,\"audit_pass\":%s,\"steps\":%d,\"trace\":\"%s\",\"val\":\"%s\",\"ms\":%.5f}",
                            rres.ok ? "true" : "false", rres.audit_pass ? "true" : "false",
                            rres.steps, esc_tr, esc_v, dt_ms);
        send_resp(cfd, 200, "OK", "application/json; charset=utf-8", json, (size_t)jlen);
        free(req);
        return;
    }

    if (strncmp(req, "POST /api/search", 16) == 0) {
        char q[512] = {0}, sm[24] = {0}, q_used[256] = {0};
        json_get_str_field(body, "q", q, sizeof(q));
        json_get_str_field(body, "search_mode", sm, sizeof(sm));
        int allow_h = mgpu_hosted_enabled() &&
                      (strcasecmp(sm, "hosted") == 0 || strcasecmp(sm, "firecrawl") == 0);
        char* ev = (char*)malloc(6144U);
        char* esc_ev = (char*)malloc(12288U);
        char* json = (char*)malloc(14336U);
        if (ev && esc_ev && json) {
            double ms = mgpu_raw_search_ex(q, allow_h, q_used, sizeof(q_used), ev, 6144U);
            char esc_q[512];
            mgpu_json_escape(q_used, esc_q, sizeof(esc_q));
            mgpu_json_escape(ev, esc_ev, 12288U);
            int jlen = snprintf(json, 14336U,
                                "{\"ok\":true,\"provider\":\"%s\",\"query\":\"%s\",\"ms\":%.1f,\"evidence\":\"%s\"}",
                                allow_h ? "hosted" : "phone_c", esc_q, ms, esc_ev);
            send_resp(cfd, 200, "OK", "application/json; charset=utf-8", json, (size_t)jlen);
        }
        free(ev); free(esc_ev); free(json);
        free(req);
        return;
    }

    if (strncmp(req, "POST /api/agent", 15) == 0) {
        handle_agent_post(cfd, body);
        free(req);
        return;
    }

    if (strncmp(req, "GET /manifest.json", 18) == 0) {
        char mpath[512];
        snprintf(mpath, sizeof(mpath), "%s/manifest.json", mgpu_webui_dir());
        serve_file(cfd, mpath, "application/manifest+json");
        free(req);
        return;
    }

    char ipath[512];
    snprintf(ipath, sizeof(ipath), "%s/index.html", mgpu_webui_dir());
    serve_file(cfd, ipath, "text/html; charset=utf-8");
    free(req);
}

static void* client_worker(void* arg) {
    int cfd = (int)(intptr_t)arg;
    handle_client(cfd);
    close(cfd);
    return NULL;
}

static void on_term(int sig) {
    (void)sig;
    pthread_mutex_lock(&g_proc_mu);
    stop_child_locked();
    pthread_mutex_unlock(&g_proc_mu);
    _exit(0);
}

int main(int argc, char** argv) {
    int port = (argc > 1) ? atoi(argv[1]) : 8080;
    signal(SIGHUP,  SIG_IGN);
    signal(SIGPIPE, SIG_IGN);
    signal(SIGTERM, on_term);
    signal(SIGINT,  on_term);

    int sfd = socket(AF_INET, SOCK_STREAM, 0);
    if (sfd < 0) return 1;
    int one = 1;
    setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family      = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port        = htons((uint16_t)port);

    if (bind(sfd, (struct sockaddr*)&addr, sizeof(addr)) < 0) return 1;
    if (listen(sfd, 32) < 0) return 1;

    if (start_model("inkling2b", 0) != 0) {
        if (start_model("inkling", 0) != 0) {
            if (start_model("qwen35", 0) != 0) {
                start_model("qwen", 0);
            }
        }
    }

    for (;;) {
        int cfd = accept(sfd, NULL, NULL);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            usleep(10000);
            continue;
        }
        pthread_t th;
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
        if (pthread_create(&th, &attr, client_worker, (void*)(intptr_t)cfd) != 0) {
            handle_client(cfd);
            close(cfd);
        }
        pthread_attr_destroy(&attr);
    }
}
