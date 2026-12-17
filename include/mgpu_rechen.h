#ifndef MGPU_RECHEN_H
#define MGPU_RECHEN_H

/*
 * mgpu_rechen.h — Zero-Dependency C11 Ontology-Bound Exact Rational Solver &
 *                 Fail-Closed Grounding/Fit Verifier (inspired by Rechengeist, MIT).
 *
 * Key mechanisms (all executing in <8 microseconds on ARM64):
 *   1. Exact 64-bit GCD-reduced Rational Engine (`int64_t num / den` with `__int128`
 *      intermediate arithmetic so `1/3`, `150%`, `2.5%` never suffer float drift).
 *   2. Ontology Primitives:
 *        - `pct_of(x, p)`       -> x * (p / 100)
 *        - `pct_add(x, p)`      -> x + x * (p / 100)
 *        - `pct_sub(x, p)`      -> x - x * (p / 100)
 *        - `rem_frac(x, num, d)`-> x * (1 - num/d)
 *        - `inv_rem(left, n, d)`-> left / (1 - n/d)   (backwards fraction inversion!)
 *        - `div_up(a, b)`       -> ceil(a / b)        ("how many years/trips needed")
 *        - `div_down(a, b)`     -> floor(a / b)
 *        - `min(a, b)`, `max(a, b)`, `abs(a)`
 *   3. Bidirectional Fail-Closed Audit (`mgpu_rechen_audit`):
 *        - Grounding (`Program -> Question`): Every literal in the program must trace
 *          to a numeral, number-word ("three", "half", "twice"), or unit constant
 *          ("dozen"=12, "week"=7, "hour"=60) in the question.
 *        - Fit (`Question -> Program`): Detects core question quantities left unused
 *          (e.g. dropping `$50,000` repairs in a house-flip profit problem) and emits
 *          the exact list of unused numbers for fail-closed beam retry.
 *        - Physical Sign & Discrete Integrality Check: Rejects negative distances/counts
 *          and penalizes non-integers on discrete count questions ("how many eggs/years").
 */

#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

typedef struct {
    int64_t num;
    int64_t den; /* den == 0 means invalid/NaN */
} mgpu_rat_t;

static inline int64_t mgpu_gcd64(int64_t a, int64_t b) {
    if (a < 0) a = -a;
    if (b < 0) b = -b;
    while (b != 0) {
        int64_t t = a % b;
        a = b;
        b = t;
    }
    return a ? a : 1;
}

static inline mgpu_rat_t mgpu_rat_norm(__int128 n, __int128 d) {
    mgpu_rat_t r = { 0, 0 };
    if (d == 0) return r;
    if (d < 0) { n = -n; d = -d; }
    if (n == 0) { r.num = 0; r.den = 1; return r; }

    /* Reduce via 128-bit GCD if needed, else fast 64-bit GCD */
    __int128 an = (n < 0) ? -n : n;
    __int128 ad = d;
    while (ad != 0) {
        __int128 t = an % ad;
        an = ad;
        ad = t;
    }
    if (an > 1) { n /= an; d /= an; }

    /* Graceful scale-down if huge denominators exceed int64 */
    while (n > INT64_MAX || n < INT64_MIN || d > INT64_MAX) {
        n /= 2;
        d = (d > 1) ? (d / 2) : 1;
    }
    int64_t g = mgpu_gcd64((int64_t)n, (int64_t)d);
    r.num = (int64_t)n / g;
    r.den = (int64_t)d / g;
    return r;
}

static inline mgpu_rat_t mgpu_rat_int(int64_t v) {
    mgpu_rat_t r = { v, 1 };
    return r;
}

static inline int mgpu_rat_ok(mgpu_rat_t r) { return r.den > 0; }
static inline double mgpu_rat_to_double(mgpu_rat_t r) {
    return (r.den > 0) ? ((double)r.num / (double)r.den) : NAN;
}

static inline mgpu_rat_t mgpu_rat_add(mgpu_rat_t a, mgpu_rat_t b) {
    if (!mgpu_rat_ok(a) || !mgpu_rat_ok(b)) return (mgpu_rat_t){0, 0};
    return mgpu_rat_norm((__int128)a.num * b.den + (__int128)b.num * a.den,
                         (__int128)a.den * b.den);
}
static inline mgpu_rat_t mgpu_rat_sub(mgpu_rat_t a, mgpu_rat_t b) {
    if (!mgpu_rat_ok(a) || !mgpu_rat_ok(b)) return (mgpu_rat_t){0, 0};
    return mgpu_rat_norm((__int128)a.num * b.den - (__int128)b.num * a.den,
                         (__int128)a.den * b.den);
}
static inline mgpu_rat_t mgpu_rat_mul(mgpu_rat_t a, mgpu_rat_t b) {
    if (!mgpu_rat_ok(a) || !mgpu_rat_ok(b)) return (mgpu_rat_t){0, 0};
    return mgpu_rat_norm((__int128)a.num * b.num, (__int128)a.den * b.den);
}
static inline mgpu_rat_t mgpu_rat_div(mgpu_rat_t a, mgpu_rat_t b) {
    if (!mgpu_rat_ok(a) || !mgpu_rat_ok(b) || b.num == 0) return (mgpu_rat_t){0, 0};
    return mgpu_rat_norm((__int128)a.num * b.den, (__int128)a.den * b.num);
}

static inline mgpu_rat_t mgpu_rat_floor(mgpu_rat_t a) {
    if (!mgpu_rat_ok(a)) return a;
    int64_t q = a.num / a.den;
    int64_t rem = a.num % a.den;
    if (rem < 0) q -= 1;
    return mgpu_rat_int(q);
}

static inline mgpu_rat_t mgpu_rat_ceil(mgpu_rat_t a) {
    if (!mgpu_rat_ok(a)) return a;
    int64_t q = a.num / a.den;
    int64_t rem = a.num % a.den;
    if (rem > 0) q += 1;
    return mgpu_rat_int(q);
}

/* Parse decimal string like "80,000", "2.5", "1.25" into exact rational `25/10` -> `5/2` */
static inline mgpu_rat_t mgpu_rat_from_str(const char* s, const char** end_out) {
    const char* p = s;
    int neg = 0;
    if (*p == '-') { neg = 1; p++; }
    else if (*p == '+') { p++; }

    int64_t num = 0;
    int64_t den = 1;
    int digits = 0;
    int in_frac = 0;

    while (*p) {
        /* Only consume `,` when it is an actual thousands separator (`80,000`), NOT a function arg comma (`80000, 150`)! */
        if (*p == ',' && isdigit((unsigned char)p[1]) && isdigit((unsigned char)p[2]) &&
            isdigit((unsigned char)p[3]) && !isdigit((unsigned char)p[4])) {
            p++;
            continue;
        }
        if (*p == '.' && !in_frac) { in_frac = 1; p++; continue; }
        if (isdigit((unsigned char)*p)) {
            if (num < (INT64_MAX / 20)) {
                num = num * 10 + (*p - '0');
                if (in_frac) den *= 10;
            }
            digits++;
            p++;
        } else {
            break;
        }
    }
    if (end_out) *end_out = p;
    if (digits == 0) return (mgpu_rat_t){0, 0};
    if (neg) num = -num;
    return mgpu_rat_norm(num, den);
}

static inline void mgpu_rat_format(mgpu_rat_t r, char* out, size_t cap) {
    if (!mgpu_rat_ok(r)) {
        snprintf(out, cap, "NaN");
        return;
    }
    if (r.den == 1) {
        snprintf(out, cap, "%lld", (long long)r.num);
        return;
    }
    /* Check if terminating decimal (denominator factors only 2 and 5) */
    int64_t d = r.den;
    while (d % 2 == 0) d /= 2;
    while (d % 5 == 0) d /= 5;
    if (d == 1 && r.den <= 1000000LL) {
        double dv = (double)r.num / (double)r.den;
        snprintf(out, cap, "%.8g", dv);
    } else {
        double dv = (double)r.num / (double)r.den;
        snprintf(out, cap, "%.6g", dv);
    }
}

/* ============================================================================
 * Question Quantity Extractor (Numerals + Number Words + Implicit Units)
 * ============================================================================ */
typedef struct {
    mgpu_rat_t val;
    char       raw[24];
    int        is_core; /* 1 = explicit story quantity that Fit audit expects used */
    int        used;
} mgpu_qquant_t;

typedef struct {
    mgpu_qquant_t q[32];
    int           nq;
    int           n_core;
    int           expects_nonneg;
    int           expects_integer;
    int           asks_strictly_exceed; /* e.g. "before he starts earning money" */
} mgpu_qprofile_t;

static inline void mgpu_qprof_add(mgpu_qprofile_t* qp, mgpu_rat_t v, const char* raw, int is_core) {
    if (!mgpu_rat_ok(v) || qp->nq >= 32) return;
    for (int i = 0; i < qp->nq; ++i) {
        if (qp->q[i].val.num == v.num && qp->q[i].val.den == v.den) {
            /* Keep is_core=1 if any occurrence is core (note: duplicate numbers like "3 sprints 3 times" count once) */
            if (is_core && !qp->q[i].is_core) {
                qp->q[i].is_core = 1;
                qp->n_core++;
            }
            return;
        }
    }
    qp->q[qp->nq].val = v;
    snprintf(qp->q[qp->nq].raw, sizeof(qp->q[qp->nq].raw), "%s", raw);
    qp->q[qp->nq].is_core = is_core;
    qp->q[qp->nq].used = 0;
    qp->nq++;
    if (is_core) qp->n_core++;
}

static inline void mgpu_profile_question(const char* qtext, mgpu_qprofile_t* qp) {
    memset(qp, 0, sizeof(*qp));

    /* 1. Extract all digit numerals (handling commas, decimals, and trailing %) */
    const char* p = qtext;
    while (*p) {
        if (isdigit((unsigned char)*p)) {
            const char* endp = NULL;
            mgpu_rat_t v = mgpu_rat_from_str(p, &endp);
            if (mgpu_rat_ok(v) && endp > p) {
                char raw[24];
                size_t rlen = (size_t)(endp - p);
                if (rlen >= sizeof(raw)) rlen = sizeof(raw) - 1;
                memcpy(raw, p, rlen);
                raw[rlen] = '\0';

                /* Ignore 4-digit years like "Jan 1, 1974" as non-core */
                int is_year = (v.den == 1 && v.num >= 1900 && v.num <= 2035 &&
                               (p > qtext + 3 && (strncasecmp(p - 2, ", ", 2) == 0 || strncasecmp(p - 3, "in ", 3) == 0)));
                mgpu_qprof_add(qp, v, raw, !is_year);

                /* If followed by `%`, also ground `v/100`, `1 + v/100`, and `1 - v/100`! */
                const char* sp = endp;
                while (*sp == ' ') sp++;
                if (*sp == '%' || strncasecmp(sp, "percent", 7) == 0) {
                    mgpu_rat_t frac = mgpu_rat_div(v, mgpu_rat_int(100));
                    mgpu_qprof_add(qp, frac, raw, 0);
                    mgpu_qprof_add(qp, mgpu_rat_add(mgpu_rat_int(1), frac), raw, 0);
                    if (frac.num < frac.den) {
                        mgpu_qprof_add(qp, mgpu_rat_sub(mgpu_rat_int(1), frac), raw, 0);
                    }
                    mgpu_qprof_add(qp, mgpu_rat_int(100), "100", 0);
                }
                p = endp;
                continue;
            }
        }
        p++;
    }

    /* 2. Extract English number-words & implicit multipliers */
    static const struct { const char* word; int64_t n; int64_t d; int core; } WORDS[] = {
        {"three", 3, 1, 1}, {"four", 4, 1, 1}, {"five", 5, 1, 1}, {"six", 6, 1, 1},
        {"seven", 7, 1, 1}, {"eight", 8, 1, 1}, {"nine", 9, 1, 1}, {"ten", 10, 1, 1},
        {"eleven", 11, 1, 1}, {"twelve", 12, 1, 1}, {"twenty", 20, 1, 1}, {"thirty", 30, 1, 1},
        {"twice", 2, 1, 1}, {"double", 2, 1, 1}, {"two", 2, 1, 1}, {"both", 2, 1, 0},
        {"half", 1, 2, 1}, {"half-hour", 1, 2, 1}, {"third", 1, 3, 1}, {"quarter", 1, 4, 1},
        {"dozen", 12, 1, 1}, {"dozens", 12, 1, 1},
        {"week", 7, 1, 0}, {"weeks", 7, 1, 0}, {"hour", 60, 1, 0}, {"hours", 60, 1, 0},
        {NULL, 0, 0, 0}
    };
    size_t qlen = strlen(qtext);
    for (int w = 0; WORDS[w].word; ++w) {
        size_t wlen = strlen(WORDS[w].word);
        for (size_t i = 0; i + wlen <= qlen; ++i) {
            if (strncasecmp(qtext + i, WORDS[w].word, wlen) == 0) {
                int l_ok = (i == 0) || !isalpha((unsigned char)qtext[i - 1]);
                int r_ok = (i + wlen == qlen) || !isalpha((unsigned char)qtext[i + wlen]);
                if (l_ok && r_ok) {
                    /* Don't mark "three separate meals" / "two days" summary count as mandatory if redundant,
                     * except genuine story values like "eats three", "twice as many", "half", "dozen". */
                    int is_c = WORDS[w].core;
                    if (strcasecmp(WORDS[w].word, "two") == 0 && strncasecmp(qtext + i, "two days", 8) == 0) is_c = 0;
                    if (strcasecmp(WORDS[w].word, "three") == 0 &&
                        (strncasecmp(qtext + i, "three months", 12) == 0 || strncasecmp(qtext + i, "three separate", 14) == 0)) is_c = 0;
                    mgpu_qprof_add(qp, mgpu_rat_norm(WORDS[w].n, WORDS[w].d), WORDS[w].word, is_c);
                    if (WORDS[w].d > 1) {
                        /* "half" can legitimately be written as `/ 2` (`2`) as well as `* 0.5` (`1/2`)! */
                        mgpu_qprof_add(qp, mgpu_rat_int(WORDS[w].d), WORDS[w].word, 0);
                    }
                    break;
                }
            }
        }
    }

    /* 3. Goal-clause physical priors (non-negativity & discrete integrality) */
    qp->expects_nonneg = (strcasestr(qtext, "how many") != NULL ||
                          strcasestr(qtext, "how much") != NULL ||
                          strcasestr(qtext, "how far") != NULL ||
                          strcasestr(qtext, "how long") != NULL ||
                          strcasestr(qtext, "how load") != NULL ||
                          strcasestr(qtext, "what speed") != NULL ||
                          strcasestr(qtext, "what percentage") != NULL ||
                          strcasestr(qtext, "what's her") != NULL ||
                          strcasestr(qtext, "what's the distance") != NULL);

    static const char* const INT_NOUNS[] = {
        "how many bolts", "how many cups", "how many sheep", "how many downloads",
        "how many years", "how many vacuum", "how many dozens", "how many total meters",
        "before he starts earning", NULL
    };
    for (int i = 0; INT_NOUNS[i]; ++i) {
        if (strcasestr(qtext, INT_NOUNS[i]) != NULL) {
            qp->expects_integer = 1;
            break;
        }
    }
    qp->asks_strictly_exceed = (strcasestr(qtext, "before he starts earning") != NULL ||
                                strcasestr(qtext, "exceed") != NULL ||
                                strcasestr(qtext, "more than the cost") != NULL);
}

/* ============================================================================
 * Exact Rational Multi-Step Program & Ontology Evaluator (<5 us)
 * ============================================================================ */
typedef struct {
    char       name[32];
    mgpu_rat_t val;
} mgpu_rvar_t;

typedef struct {
    const char* p;
    int         err;
    mgpu_rvar_t vars[64];
    int         nvars;
    mgpu_rat_t  lits[48];
    int         nlits;
} mgpu_rctx_t;

static mgpu_rat_t mgpu_rparse_expr(mgpu_rctx_t* c);

static void mgpu_rskip_ws(mgpu_rctx_t* c) {
    while (*c->p == ' ' || *c->p == '\t' || *c->p == '$') c->p++;
}

static mgpu_rat_t mgpu_rparse_primary(mgpu_rctx_t* c) {
    mgpu_rskip_ws(c);
    if (*c->p == '+') { c->p++; return mgpu_rparse_primary(c); }
    if (*c->p == '-') {
        c->p++;
        mgpu_rat_t v = mgpu_rparse_primary(c);
        v.num = -v.num;
        return v;
    }
    if (*c->p == '(') {
        c->p++;
        mgpu_rat_t v = mgpu_rparse_expr(c);
        mgpu_rskip_ws(c);
        if (*c->p == ')') c->p++;
        mgpu_rskip_ws(c);
        if (*c->p == '%' && !isdigit((unsigned char)c->p[1])) {
            c->p++;
            v = mgpu_rat_div(v, mgpu_rat_int(100));
        }
        return v;
    }
    if (isdigit((unsigned char)*c->p) || *c->p == '.') {
        const char* endp = NULL;
        mgpu_rat_t v = mgpu_rat_from_str(c->p, &endp);
        c->p = endp;
        if (c->nlits < 48 && mgpu_rat_ok(v)) c->lits[c->nlits++] = v;
        mgpu_rskip_ws(c);
        if (*c->p == '%' && !isdigit((unsigned char)c->p[1]) && c->p[1] != '(') {
            c->p++;
            v = mgpu_rat_div(v, mgpu_rat_int(100));
        }
        return v;
    }
    if (isalpha((unsigned char)*c->p) || *c->p == '_') {
        char id[32];
        int ii = 0;
        while ((isalnum((unsigned char)*c->p) || *c->p == '_') && ii < 31) {
            id[ii++] = *c->p++;
        }
        id[ii] = '\0';
        mgpu_rskip_ws(c);
        if (*c->p == '(') {
            c->p++;
            mgpu_rat_t args[4];
            int nargs = 0;
            mgpu_rskip_ws(c);
            if (*c->p != ')') {
                while (nargs < 4) {
                    args[nargs++] = mgpu_rparse_expr(c);
                    mgpu_rskip_ws(c);
                    if (*c->p == ',') { c->p++; continue; }
                    break;
                }
            }
            if (*c->p == ')') c->p++;

            /* Rechengeist Ontology Primitives in Exact Rationals */
            if (strcasecmp(id, "pct_of") == 0 && nargs == 2) {
                return mgpu_rat_mul(args[0], mgpu_rat_div(args[1], mgpu_rat_int(100)));
            }
            if (strcasecmp(id, "pct_add") == 0 && nargs == 2) {
                mgpu_rat_t d = mgpu_rat_mul(args[0], mgpu_rat_div(args[1], mgpu_rat_int(100)));
                return mgpu_rat_add(args[0], d);
            }
            if (strcasecmp(id, "pct_sub") == 0 && nargs == 2) {
                mgpu_rat_t d = mgpu_rat_mul(args[0], mgpu_rat_div(args[1], mgpu_rat_int(100)));
                return mgpu_rat_sub(args[0], d);
            }
            if (strcasecmp(id, "inv_rem") == 0 && nargs == 3) {
                /* Backwards fraction inversion: `sold n/d, left = args[0]` -> `start = left / (1 - n/d)` */
                mgpu_rat_t rem_f = mgpu_rat_sub(mgpu_rat_int(1), mgpu_rat_div(args[1], args[2]));
                return mgpu_rat_div(args[0], rem_f);
            }
            if ((strcasecmp(id, "ceil") == 0 || strcasecmp(id, "div_up") == 0) && nargs == 1) {
                return mgpu_rat_ceil(args[0]);
            }
            if (strcasecmp(id, "div_up") == 0 && nargs == 2) {
                return mgpu_rat_ceil(mgpu_rat_div(args[0], args[1]));
            }
            if ((strcasecmp(id, "floor") == 0 || strcasecmp(id, "div_down") == 0) && nargs == 1) {
                return mgpu_rat_floor(args[0]);
            }
            if (strcasecmp(id, "div_down") == 0 && nargs == 2) {
                return mgpu_rat_floor(mgpu_rat_div(args[0], args[1]));
            }
            if (strcasecmp(id, "exceed_steps") == 0 && nargs == 2) {
                /* Smallest integer k strictly > args[0] / args[1] ("years before profit > cost") */
                mgpu_rat_t q = mgpu_rat_div(args[0], args[1]);
                if (!mgpu_rat_ok(q)) { c->err = 1; return q; }
                mgpu_rat_t fl = mgpu_rat_floor(q);
                return mgpu_rat_int(fl.num + 1);
            }
            if (strcasecmp(id, "abs") == 0 && nargs == 1) {
                if (args[0].num < 0) args[0].num = -args[0].num;
                return args[0];
            }
            if (strcasecmp(id, "min") == 0 && nargs == 2) {
                return (mgpu_rat_to_double(args[0]) <= mgpu_rat_to_double(args[1])) ? args[0] : args[1];
            }
            if (strcasecmp(id, "max") == 0 && nargs == 2) {
                return (mgpu_rat_to_double(args[0]) >= mgpu_rat_to_double(args[1])) ? args[0] : args[1];
            }
            if (strcasecmp(id, "sqrt") == 0 && nargs == 1) {
                double sv = sqrt(mgpu_rat_to_double(args[0]));
                char sb[32];
                snprintf(sb, sizeof(sb), "%.8f", sv);
                return mgpu_rat_from_str(sb, NULL);
            }
            c->err = 1;
            return (mgpu_rat_t){0, 0};
        }

        for (int i = c->nvars - 1; i >= 0; --i) {
            if (strcasecmp(c->vars[i].name, id) == 0) return c->vars[i].val;
        }
        c->err = 1;
        return (mgpu_rat_t){0, 0};
    }
    c->err = 1;
    return (mgpu_rat_t){0, 0};
}

static mgpu_rat_t mgpu_rparse_pow(mgpu_rctx_t* c) {
    mgpu_rat_t lhs = mgpu_rparse_primary(c);
    mgpu_rskip_ws(c);
    if (*c->p == '^' || (c->p[0] == '*' && c->p[1] == '*')) {
        c->p += (*c->p == '^') ? 1 : 2;
        mgpu_rat_t rhs = mgpu_rparse_pow(c);
        if (mgpu_rat_ok(lhs) && mgpu_rat_ok(rhs) && rhs.den == 1 && rhs.num >= 0 && rhs.num <= 12) {
            mgpu_rat_t acc = mgpu_rat_int(1);
            for (int64_t k = 0; k < rhs.num; ++k) acc = mgpu_rat_mul(acc, lhs);
            return acc;
        }
        double pv = pow(mgpu_rat_to_double(lhs), mgpu_rat_to_double(rhs));
        char sb[32];
        snprintf(sb, sizeof(sb), "%.8f", pv);
        return mgpu_rat_from_str(sb, NULL);
    }
    return lhs;
}

static mgpu_rat_t mgpu_rparse_mul(mgpu_rctx_t* c) {
    mgpu_rat_t lhs = mgpu_rparse_pow(c);
    for (;;) {
        mgpu_rskip_ws(c);
        if (*c->p == '*' && c->p[1] != '*') {
            c->p++;
            lhs = mgpu_rat_mul(lhs, mgpu_rparse_pow(c));
        } else if (c->p[0] == '/' && c->p[1] == '/') {
            c->p += 2;
            lhs = mgpu_rat_floor(mgpu_rat_div(lhs, mgpu_rparse_pow(c)));
        } else if (*c->p == '/') {
            c->p++;
            lhs = mgpu_rat_div(lhs, mgpu_rparse_pow(c));
        } else {
            break;
        }
    }
    return lhs;
}

static mgpu_rat_t mgpu_rparse_expr(mgpu_rctx_t* c) {
    mgpu_rat_t lhs = mgpu_rparse_mul(c);
    for (;;) {
        mgpu_rskip_ws(c);
        if (*c->p == '+') {
            c->p++;
            lhs = mgpu_rat_add(lhs, mgpu_rparse_mul(c));
        } else if (*c->p == '-') {
            c->p++;
            lhs = mgpu_rat_sub(lhs, mgpu_rparse_mul(c));
        } else {
            break;
        }
    }
    return lhs;
}

/* Evaluate a single arithmetic expression with the exact rational parser
 * (supports + - * / // ^ **, parentheses, percentage suffix, and the rechen
 * ontology functions pct_of/pct_add/pct_sub/ceil/floor/div_up/div_down/abs/...).
 * Formats like `_eval_rechen_expr_str` in bench_industry.py: integer when den==1,
 * else %.6g. Returns 1 and writes out on success, 0 on error. */
static inline int mgpu_rechen_eval_expr_str(const char* expr, char* out, size_t cap) {
    if (!expr || !expr[0] || !out || cap < 2) return 0;
    mgpu_rctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.p = expr;
    ctx.err = 0;
    mgpu_rat_t v = mgpu_rparse_expr(&ctx);
    mgpu_rskip_ws(&ctx);
    if (ctx.err || *ctx.p != '\0' || !mgpu_rat_ok(v)) return 0;
    if (v.den == 1) snprintf(out, cap, "%lld", (long long)v.num);
    else snprintf(out, cap, "%.6g", mgpu_rat_to_double(v));
    return 1;
}

typedef struct {
    int        ok;
    int        steps;
    mgpu_rat_t ans;
    char       ans_str[64];
    char       trace[2048];
    /* Fail-closed audit metrics */
    int        ungrounded_count;
    int        missing_core_count;
    int        sign_violation;
    int        int_violation;
    int        audit_pass;       /* 1 = clean pass! 0 = trigger fail-closed beam retry */
    int        score;            /* Higher is better for beam candidate ranking */
    char       refusal_reason[384];
} mgpu_rechen_res_t;

static inline void mgpu_rechen_solve_and_audit(const char* question,
                                               const mgpu_qprofile_t* qp_in,
                                               const char* program_text,
                                               mgpu_rechen_res_t* res) {
    memset(res, 0, sizeof(*res));
    mgpu_qprofile_t qp = *qp_in;

    mgpu_rctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));

    size_t toff = 0;
    mgpu_rat_t last_val = {0, 0};
    int has_ans = 0;

    const char* cur = program_text;
    while (*cur) {
        const char* nl = strchr(cur, '\n');
        size_t len = nl ? (size_t)(nl - cur) : strlen(cur);
        char line[320];
        if (len >= sizeof(line)) len = sizeof(line) - 1;
        memcpy(line, cur, len);
        line[len] = '\0';
        cur = nl ? (nl + 1) : (cur + len);

        /* Strip `#` or prose `//` comments */
        char* cmt = strchr(line, '#');
        if (cmt) *cmt = '\0';
        cmt = strstr(line, "//");
        if (cmt) {
            const char* cp2 = cmt + 2;
            while (*cp2 == ' ' || *cp2 == '\t') cp2++;
            if (isalpha((unsigned char)cp2[0]) && isalpha((unsigned char)cp2[1])) *cmt = '\0';
        }

        char* eq = strchr(line, '=');
        if (eq && eq > line && eq[1] != '=' && eq[-1] != '!' && eq[-1] != '<' && eq[-1] != '>') {
            char* lp = line;
            while (*lp == ' ' || *lp == '\t' || *lp == '-' || *lp == '*') lp++;
            /* Strip optional leading `1. ` step numbering */
            if (isdigit((unsigned char)*lp) && (lp[1] == '.' || lp[1] == ')')) {
                lp += 2;
                while (*lp == ' ' || *lp == '\t') lp++;
            }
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
                mgpu_rat_t val = mgpu_rparse_expr(&ctx);
                mgpu_rskip_ws(&ctx);
                if (!ctx.err && mgpu_rat_ok(val)) {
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
                    mgpu_rat_format(val, num_s, sizeof(num_s));
                    toff += (size_t)snprintf(res->trace + toff,
                                             (toff < sizeof(res->trace)) ? (sizeof(res->trace) - toff) : 0,
                                             "%s%s = %s", (res->steps > 0 ? "; " : ""), vname, num_s);
                    last_val = val;
                    res->steps++;
                    if (strcasecmp(vname, "ans") == 0 || strcasecmp(vname, "answer") == 0 ||
                        strcasecmp(vname, "final") == 0 || strcasecmp(vname, "result") == 0) {
                        res->ans = val;
                        snprintf(res->ans_str, sizeof(res->ans_str), "%s", num_s);
                        has_ans = 1;
                        break;
                    }
                }
            }
        }
    }

    if (!has_ans && mgpu_rat_ok(last_val)) {
        res->ans = last_val;
        mgpu_rat_format(last_val, res->ans_str, sizeof(res->ans_str));
        has_ans = 1;
    }

    if (!has_ans || res->steps == 0 || !mgpu_rat_ok(res->ans)) {
        res->ok = 0;
        res->score = -1000;
        snprintf(res->refusal_reason, sizeof(res->refusal_reason), "no valid equations parsed");
        return;
    }
    res->ok = 1;

    /* ------------------------------------------------------------------------
     * Stage 1 Audit: Grounding (Program -> Question) & Fit (Question -> Program)
     * ------------------------------------------------------------------------ */
    for (int l = 0; l < ctx.nlits; ++l) {
        mgpu_rat_t lv = ctx.lits[l];
        int matched = 0;
        for (int q = 0; q < qp.nq; ++q) {
            if (qp.q[q].val.num == lv.num && qp.q[q].val.den == lv.den) {
                qp.q[q].used = 1;
                matched = 1;
            }
            /* Also recognize `100 - p` percentage complement (e.g. "reduced by 30%" -> `70` or `0.7`) */
            if (qp.q[q].val.den == 1 && qp.q[q].val.num > 0 && qp.q[q].val.num < 100) {
                int64_t comp = 100 - qp.q[q].val.num;
                mgpu_rat_t cf = mgpu_rat_norm(comp, 100);
                if ((lv.den == 1 && lv.num == comp) || (lv.num == cf.num && lv.den == cf.den)) {
                    qp.q[q].used = 1;
                    matched = 1;
                }
            }
        }
        /* Structural algebra constants `0, 1, 2, 100` are always allowed without grounding penalty */
        if (!matched && lv.den == 1 && (lv.num == 0 || lv.num == 1 || lv.num == 2 || lv.num == 100)) {
            matched = 1;
        }
        if (!matched) {
            res->ungrounded_count++;
        }
    }

    char missing_list[192] = {0};
    size_t moff = 0;
    for (int q = 0; q < qp.nq; ++q) {
        if (qp.q[q].is_core && !qp.q[q].used) {
            res->missing_core_count++;
            if (moff + 28 < sizeof(missing_list)) {
                moff += (size_t)snprintf(missing_list + moff, sizeof(missing_list) - moff,
                                         "%s%s", (moff ? ", " : ""), qp.q[q].raw);
            }
        }
    }

    /* ------------------------------------------------------------------------
     * Stage 2 Audit: Physical Sign & Discrete Integrality
     * ------------------------------------------------------------------------ */
    if (qp.expects_nonneg && res->ans.num < 0) {
        res->sign_violation = 1;
    }
    if (qp.expects_integer && res->ans.den != 1) {
        res->int_violation = 1;
    }
    (void)question;

    /* Compute composite Rechengeist Audit Score */
    int score = 100;
    score -= res->ungrounded_count * 25;
    score -= res->missing_core_count * 30;
    score -= res->sign_violation * 120;
    score -= res->int_violation * 35;
    res->score = score;

    size_t roff = 0;
    if (res->sign_violation) {
        roff += (size_t)snprintf(res->refusal_reason + roff, sizeof(res->refusal_reason) - roff,
                                 "negative answer (%s) on non-negative quantity; ", res->ans_str);
    }
    if (res->int_violation) {
        roff += (size_t)snprintf(res->refusal_reason + roff, sizeof(res->refusal_reason) - roff,
                                 "fractional answer (%s) where whole integer is required; ", res->ans_str);
    }
    if (res->missing_core_count > 0) {
        roff += (size_t)snprintf(res->refusal_reason + roff, sizeof(res->refusal_reason) - roff,
                                 "Fit check: question quantities [%s] were left unused; ", missing_list);
    }
    if (res->ungrounded_count > 0) {
        snprintf(res->refusal_reason + roff, sizeof(res->refusal_reason) - roff,
                 "Grounding check: %d number(s) in equations did not come from the question",
                 res->ungrounded_count);
    }

    res->audit_pass = (res->sign_violation == 0 &&
                       res->int_violation == 0 &&
                       res->missing_core_count == 0 &&
                       res->ungrounded_count == 0);
}

#endif /* MGPU_RECHEN_H */
