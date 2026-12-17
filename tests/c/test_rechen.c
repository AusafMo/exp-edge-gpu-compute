/* Unit tests for include/mgpu_rechen.h — exact rational math + audit solver. */
#include <stdio.h>
#include <string.h>

#include "mgpu_rechen.h"

static int g_failures = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        g_failures++; \
    } \
} while (0)

static void check_rat(mgpu_rat_t r, int64_t num, int64_t den, const char* what) {
    if (!mgpu_rat_ok(r) || r.num != num || r.den != den) {
        fprintf(stderr, "FAIL %s: got %lld/%lld, expected %lld/%lld\n",
                what, (long long)r.num, (long long)r.den, (long long)num, (long long)den);
        g_failures++;
    }
}

static void test_rational_arithmetic(void) {
    check_rat(mgpu_rat_norm(2, 4), 1, 2, "2/4 normalizes to 1/2");
    check_rat(mgpu_rat_norm(-6, -9), 2, 3, "double negative normalizes");
    check_rat(mgpu_rat_norm(3, -6), -1, 2, "sign moves to numerator");
    check_rat(mgpu_rat_add(mgpu_rat_norm(1, 3), mgpu_rat_norm(1, 6)), 1, 2, "1/3 + 1/6");
    check_rat(mgpu_rat_sub(mgpu_rat_int(1), mgpu_rat_norm(1, 3)), 2, 3, "1 - 1/3");
    check_rat(mgpu_rat_mul(mgpu_rat_norm(3, 4), mgpu_rat_norm(8, 9)), 2, 3, "3/4 * 8/9");
    check_rat(mgpu_rat_div(mgpu_rat_norm(1, 3), mgpu_rat_norm(1, 6)), 2, 1, "(1/3) / (1/6)");
    check_rat(mgpu_rat_floor(mgpu_rat_norm(7, 2)), 3, 1, "floor 7/2");
    check_rat(mgpu_rat_ceil(mgpu_rat_norm(7, 2)), 4, 1, "ceil 7/2");
    check_rat(mgpu_rat_floor(mgpu_rat_norm(-7, 2)), -4, 1, "floor -7/2");
    check_rat(mgpu_rat_ceil(mgpu_rat_norm(-7, 2)), -3, 1, "ceil -7/2");
    CHECK(!mgpu_rat_ok(mgpu_rat_div(mgpu_rat_int(1), mgpu_rat_int(0))));

    const char* end = NULL;
    check_rat(mgpu_rat_from_str("80,000", &end), 80000, 1, "80,000");
    CHECK(end != NULL && *end == '\0');
    check_rat(mgpu_rat_from_str("12.5", &end), 25, 2, "12.5");
    check_rat(mgpu_rat_from_str("-0.75", &end), -3, 4, "-0.75");
    check_rat(mgpu_rat_from_str("80000, 150", &end), 80000, 1, "function arg comma");
    CHECK(end != NULL && *end == ',');
}

static void test_solve_and_audit(void) {
    mgpu_qprofile_t qp;
    mgpu_rechen_res_t res;

    const char* q1 = "A shirt costs $80 and is discounted by 25%. What is the final price?";
    mgpu_profile_question(q1, &qp);
    mgpu_rechen_solve_and_audit(q1, &qp,
        "price = 80\ndisc = pct_of(price, 25)\nans = price - disc", &res);
    CHECK(res.ok);
    check_rat(res.ans, 60, 1, "25% off $80");
    CHECK(strcmp(res.ans_str, "60") == 0);

    const char* q2 = "Add 1/3 cup and 1/6 cup. How much do you have?";
    mgpu_profile_question(q2, &qp);
    mgpu_rechen_solve_and_audit(q2, &qp,
        "a = 1/3\nb = 1/6\nans = a + b", &res);
    CHECK(res.ok);
    check_rat(res.ans, 1, 2, "1/3 + 1/6 expression");

    const char* q3 = "A jacket costs $200. It is raised by 10%. What is the new price?";
    mgpu_profile_question(q3, &qp);
    mgpu_rechen_solve_and_audit(q3, &qp,
        "base = 200\nans = pct_add(base, 10)", &res);
    CHECK(res.ok);
    check_rat(res.ans, 220, 1, "10% markup on $200");

    /* Malformed program must fail closed. */
    mgpu_rechen_solve_and_audit(q3, &qp, "this is not an equation", &res);
    CHECK(!res.ok);
    CHECK(res.score == -1000);
}

static void test_eval_expr_str(void) {
    char out[64];
    CHECK(mgpu_rechen_eval_expr_str("2 + 3 * 4", out, sizeof(out)) && strcmp(out, "14") == 0);
    CHECK(mgpu_rechen_eval_expr_str("(1812 - 1776) / 4", out, sizeof(out)) && strcmp(out, "9") == 0);
    CHECK(mgpu_rechen_eval_expr_str("1/3", out, sizeof(out)) && strcmp(out, "0.333333") == 0);
    CHECK(mgpu_rechen_eval_expr_str("pct_add(200, 10)", out, sizeof(out)) && strcmp(out, "220") == 0);
    CHECK(mgpu_rechen_eval_expr_str("10//3", out, sizeof(out)) && strcmp(out, "3") == 0);
    CHECK(mgpu_rechen_eval_expr_str("2 ** 10", out, sizeof(out)) && strcmp(out, "1024") == 0);
    CHECK(!mgpu_rechen_eval_expr_str("1/0", out, sizeof(out)));
    CHECK(!mgpu_rechen_eval_expr_str("1 + 2 extra", out, sizeof(out)));
    CHECK(!mgpu_rechen_eval_expr_str("", out, sizeof(out)));
}

int main(void) {
    test_rational_arithmetic();
    test_solve_and_audit();
    test_eval_expr_str();
    if (g_failures) {
        fprintf(stderr, "test_rechen: %d failure(s)\n", g_failures);
        return 1;
    }
    printf("test_rechen: OK\n");
    return 0;
}
