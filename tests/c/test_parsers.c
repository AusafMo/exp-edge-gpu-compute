/* Unit tests for include/mgpu_raw_tools.h parsing helpers (JSON, HTML, MediaWiki, URL). */
#include <stdio.h>
#include <string.h>

#include "mgpu_raw_tools.h"

static int g_failures = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        g_failures++; \
    } \
} while (0)

static void test_json_decode(void) {
    char out[256];
    const char* end = mgpu_decode_json_str(
        "\\\"Hello\\\" \\u00e9 \\nline", out, sizeof(out));
    CHECK(end != NULL);
    CHECK(strcmp(out, "\"Hello\" \xc3\xa9 \nline") == 0);

    mgpu_decode_json_str("plain text\\/slash", out, sizeof(out));
    CHECK(strcmp(out, "plain text/slash") == 0);

    /* Truncation must never overflow the output buffer. */
    char tiny[8];
    mgpu_decode_json_str("0123456789abcdef", tiny, sizeof(tiny));
    CHECK(strlen(tiny) < sizeof(tiny));
}

static void test_html_and_url_helpers(void) {
    char s[256] = "<b>Hello</b> &amp; &quot;world&quot; &#039;s";
    mgpu_strip_html_inplace(s);
    CHECK(strcmp(s, "Hello & \"world\" 's") == 0);

    const char* html = "<html><head><style>body{}</style></head><body>"
                       "<p>Hello <b>World</b></p><script>bad()</script><p>A&amp;B</p></body></html>";
    char text[512];
    size_t n = mgpu_html_to_text(html, strlen(html), text, sizeof(text));
    CHECK(n > 0);
    CHECK(strstr(text, "Hello") != NULL);
    CHECK(strstr(text, "World") != NULL);
    CHECK(strstr(text, "A&B") != NULL);
    CHECK(strstr(text, "bad()") == NULL);
    CHECK(strstr(text, "body{}") == NULL);

    char enc[128];
    mgpu_url_encode("Apollo 11 launch", enc, sizeof(enc));
    CHECK(strcmp(enc, "Apollo+11+launch") == 0);
    mgpu_url_encode("a&b/c", enc, sizeof(enc));
    CHECK(strcmp(enc, "a%26b%2Fc") == 0);
}

static void test_mediawiki_parser(void) {
    const char* wt =
        "'''Napoleon''' was a [[French people|French]] leader born "
        "{{start date|1769|8|15}}.<ref>He crowned himself in 1804.</ref> "
        "{{cite web|url=https://example.com/x}} "
        "[[File:img.png|thumb|Caption]]";
    char out[1024];
    char url[256];
    size_t n = mgpu_wikitext_to_text(wt, out, sizeof(out), url, sizeof(url));
    CHECK(n > 0);
    CHECK(strstr(out, "Napoleon") != NULL);
    CHECK(strstr(out, "French") != NULL);       /* [[Target|Label]] -> Label */
    CHECK(strstr(out, "1769-08-15") != NULL);   /* date template normalized */
    CHECK(strstr(out, "He crowned himself in 1804.") != NULL);
    CHECK(strstr(out, "[[") == NULL);
    CHECK(strstr(out, "'''") == NULL);
    CHECK(strstr(out, "Image:") == NULL && strstr(out, "File:") == NULL);
    CHECK(strstr(out, "Caption") == NULL);
    CHECK(url[0] == '\0'); /* cite template was skipped, no ext URL captured */
}

int main(void) {
    test_json_decode();
    test_html_and_url_helpers();
    test_mediawiki_parser();
    if (g_failures) {
        fprintf(stderr, "test_parsers: %d failure(s)\n", g_failures);
        return 1;
    }
    printf("test_parsers: OK\n");
    return 0;
}
