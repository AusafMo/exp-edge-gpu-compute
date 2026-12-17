/* Live TLS verification smoke test (requires network).
 *
 * Confirms that mgpu_https_get:
 *   - succeeds against a valid public host (en.wikipedia.org), and
 *   - refuses hosts with a mismatched name, expired certificate, self-signed
 *     certificate, or untrusted root (badssl.com test endpoints).
 */
#include <stdio.h>
#include <string.h>

#include "mgpu_raw_tools.h"

int main(void) {
    char buf[16384];
    size_t ok = mgpu_https_get(
        "en.wikipedia.org",
        "/w/api.php?action=query&meta=siteinfo&format=json",
        buf, sizeof(buf), 8000);
    printf("valid host en.wikipedia.org: bytes=%zu\n", ok);
    if (ok == 0 || strstr(buf, "\"sitename\"") == NULL) {
        fprintf(stderr, "FAIL: valid Wikipedia request did not return JSON\n");
        return 1;
    }

    const char* bad_hosts[] = {
        "wrong.host.badssl.com",
        "expired.badssl.com",
        "self-signed.badssl.com",
        "untrusted-root.badssl.com",
        NULL
    };
    int failures = 0;
    for (int i = 0; bad_hosts[i] != NULL; ++i) {
        buf[0] = '\0';
        size_t n = mgpu_https_get(bad_hosts[i], "/", buf, sizeof(buf), 8000);
        printf("invalid host %-28s: bytes=%zu (must be 0)\n", bad_hosts[i], n);
        if (n != 0) failures++;
    }
    if (failures) {
        fprintf(stderr, "FAIL: %d invalid-certificate host(s) were accepted\n", failures);
        return 1;
    }
    printf("test_tls_live: OK\n");
    return 0;
}
