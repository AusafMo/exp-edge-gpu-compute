/*
 * fadv_drop.c — Unrooted Cold-Flash Benchmark Reset Utility
 *
 * Evicts all resident OS page-cache pages for one or more `.gguf` model files
 * using `posix_fadvise(..., POSIX_FADV_DONTNEED)` (no root / no drop_caches needed),
 * ensuring cold UFS flash streaming benchmarks start from 0% cached weights.
 */

#include <fcntl.h>
#include <stdio.h>
#include <sys/stat.h>
#include <unistd.h>

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <file1> [file2 ...]\n", argv[0]);
        return 1;
    }
    for (int i = 1; i < argc; ++i) {
        int fd = open(argv[i], O_RDONLY);
        if (fd < 0) {
            perror(argv[i]);
            return 1;
        }
        struct stat st;
        fstat(fd, &st);
        int rc = posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        close(fd);
        printf("[fadv-drop] Evicted %.2f MiB from page cache: %s (rc=%d)\n",
               (double)st.st_size / (1024.0 * 1024.0), argv[i], rc);
    }
    return 0;
}
