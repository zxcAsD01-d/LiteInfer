/* Writable positional batch I/O. The caller retains all buffers until return. */
#define _GNU_SOURCE
#include <errno.h>
#include <limits.h>
#include <stdint.h>
#include <sys/uio.h>
#include <unistd.h>

struct li_transfer_stats { uint64_t calls, bytes; };

static int transfer_group(int fd, struct iovec *iov, size_t count, uint64_t offset,
                          int write, struct li_transfer_stats *stats) {
    size_t first = 0;
    while (first < count) {
        ssize_t result = write ? pwritev(fd, iov + first, (int)(count - first), (off_t)offset)
                               : preadv(fd, iov + first, (int)(count - first), (off_t)offset);
        if (result < 0 && errno == EINTR) continue;
        if (result <= 0) { if (!result) errno = EIO; return -1; }
        size_t done = (size_t)result;
        stats->calls++; stats->bytes += done; offset += done;
        while (first < count && done >= iov[first].iov_len) {
            done -= iov[first].iov_len; first++;
        }
        if (first < count && done) {
            iov[first].iov_base = (unsigned char *)iov[first].iov_base + done;
            iov[first].iov_len -= done;
        }
    }
    return 0;
}

int li_transfer(int fd, void *const *buffers, const uint64_t *offsets, size_t count,
                size_t block, int write, struct li_transfer_stats *stats) {
    if (fd < 0 || !buffers || !offsets || !count || !block || !stats ||
        block > (size_t)SSIZE_MAX / 64 || (write != 0 && write != 1)) {
        errno = EINVAL; return -1;
    }
    *stats = (struct li_transfer_stats){0, 0};
    for (size_t start = 0; start < count;) {
        struct iovec iov[64];
        size_t length = 0;
        do {
            size_t index = start + length;
            if (!buffers[index] || offsets[index] > (uint64_t)INT64_MAX - block) {
                errno = EINVAL; return -1;
            }
            iov[length] = (struct iovec){buffers[index], block};
            length++;
        } while (length < 64 && start + length < count &&
                 offsets[start + length] == offsets[start + length - 1] + block);
        if (transfer_group(fd, iov, length, offsets[start], write, stats)) return -1;
        start += length;
    }
    return 0;
}
