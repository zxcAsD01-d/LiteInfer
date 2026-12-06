/* Writable positional batch I/O. The caller retains all buffers until return. */
#define _GNU_SOURCE
#include <errno.h>
#include <limits.h>
#include <stdint.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>
#include <zlib.h>
#ifdef LITEINFER_LIBDEFLATE
/* Stable libdeflate public C ABI; the runtime library needs no dev headers. */
extern uint32_t libdeflate_crc32(uint32_t crc, const void *buffer, size_t len);
#endif

struct li_transfer_stats { uint64_t calls, bytes; };
struct li_checked_stats { uint64_t calls, bytes, io_ns, checksum_ns; };

int li_transfer(int fd, void *const *buffers, const uint64_t *offsets, size_t count,
                size_t block, int write, struct li_transfer_stats *stats);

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

static int monotonic_ns(uint64_t *result) {
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now)) return -1;
    *result = (uint64_t)now.tv_sec * UINT64_C(1000000000) + (uint64_t)now.tv_nsec;
    return 0;
}

const char *li_checksum_provider(void) {
#ifdef LITEINFER_LIBDEFLATE
    return "libdeflate";
#else
    return "zlib";
#endif
}

static uint32_t checksum_block(const void *buffer, size_t length) {
#ifdef LITEINFER_LIBDEFLATE
    return libdeflate_crc32(0, buffer, length);
#else
    return (uint32_t)crc32_z(0, (const Bytef *)buffer, length);
#endif
}

/* IEEE CRC32 stays in the same GIL-free call as I/O. The old ABI remains
 * available for checksum-free transfers and controlled Python-CRC ablations.
 * SSE4.2 CRC32C is not compatible: it uses a different polynomial. */
int li_transfer_checked(int fd, void *const *buffers, const uint64_t *offsets,
                        size_t count, size_t block, int write,
                        uint32_t *checksums, struct li_checked_stats *stats) {
    if (!checksums || !stats) { errno = EINVAL; return -1; }
    *stats = (struct li_checked_stats){0, 0, 0, 0};
    uint64_t start, transferred, checked;
    struct li_transfer_stats io;
    if (monotonic_ns(&start)) return -1;
    if (li_transfer(fd, buffers, offsets, count, block, write, &io)) return -1;
    if (monotonic_ns(&transferred)) return -1;
    for (size_t i = 0; i < count; ++i)
        checksums[i] = checksum_block(buffers[i], block);
    if (monotonic_ns(&checked)) return -1;
    *stats = (struct li_checked_stats){io.calls, io.bytes,
                                     transferred - start, checked - transferred};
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
