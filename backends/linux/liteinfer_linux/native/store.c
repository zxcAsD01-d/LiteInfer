/* Fixed-size KV blocks: immutable resident hash index, bounded CPU LRU. */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <linux/io_uring.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>
#ifdef LITEINFER_IO_URING
#include <liburing.h>
#endif

struct entry { uint64_t key; size_t ordinal, slot; int used; };
struct slot { size_t entry, prev, next; };
struct request { size_t entry, ordinal, row; };
struct li_store {
    int fd, direct;
    size_t block, count, mask, capacity, occupied, head, tail;
    struct entry *index;
    struct slot *slots;
    unsigned char *resident;
#ifdef LITEINFER_IO_URING
    struct io_uring ring;
#endif
    int uring, failed;
};
struct li_stats { uint64_t hits, read_calls, read_bytes, submission_calls; };
#define NONE SIZE_MAX

#ifdef LITEINFER_IO_URING
static int cancel_reads(struct io_uring *ring) {
    struct io_uring_sync_cancel_reg cancel = {0};
    cancel.fd = -1;
    cancel.flags = IORING_ASYNC_CANCEL_ANY | IORING_ASYNC_CANCEL_ALL;
    cancel.timeout.tv_sec = -1;
    int result;
    do { result = io_uring_register_sync_cancel(ring, &cancel); } while (result == -EINTR);
    return result == -ENOENT ? 0 : result;
}
#endif

static uint64_t hash_key(uint64_t key) {
    key = (key ^ (key >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    key = (key ^ (key >> 27)) * UINT64_C(0x94d049bb133111eb);
    return key ^ (key >> 31);
}

static size_t find_entry(const struct li_store *store, uint64_t key) {
    size_t pos = hash_key(key) & store->mask;
    while (store->index[pos].used && store->index[pos].key != key)
        pos = (pos + 1) & store->mask;
    return pos;
}

static void free_store(struct li_store *store) {
#ifdef LITEINFER_IO_URING
    if (store->uring) io_uring_queue_exit(&store->ring);
#endif
    free(store->index);
    free(store->slots);
    free(store->resident);
    free(store);
}

static int make_index(struct li_store *store, const uint64_t *keys) {
    size_t size = 2;
    while (size < store->count * 2) size *= 2;
    store->mask = size - 1;
    store->index = calloc(size, sizeof(*store->index));
    if (!store->index) return -1;
    for (size_t i = 0; i < store->count; ++i) {
        size_t pos = find_entry(store, keys[i]);
        if (store->index[pos].used) { errno = EEXIST; return -1; }
        store->index[pos] = (struct entry){keys[i], i, NONE, 1};
    }
    return 0;
}

void *li_open(const char *path, const uint64_t *keys, size_t count,
              size_t block, size_t capacity, int direct) {
    if (!count || !block || block % 4096 || capacity > count ||
        count > SIZE_MAX / (4 * sizeof(struct entry)) ||
        count > (size_t)INT64_MAX / block) { errno = EINVAL; return NULL; }
    struct li_store *store = calloc(1, sizeof(*store));
    if (!store) return NULL;
    store->fd = -1;
    store->block = block; store->count = count; store->capacity = capacity;
    store->direct = direct & 1; store->head = store->tail = NONE;
    if (make_index(store, keys)) goto fail;
    if (capacity) {
        store->slots = calloc(capacity, sizeof(*store->slots));
        store->resident = malloc(capacity * block);
        if (!store->slots || !store->resident) goto fail;
    }
    store->fd = open(path, O_RDONLY | O_CLOEXEC | (store->direct ? O_DIRECT : 0));
    if (store->fd < 0) goto fail;
    struct stat status;
    if (fstat(store->fd, &status)) goto fail;
    if (status.st_size != (off_t)(count * block)) { errno = EINVAL; goto fail; }
    if (direct & 2) {
#ifdef LITEINFER_IO_URING
        int result = io_uring_queue_init(64, &store->ring, 0);
        if (result < 0) { errno = -result; goto fail; }
        store->uring = 1;
        result = cancel_reads(&store->ring);
        if (result < 0) { errno = -result; goto fail; }
#else
        errno = ENOTSUP; goto fail;
#endif
    }
    return store;
fail:;
    int saved = errno;
    if (store->fd >= 0) close(store->fd);
    free_store(store);
    errno = saved;
    return NULL;
}

int li_close(void *handle) {
    struct li_store *store = handle;
    int result = close(store->fd), saved = errno;
    free_store(store);
    errno = saved;
    return result;
}

int li_lookup(void *handle, const uint64_t *keys, size_t count, uint64_t *ordinals) {
    struct li_store *store = handle;
    for (size_t i = 0; i < count; ++i) {
        size_t pos = find_entry(store, keys[i]);
        if (!store->index[pos].used) { errno = ENOENT; return -1; }
        ordinals[i] = store->index[pos].ordinal;
    }
    return 0;
}

static void unlink_slot(struct li_store *store, size_t slot) {
    struct slot *node = &store->slots[slot];
    if (node->prev != NONE) store->slots[node->prev].next = node->next;
    else store->head = node->next;
    if (node->next != NONE) store->slots[node->next].prev = node->prev;
    else store->tail = node->prev;
}

static void append_slot(struct li_store *store, size_t slot) {
    struct slot *node = &store->slots[slot];
    node->prev = store->tail; node->next = NONE;
    if (store->tail != NONE) store->slots[store->tail].next = slot;
    else store->head = slot;
    store->tail = slot;
}

static void install(struct li_store *store, size_t entry, const void *data) {
    if (!store->capacity) return;
    size_t slot;
    if (store->occupied < store->capacity) slot = store->occupied++;
    else {
        slot = store->head;
        unlink_slot(store, slot);
        store->index[store->slots[slot].entry].slot = NONE;
    }
    store->slots[slot].entry = entry;
    store->index[entry].slot = slot;
    memcpy(store->resident + slot * store->block, data, store->block);
    append_slot(store, slot);
}

static int compare_requests(const void *a, const void *b) {
    const struct request *left = a, *right = b;
    return (left->ordinal > right->ordinal) - (left->ordinal < right->ordinal);
}

#ifdef LITEINFER_IO_URING
static int complete_reads(struct li_store *store, size_t count, const size_t *lengths) {
    int error = 0;
    for (size_t i = 0; i < count; ++i) {
        struct io_uring_cqe *completion;
        int result;
        do { result = io_uring_wait_cqe(&store->ring, &completion); } while (result == -EINTR);
        if (result < 0) {
            int cancelled = cancel_reads(&store->ring);
            store->failed = 1; errno = cancelled < 0 ? -cancelled : -result; return -1;
        }
        if (completion->res < 0) error = -completion->res;
        else if (completion->user_data >= count ||
                 (size_t)completion->res != lengths[completion->user_data]) error = EIO;
        io_uring_cqe_seen(&store->ring, completion);
    }
    if (error) { errno = error; return -1; }
    return 0;
}

static int submit_reads(struct li_store *store, size_t count, const size_t *lengths,
                         struct li_stats *stats) {
    size_t submitted = 0;
    while (submitted < count) {
        int result = io_uring_submit(&store->ring);
        if (result == -EINTR) continue;
        if (result <= 0) {
            int saved = result < 0 ? -result : EIO;
            /* Synchronous cancellation quiesces accepted operations before return. */
            int cancelled = cancel_reads(&store->ring);
            store->failed = 1; errno = cancelled < 0 ? -cancelled : saved; return -1;
        }
        stats->submission_calls++;
        submitted += (size_t)result;
    }
    return complete_reads(store, count, lengths);
}

static int read_uring(struct li_store *store, struct request *misses, size_t count,
                       unsigned char *output, struct li_stats *stats, int merge) {
    struct iovec *vectors = calloc(count ? count : 1, sizeof(*vectors));
    if (!vectors) return -1;
    for (size_t i = 0; i < count; ++i)
        vectors[i] = (struct iovec){output + misses[i].row * store->block, store->block};
    size_t start = 0;
    int result = 0;
    while (start < count) {
        size_t first = start, queued = 0, lengths[32];
        while (start < count && queued < 32) {
            size_t end = start + 1;
            while (merge && end < count && end - start < IOV_MAX &&
                   misses[end].ordinal == misses[end - 1].ordinal + 1) ++end;
            struct io_uring_sqe *entry = io_uring_get_sqe(&store->ring);
            if (!entry) { errno = EIO; result = -1; goto done; }
            io_uring_prep_readv(entry, store->fd, vectors + start, (unsigned)(end - start),
                                misses[start].ordinal * store->block);
            entry->user_data = queued;
            lengths[queued++] = (end - start) * store->block;
            start = end;
        }
        if (submit_reads(store, queued, lengths, stats)) { result = -1; break; }
        stats->read_calls += queued;
        stats->read_bytes += (start - first) * store->block;
        for (size_t i = first; i < start; ++i)
            install(store, misses[i].entry, output + misses[i].row * store->block);
    }
done:;
    int saved = errno;
    free(vectors); errno = saved; return result;
}
#endif

static int read_misses(struct li_store *store, struct request *misses, size_t count,
                       unsigned char *output, struct li_stats *stats, int merge) {
    qsort(misses, count, sizeof(*misses), compare_requests);
#ifdef LITEINFER_IO_URING
    if (store->uring) return read_uring(store, misses, count, output, stats, merge);
#endif
    struct iovec vectors[IOV_MAX];
    for (size_t start = 0; start < count;) {
        size_t end = start + 1;
        while (merge && end < count && end - start < IOV_MAX &&
               misses[end].ordinal == misses[end - 1].ordinal + 1) ++end;
        for (size_t i = start; i < end; ++i)
            vectors[i - start] = (struct iovec){output + misses[i].row * store->block, store->block};
        ssize_t loaded;
        do {
            loaded = preadv(store->fd, vectors, (int)(end - start),
                            (off_t)(misses[start].ordinal * store->block));
        } while (loaded < 0 && errno == EINTR);
        if (loaded < 0) return -1;
        if ((size_t)loaded != (end - start) * store->block) { errno = EIO; return -1; }
        stats->read_calls++; stats->submission_calls++; stats->read_bytes += (uint64_t)loaded;
        for (size_t i = start; i < end; ++i)
            install(store, misses[i].entry, output + misses[i].row * store->block);
        start = end;
    }
    return 0;
}

int li_fetch(void *handle, const uint64_t *keys, size_t count, void *output,
              struct li_stats *stats, int merge) {
    struct li_store *store = handle;
    if (store->failed) { errno = EIO; return -1; }
    if (!count || count > SIZE_MAX / sizeof(struct request) ||
        (store->direct && (uintptr_t)output % 4096)) { errno = EINVAL; return -1; }
    struct request *misses = malloc(count * sizeof(*misses));
    if (!misses) return -1;
    *stats = (struct li_stats){0};
    size_t missing = 0;
    for (size_t i = 0; i < count; ++i) {
        size_t pos = find_entry(store, keys[i]);
        if (!store->index[pos].used) { free(misses); errno = ENOENT; return -1; }
        size_t slot = store->index[pos].slot;
        if (slot != NONE) {
            memcpy((unsigned char *)output + i * store->block,
                   store->resident + slot * store->block, store->block);
            unlink_slot(store, slot); append_slot(store, slot); stats->hits++;
        } else misses[missing++] = (struct request){pos, store->index[pos].ordinal, i};
    }
    int result = read_misses(store, misses, missing, output, stats, merge);
    int saved = errno;
    free(misses); errno = saved;
    return result;
}

int li_uring_probe(void) {
#ifdef LITEINFER_IO_URING
    struct io_uring ring;
    int result = io_uring_queue_init(2, &ring, 0);
    if (result < 0) return result;
    result = cancel_reads(&ring);
    io_uring_queue_exit(&ring);
    return result;
#else
    struct io_uring_params params = {0};
    int fd = (int)syscall(SYS_io_uring_setup, 2U, &params);
    if (fd < 0) return -errno;
    if (close(fd)) return -errno;
    return 0;
#endif
}

int li_uring_compiled(void) {
#ifdef LITEINFER_IO_URING
    return 1;
#else
    return 0;
#endif
}

size_t li_memory_bytes(void *handle) {
    const struct li_store *store = handle;
    return sizeof(*store) + (store->mask + 1) * sizeof(*store->index) +
           store->capacity * (sizeof(*store->slots) + store->block);
}
