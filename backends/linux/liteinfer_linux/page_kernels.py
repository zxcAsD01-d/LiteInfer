"""Lossless CUDA page-to-contiguous gather for the online framework adapter."""
import triton
import triton.language as tl


@triton.jit
def _scatter(pool, metadata, output, COUNT: tl.constexpr, PAGE: tl.constexpr, STRIDE: tl.constexpr,
             TOKENS: tl.constexpr, WIDTH: tl.constexpr, LENGTH, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    x = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    slot = tl.load(metadata + row)
    ordinal = tl.load(metadata + COUNT + row)
    column = x % WIDTH
    token = x // WIDTH % TOKENS
    outer = x // (WIDTH * TOKENS)
    value = tl.load(pool + slot * STRIDE + x, x < PAGE, 0)
    destination = outer * LENGTH * WIDTH + (ordinal * TOKENS + token) * WIDTH + column
    tl.store(output + destination, value, x < PAGE)


def scatter_pages(pool, metadata, output, count: int, elements: int,
                  page_tokens: int, width: int, length: int) -> None:
    if count:
        _scatter[(count, triton.cdiv(elements, 256))](
            pool, metadata, output, metadata.shape[1], elements, pool.shape[-1],
            page_tokens, width, length, 256)


@triton.jit
def _scatter_append(pool, metadata, tail, keys, values, output, HOT, PAGES, TAIL, LENGTH,
                    COUNT: tl.constexpr, PAGE: tl.constexpr, STRIDE: tl.constexpr,
                    TOKENS: tl.constexpr, WIDTH: tl.constexpr, HEADS: tl.constexpr,
                    BATCH: tl.constexpr, KB: tl.constexpr, KH: tl.constexpr, KW: tl.constexpr,
                    VB: tl.constexpr, VH: tl.constexpr, VW: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    x = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    column = x % WIDTH
    token = x // WIDTH % TOKENS
    outer = x // (WIDTH * TOKENS)
    slot = tl.load(metadata + row, row < HOT, 0)
    ordinal = tl.load(metadata + COUNT + row, row < HOT, 0)
    if row < HOT:
        value = tl.load(pool + slot * STRIDE + x, x < PAGE, 0)
        target = outer * LENGTH * WIDTH + (ordinal * TOKENS + token) * WIDTH + column
        tl.store(output + target, value, x < PAGE)
    else:
        old = (x < PAGE) & (token < TAIL - 1)
        new = (x < PAGE) & (token == TAIL - 1)
        batch = outer % (BATCH * HEADS) // HEADS
        head = outer % HEADS
        key = tl.load(keys + batch * KB + head * KH + column * KW, new & (outer < BATCH * HEADS), 0)
        val = tl.load(values + batch * VB + head * VH + column * VW, new & (outer >= BATCH * HEADS), 0)
        previous = tl.load(tail + x, old, 0)
        incoming = tl.where(outer < BATCH * HEADS, key, val)
        tl.store(tail + x, incoming, new)
        tail_target = outer * LENGTH * WIDTH + (PAGES * TOKENS + token) * WIDTH + column
        tl.store(output + tail_target, tl.where(old, previous, incoming), old | new)


def scatter_appended_pages(pool, metadata, output, count: int, elements: int,
                           shape: tuple[int, ...], pages: int, tail_tokens: int,
                           tail, keys, values) -> None:
    batch, heads, tokens, width = shape
    _scatter_append[(count + 1, triton.cdiv(elements, 256))](
        pool, metadata, tail, keys, values, output, count, pages, tail_tokens, output.shape[-2],
        metadata.shape[1], elements, pool.shape[-1], tokens, width, heads, batch,
        keys.stride(0), keys.stride(1), keys.stride(3),
        values.stride(0), values.stride(1), values.stride(3), 256)
