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
