#!/usr/bin/env python3
"""Build the optional Linux native KV store with strict compiler diagnostics."""
import argparse
from ctypes.util import find_library
from pathlib import Path
import subprocess
import sys


def checksum_flags(provider: str) -> list[str]:
    library = find_library("deflate") if provider != "zlib" else None
    if provider == "libdeflate" and library is None:
        raise RuntimeError("libdeflate runtime library is unavailable; install libdeflate0")
    if library is None:
        return ["-lz"]
    link = library if Path(library).is_absolute() else f"-l:{library}"
    return ["-DLITEINFER_LIBDEFLATE", link]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("work/native/libliteinfer_store.so"))
    parser.add_argument("--liburing-prefix", type=Path, help="Prefix with include/ and lib/liburing.a")
    parser.add_argument("--crc-provider", choices=["auto", "zlib", "libdeflate"], default="auto",
                        help="Prefer system libdeflate IEEE CRC32 when installed; otherwise zlib")
    args = parser.parse_args()
    if not sys.platform.startswith("linux"):
        parser.error("The native storage module requires Linux")
    source = Path(__file__).resolve().parents[1] / "backends/linux/liteinfer_linux/native/store.c"
    transfer = source.with_name("transfer.c")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp.so")
    flags = []
    if args.liburing_prefix:
        libraries = list((args.liburing_prefix / "lib").glob("**/liburing.a"))
        if len(libraries) != 1:
            parser.error("Expected one liburing.a below PREFIX/lib")
        flags = ["-DLITEINFER_IO_URING", "-isystem", str(args.liburing_prefix / "include"),
                 str(libraries[0])]
    subprocess.run(["cc", "-std=c11", "-O3", "-fPIC", "-shared", "-Wall", "-Wextra",
                    "-Werror", "-Wconversion", str(source), str(transfer), *flags,
                    *checksum_flags(args.crc_provider),
                    "-o", str(temporary)], check=True)
    temporary.replace(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
