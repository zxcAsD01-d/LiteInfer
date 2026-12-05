#!/usr/bin/env python3
"""Package a built gateway and tracked support files without local state."""
import argparse
import gzip
import hashlib
from pathlib import Path
import subprocess
import sys
import tarfile


TARGETS = ("x86_64-unknown-linux-gnu", "aarch64-apple-darwin", "x86_64-apple-darwin")


def support_files() -> list[Path]:
    names = subprocess.check_output(["git", "ls-files", "-z"]).decode().split("\0")
    prefixes = ("docs/", "examples/", "backends/linux/", "benchmarks/", "licenses/")
    scripts = {"scripts/benchmark_linux_kv.py", "scripts/benchmark_linux_storage.py",
               "scripts/build_linux_native.py", "scripts/report_linux_benchmarks.py",
               "scripts/smoke_release.py"}
    return [Path(name) for name in names if name and (name.startswith(prefixes) or
            name in scripts or name in {"LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md",
            "assets/LUCIDE-LICENSE.txt", "README.md", "CHANGELOG.md"})]


def license_bundle(target: str, output: Path) -> list[tuple[Path, str]]:
    notices = output / "THIRD_PARTY_RUST_LICENSES.md"
    subprocess.run([sys.executable, "scripts/generate-third-party-licenses.py",
                    str(Path.cwd()), str(notices), target], check=True)
    sysroot = Path(subprocess.check_output(["rustc", "--print", "sysroot"]).decode().strip())
    standard = sysroot / "share/doc/rust/COPYRIGHT-library.html"
    return [(notices, notices.name), (standard, "RUST-STANDARD-LIBRARY-COPYRIGHT.html")]


def package(target: str, binary: Path, output: Path) -> Path:
    if not binary.is_file():
        raise FileNotFoundError(binary)
    epoch = int(subprocess.check_output(["git", "show", "-s", "--format=%ct", "HEAD"]))
    output.mkdir(parents=True, exist_ok=True)
    archive = output / f"liteinfer-{target}.tar.gz"
    extra = license_bundle(target, output)
    with archive.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=epoch) as zipped:
        with tarfile.open(fileobj=zipped, mode="w") as tar:
            for path, name in [(binary, "liteinfer")] + extra + [(p, p.as_posix()) for p in support_files()]:
                info = tar.gettarinfo(str(path), arcname=name)
                info.uid = info.gid = 0
                info.uname = info.gname = ""
                info.mtime = epoch
                info.mode = 0o755 if name == "liteinfer" else 0o644
                with path.open("rb") as file:
                    tar.addfile(info, file)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    archive.with_suffix(archive.suffix + ".sha256").write_text(f"{digest}  {archive.name}\n")
    return archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=TARGETS, required=True)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--output", type=Path, default=Path("dist"))
    args = parser.parse_args()
    binary = args.binary or Path("target") / args.target / "release/liteinfer"
    print(package(args.target, binary, args.output))


if __name__ == "__main__":
    main()
