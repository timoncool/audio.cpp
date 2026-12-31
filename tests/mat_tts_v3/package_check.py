"""Inspect flat Studio server packages without extracting or running members."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import stat
import sys
import tarfile
import zipfile


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(stream):
    sha = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        sha.update(block)
    return sha.hexdigest()


def check_binary(header, platform, executable):
    if platform == "linux":
        require(header[:7] == b"\x7fELF\x02\x01\x01" and header[18:20] == b"\x3e\x00",
                "expected x86-64 ELF")
        require(int.from_bytes(header[16:18], "little") in ((2, 3) if executable else (3,)),
                "wrong ELF type")
    elif platform == "windows":
        require(header.startswith(b"MZ"), "not PE")
        offset = int.from_bytes(header[60:64], "little")
        require(header[offset:offset+6] == b"PE\0\0\x64\x86", "expected x64 PE")
        flags = int.from_bytes(header[offset+22:offset+24], "little")
        require(bool(flags & 2) and bool(flags & 0x2000) != executable, "wrong PE type")
    else:
        require(header[:8] == b"\xcf\xfa\xed\xfe\x0c\0\0\x01", "expected arm64 Mach-O")
        require(int.from_bytes(header[12:16], "little") == (2 if executable else 6),
                "wrong Mach-O type")


def inspect(stream, filename, platform, arch, backend, source_sha, executable_sha256, ort_sha256):
    windows = platform == "windows"
    require((platform, arch, backend) in {
        ("windows", "x64", "cpu"), ("windows", "x64", "cuda"),
        ("linux", "x64", "cpu"), ("linux", "x64", "cuda"),
        ("linux", "x64", "vulkan"), ("windows", "x64", "vulkan"),
        ("macos", "arm64", "metal")}, "unsupported platform, arch or backend")
    require(re.fullmatch("[0-9a-f]{40}", source_sha) and source_sha != "0"*40, "invalid source SHA")
    exe = "audiocpp_server.exe" if windows else "audiocpp_server"
    ort = {"windows": "onnxruntime.dll", "linux": "libonnxruntime.so",
           "macos": "libonnxruntime.dylib"}[platform]
    hashes = {}
    seen = set()

    def member(name, size, data, mode):
        require(re.fullmatch(r"[A-Za-z0-9_+.-]+", name) and not name.endswith("."),
                f"unsafe member: {name!r}")
        require(name.lower() not in seen, f"duplicate member: {name}")
        seen.add(name.lower())
        require(0 < size <= 2**31 and len(seen) <= 128, f"invalid member size or count: {name}")
        if name == "mat-server.txt":
            expected = f"mat_tts_v3 {source_sha} {'cpu' if backend == 'vulkan' else backend}"
            require(data.read(128).decode("ascii").splitlines() == [expected] and size < 128,
                    "family, source SHA or backend mismatch")
        elif name in ("LICENSE", "LICENSE-onnxruntime", "ThirdPartyNotices.txt"):
            require(size <= 16*1024*1024, "oversized notice")
            data.read().decode("utf-8")
        else:
            library = {
                "windows": r"(?:ggml|cublasLt|cublas|cudart|cufft|nvrtc|libomp|vcruntime|msvcp|vcomp140)[\w.-]*\.dll",
                "linux": r"lib(?:ggml[\w.-]*|gomp)\.so(?:\.\d+)*",
                "macos": r"lib(?:ggml|omp|espeak)[\w.-]*\.dylib",
            }[platform]
            require(name in (exe, ort) or re.fullmatch(library, name), f"unexpected member: {name}")
            if name == exe and not windows:
                require(mode & 0o100, "server not executable")
            header = data.read(65536)
            check_binary(header, platform, name == exe)
            sha = hashlib.sha256(header)
            for block in iter(lambda: data.read(1024 * 1024), b""):
                sha.update(block)
            hashes[name] = sha.hexdigest()

    archive_hash = digest(stream)
    length = stream.tell()
    stream.seek(0)
    if windows:
        with zipfile.ZipFile(stream) as archive:
            for item in archive.infolist():
                mode = item.external_attr >> 16
                require(item.orig_filename == item.filename and stat.S_IFMT(mode) in (0, stat.S_IFREG)
                        and not item.external_attr & 0x410, "unsafe ZIP entry")
                with archive.open(item) as data:
                    member(item.filename, item.file_size, data, mode)
    else:
        with tarfile.open(fileobj=stream, mode="r|gz") as archive:
            for item in archive:
                if item.isdir() and item.name == ".":
                    continue
                require(item.type in (tarfile.REGTYPE, tarfile.AREGTYPE) and not item.issparse(),
                        "unsafe tar entry")
                with archive.extractfile(item) as data:
                    member(item.name.removeprefix("./"), item.size, data, item.mode)
    require("mat-server.txt" in seen, "missing build metadata")
    require(exe in hashes and hashes[exe] == executable_sha256, "missing or substituted server")
    require(ort in hashes and hashes[ort] == ort_sha256, "missing or substituted ORT")
    return dict(platform=platform, arch=arch, backend=backend, source_sha=source_sha,
                filename=filename, bytes=length, sha256=archive_hash, executable_sha256=hashes[exe],
                ORT=dict(filename=ort, sha256=hashes[ort]))


def self_test():
    source = "a"*40
    server = b"MZ"+bytes(58)+b"\x40\0\0\0PE\0\0\x64\x86"+bytes(16)+b"\x02\0"
    runtime = server[:-1]+b"\x20"
    entries = [("audiocpp_server.exe", server), ("onnxruntime.dll", runtime),
               ("mat-server.txt", f"mat_tts_v3 {source} cuda\n".encode())]

    def check(files):
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w") as archive:
            for name, content in files:
                archive.writestr(name, content)
        stream.seek(0)
        return inspect(stream, "test.zip", "windows", "x64", "cuda", source,
                       hashlib.sha256(server).hexdigest(), hashlib.sha256(runtime).hexdigest())

    require(check(entries)["backend"] == "cuda", "ZIP test failed")
    for files, reason in [
        (entries[1:], "server"), (entries[::2], "ORT"), (entries[:2], "metadata"),
        ([("audiocpp_server.exe", server+b"x")]+entries[1:], "server"),
        (entries[:2]+[("mat-server.txt", f"mat_tts_v3 {source} cpu".encode())], "mismatch"),
        (entries[:2]+[("mat-server.txt", b"mat_tts_v3 unknown cuda")], "mismatch"),
        (entries+[("../other", b"x")], "unsafe"), (entries+[("ONNXRUNTIME.DLL", runtime)], "duplicate"),
        (entries+[("int8.safetensors", b"x")], "unexpected"),
        (entries+[("other.exe", server)], "unexpected"),
    ]:
        try:
            check(files)
        except ValueError as error:
            require(reason in str(error), str(error))
        else:
            raise AssertionError(f"accepted invalid archive: {reason}")

    prefix = b"\xcf\xfa\xed\xfe\x0c\0\0\x01"+bytes(4)
    server, runtime = prefix+b"\x02\0\0\0", prefix+b"\x06\0\0\0"
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w:gz") as archive:
        for name, content in [("./audiocpp_server", server), ("./libonnxruntime.dylib", runtime),
                              ("./mat-server.txt", f"mat_tts_v3 {source} metal\n".encode())]:
            item = tarfile.TarInfo(name)
            item.mode = 0o755
            item.size = len(content)
            archive.addfile(item, io.BytesIO(content))
    stream.seek(0)
    result = inspect(stream, "test.tar.gz", "macos", "arm64", "metal", source,
                     hashlib.sha256(server).hexdigest(), hashlib.sha256(runtime).hexdigest())
    require(result["sha256"] == hashlib.sha256(stream.getvalue()).hexdigest(), "tar hash mismatch")
    elf = b"\x7fELF\x02\x01\x01" + bytes(9) + b"\x03\x00\x3e\x00" + bytes(44)
    for backend in ("vulkan", "cpu", "cuda"):
        stream = io.BytesIO()
        mat = "cpu" if backend == "vulkan" else backend
        with tarfile.open(fileobj=stream, mode="w:gz") as archive:
            for name, content in [("audiocpp_server", elf), ("libonnxruntime.so", elf),
                                  ("libgomp.so.1", elf), ("libggml-cpu-x64.so", elf),
                                  ("mat-server.txt", f"mat_tts_v3 {source} {mat}\n".encode())]:
                item = tarfile.TarInfo(name)
                item.mode, item.size = 0o755, len(content)
                archive.addfile(item, io.BytesIO(content))
        stream.seek(0)
        digest_elf = hashlib.sha256(elf).hexdigest()
        inspect(stream, "linux.tar.gz", "linux", "x64", backend, source, digest_elf, digest_elf)
    print("OK: ZIP and tar.gz, 10 rejection cases")


def main():
    if sys.argv[1:] == ["--self-test"]:
        self_test()
        return
    parser = argparse.ArgumentParser(description=__doc__, epilog="Run --self-test alone for fixtures.")
    parser.add_argument("archive", type=Path)
    for field in ("platform", "arch", "backend", "source-sha", "executable-sha256", "ort-sha256"):
        parser.add_argument("--"+field, required=True)
    args = vars(parser.parse_args())
    path = args.pop("archive")
    with path.open("rb") as stream:
        print(json.dumps(inspect(stream, path.name, **args)))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, tarfile.TarError, zipfile.BadZipFile) as error:
        sys.exit(f"package rejected: {error}")
