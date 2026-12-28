"""Read-only verification of the original, text-only DeepSeek-V4-Flash snapshot."""

import hashlib
import json
import sys
import time
from pathlib import Path

LOCK = json.loads(Path(__file__).with_name("preview.json").read_bytes())
REV = "60d8d70770c6776ff598c94bb586a859a38244f1"
GIB = 1 << 30


def require(condition, why):
    if not condition:
        raise ValueError(why)


def shard(i):
    return f"model-{i:05d}-of-00046.safetensors"


def checksum(path):
    h = hashlib.sha256()
    with path.open("rb", buffering=0) as src:
        buf = bytearray(8 << 20)
        view = memoryview(buf)
        while n := src.readinto(buf):
            h.update(view[:n])
    return h.hexdigest()


def identity(path):
    s = path.stat()
    return (s.st_ino, s.st_size, s.st_mtime_ns)


def check(src, hashes=True):
    expected = {shard(i) for i in range(1, 47)}
    expected.update(
        [
            "config.json",
            "generation_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "model.safetensors.index.json",
        ]
    )
    require(
        LOCK["repo"] == "deepseek-ai/DeepSeek-V4-Flash"
        and LOCK["revision"] == REV
        and set(LOCK["files"]) == expected,
        "Wrong file lock",
    )
    files = LOCK["files"]
    ids = {}
    for name, desc in files.items():
        path = src / name
        require(path.is_file(), f"Missing {path}")
        ids[name] = identity(path)
        require(
            ids[name][1] == desc["size"], f"Size mismatch: {name}. This build requires Preview {REV}."
        )
    print(
        f"Source: 46 shards + 5 metadata files, {sum(v[1] for v in ids.values()) / GIB:.2f} GiB",
        flush=True,
    )
    if hashes:
        t = time.monotonic()
        amount = 0
        for i, name in enumerate(sorted(files), 1):
            path = src / name
            require(
                checksum(path) == files[name]["sha256"] and ids[name] == identity(path),
                f"Unexpected SHA-256 or file changed: {path}",
            )
            amount += ids[name][1]
            if i % 5 == 0 or i == len(files):
                print(
                    f"  SHA-256 {i:2}/{len(files)}   {amount / GIB:.1f} GiB   {time.monotonic() - t:.1f} s",
                    flush=True,
                )
    return ids


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python tools/snapshot.py PATH_TO_PREVIEW")
    check(Path(sys.argv[1]).resolve())
