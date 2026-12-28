"""Pack the pinned 46-shard Preview directly into the one-file DSMoET v2 layout."""

import argparse
import ctypes as C
import hashlib
import json
import mmap
import os
from pathlib import Path
import shutil
import struct
import sys
import time

import numpy as np
import psutil

from snapshot import check, identity, shard

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Fidelity"))
from format_v2 import (
    HERE,
    ROOT,
    REVISION,
    NAME,
    G,
    MX,
    IQ,
    W2,
    masks,
    sizes,
    layer_key,
    table,
    small_sections,
    inspect_pack,
    disk_bytes,
    schema,
    ensure,
    dictionary,
    dense_layout,
    is_projection,
)
from model_file import ModelWriter, build_header

U = np.uint8
P, I = C.c_void_p, C.c_int


def status(code):
    if code:
        raise RuntimeError(f"CUDA status {code}. Check the driver, SM120 GPU and free resources.")


class Encoder:
    def __init__(self, src, ids):
        # CPU repacking + offline IQ3 and W2.25 kernels. No inference graph is started here.
        self.cpu = C.CDLL(str(HERE / "pack.dll"))
        self.iq = C.CDLL(str(HERE / "encode.dll"))
        self.mx = C.CDLL(str(HERE / "small4.dll"))
        ensure(self.mx.d4_pack_abi() == 2, "Rebuild the native adapter with Build.cmd")
        self.cpu.repack.argtypes = [P, P, P, I]
        self.cpu.repack.restype = None
        self.iq.quant.argtypes = [P, P, I]
        self.mx.encode_rare.argtypes = [P, P]
        self.mx.encode_e4.argtypes = [P, P, I]
        self.mx.config2.argtypes = [P] * 4
        from codebook import generate

        def read_blocks(layer, k, w, num):
            name = shard(layer + 2)
            st = Tensors(src / name, ids[name])
            try:
                key = f"layers.{layer}.ffn.experts.{k}.w{w}."
                out = np.empty((num, 17), dtype=U)
                self.cpu.repack(
                    out.ctypes.data,
                    st.get(key + "weight").ctypes.data,
                    st.get(key + "scale").ctypes.data,
                    num,
                )
                return out
            finally:
                st.close()

        print("Deriving W2.25 codebook from your local weights...", flush=True)
        self.book = generate(read_blocks)
        arr = dictionary(self.book)
        ensure([x.nbytes for x in arr] == [32768, 1024, 1024, 1024], "Wrong W2 codebook")
        status(self.mx.config2(*(x.ctypes.data for x in arr)))

    def expert(self, layer, k, st, size):
        x = np.empty((3, MX // 3), U)
        for slot, w in enumerate((1, 3, 2)):
            key = f"layers.{layer}.ffn.experts.{k}.w{w}."
            src = st.get(key + "weight")
            scale = st.get(key + "scale")
            ensure(len(src) == 4194304 and len(scale) == 262144, "Unexpected MXFP4 source tensor")
            self.cpu.repack(x[slot].ctypes.data, src.ctypes.data, scale.ctypes.data, len(scale))
        if size == MX:
            return x
        ensure(size in (W2, IQ), "Unknown expert type")
        y = np.empty(size, U)
        if size == IQ:
            status(self.iq.quant(x.ctypes.data, y.ctypes.data, x.size // 17))
        else:
            status(self.mx.encode_rare(x.ctypes.data, y.ctypes.data))
        return y


class Tensors:
    """One ordinary safetensors file. The SHA-256 lock was checked before any tensor access."""

    def __init__(self, path, expected, cache=False):
        ensure(identity(path) == expected, "Source changed: " + path.name)
        self.fd = path.open("rb", buffering=0)
        n = struct.unpack("<Q", self.fd.read(8))[0]
        ensure(0 < n <= 64 << 20, "Invalid header")
        self.head = json.loads(self.fd.read(n))
        self.base = 8 + n
        self.mapping = None
        if cache and psutil.virtual_memory().available > 10 * G:
            self.data = np.fromfile(self.fd, dtype=U, count=expected[1] - self.base)
            ensure(self.data.size == expected[1] - self.base, "Short shard")
            self.base = 0
        else:
            self.mapping = mmap.mmap(self.fd.fileno(), 0, access=mmap.ACCESS_READ)
            self.data = self.mapping

    def get(self, key):
        start, end = self.head[key]["data_offsets"]
        return np.frombuffer(self.data, dtype=U, count=end - start, offset=self.base + start)

    def close(self):
        self.data = None
        if self.mapping is not None:
            self.mapping.close()
        self.fd.close()


def fp8_table():
    i = np.arange(256)
    e = (i >> 3) & 15
    m = i & 7
    a = np.where(e == 0, m / 512.0, (1 + m / 8) * np.exp2(e - 7)) * np.where(i > 127, -1, 1)
    a[(i & 127) == 127] = np.nan
    return a.astype(np.float32)


LUT = fp8_table()


def expand(data, sc, m):
    n = len(data) // m
    ensure(n % 128 == m % 128 == 0 and sc.max() < 255, "Invalid E4M3/E8M0 block")
    index = data.reshape(n // 128, 128, m // 128, 128)
    power = sc.reshape(n // 128, 1, m // 128, 1).astype(np.int32) - 127
    values = np.ldexp(LUT[index], power)
    bits = values.view(np.uint32)
    ensure(np.isfinite(values).all() and not (bits & 65535).any(), "Lossy dense expansion")
    return (bits >> 16).astype(np.uint16)


def dense_tensor(st, key, target):
    info = st.head[key]
    data = st.get(key)
    dt = info["dtype"]
    for off in range(0, len(data), 4 << 20):
        a = data[off : off + (4 << 20)]
        if dt == "F8_E4M3":
            sc = st.get(key[:-6] + "scale")[off // 16384 : (off + len(a)) // 16384]
            out = expand(a, sc, info["shape"][1])
        elif dt == "I64":
            v = a.view(np.int64)
            ensure(v.min() >= 0 and v.max() < 256, "Invalid hash routing table")
            out = v.astype(np.int32)
        elif dt == "BF16" and target == "F32":
            out = a.view(np.uint16).astype(np.uint32) << 16
        else:
            out = a
        # Independent bytes allow the originating shard to be closed even as the writer advances.
        yield out.tobytes()


def dense_chunks(src, ids, encoder):
    index = json.loads((src / "model.safetensors.index.json").read_bytes())["weight_map"]
    t = table()
    matrix = t["meta"]["tensors"]
    layout, total = dense_layout()
    digest = hashlib.sha256()
    stored = 0
    current = None
    st = None
    pos = 0
    try:
        for key, alias in sorted(t["names"].items(), key=lambda kv: matrix[kv[1]]["offset"]):
            dst = matrix[alias]
            if index[key] != current:
                if st:
                    st.close()
                current = index[key]
                st = Tensors(src / current, ids[current])
            gap = dst["offset"] - pos
            ensure(0 <= gap < 4096, "Dense layout gap: " + key)
            if gap:
                digest.update(bytes(gap))
            pos += gap
            desc = layout[alias]
            gap = desc["offset"] - stored
            ensure(0 <= gap < 4096, "Compact layout gap: " + key)
            if gap:
                yield bytes(gap)
            stored += gap
            if is_projection(key):
                data = b"".join(dense_tensor(st, key, dst["type"]))
                digest.update(data)
                pos += len(data)
                inp = np.frombuffer(data, U)
                y = np.empty(desc["bytes"], U)
                status(encoder.mx.encode_e4(inp.ctypes.data, y.ctypes.data, len(data) // 2))
                stored += len(y)
                yield memoryview(y)
            else:
                for out in dense_tensor(st, key, dst["type"]):
                    digest.update(out)
                    yield out
                    pos += len(out)
                    stored += len(out)
            ensure(pos == dst["offset"] + dst["bytes"], "Dense byte count: " + key)
            ensure(stored == desc["offset"] + desc["bytes"], "Packed byte count: " + key)
    finally:
        if st:
            st.close()
    ensure(0 <= t["size"] - pos < 4096, "Unexpected dense size")
    digest.update(bytes(t["size"] - pos))
    ensure(digest.hexdigest() == t["sha256"], "Uncompressed dense reference hash mismatch")
    ensure(0 <= total - stored < 4096, "Unexpected packed size")
    if total > stored:
        yield bytes(total - stored)


def expert_chunks(src, ids, i, encoder, sizes):
    name = shard(i + 2)
    st = Tensors(src / name, ids[name], cache=True)
    try:
        for k, size in enumerate(sizes):
            x = encoder.expert(i, k, st, int(size))
            yield memoryview(x).cast("B")
    finally:
        st.close()


def guard():
    ensure(
        psutil.virtual_memory().available >= 3 * G, "Too little available RAM. Free memory and resume."
    )
    nv = C.WinDLL(str(Path(os.environ["SystemRoot"]) / "System32" / "nvml.dll"))
    status(nv.nvmlInit_v2())
    try:
        device = C.c_void_p()
        temp = C.c_uint()
        major = C.c_int()
        minor = C.c_int()
        status(nv.nvmlDeviceGetHandleByIndex_v2(0, C.byref(device)))
        status(nv.nvmlDeviceGetCudaComputeCapability(device, C.byref(major), C.byref(minor)))
        ensure((major.value, minor.value) == (12, 0), "Expected CUDA compute capability 12.0 on GPU 0")
        status(nv.nvmlDeviceGetTemperature(device, 0, C.byref(temp)))
        ensure(temp.value < 85, "GPU temperature guard. Let the GPU cool and resume later.")
    finally:
        nv.nvmlShutdown()


def checkpoint(writer):
    # Publish a valid prefix of the container. The next interruption can lose at most one layer
    # unless the header itself is damaged. A resumed prefix is independently re-read and hashed.
    f = writer.f
    end = f.tell()
    f.flush()
    os.fsync(f.fileno())
    head = build_header(0, 0, b"\0" * 32, end, [(n, 0, o, b, d) for n, o, b, d in writer.entries])
    f.seek(0)
    f.write(head)
    f.flush()
    os.fsync(f.fileno())
    f.seek(end)


def resume_writer(part):
    import stat

    s = part.lstat()
    ensure(
        stat.S_ISREG(s.st_mode)
        and s.st_nlink == 1
        and not part.is_symlink()
        and not getattr(s, "st_file_attributes", 0) & 0x400,
        "Refusing to resume a linked file",
    )
    old = inspect_pack(part, full=True, partial=True)
    obj = ModelWriter.__new__(ModelWriter)
    obj.path = str(part)
    obj.entries = [(key, *entry) for key, entry in old.sections.items()]
    obj.f = part.open("r+b")
    obj.f.seek(old.part_bytes[0])
    obj.f.truncate()
    return obj


def progress(key, end):
    if not key.startswith("preview/experts/") or int(key[-2:]) % 5 == 2:
        print(f"  Verified {key} ({end / G:.2f} GiB)", flush=True)


def convert(src, dest, resume):
    src = src.resolve(strict=True)
    dest = dest.absolute()
    ensure(dest.suffix.lower() == ".basalt", "Output must end in .basalt")
    part = dest.with_name(dest.name + ".partial")
    ensure(not os.path.lexists(dest), "Output already exists. Use --verify or choose a fresh path.")
    ensure(
        resume or not os.path.lexists(part),
        "A partial file exists. Specify --resume or choose a fresh path.",
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    total = disk_bytes()
    existing = part.stat().st_size if part.is_file() else 0
    ensure(
        shutil.disk_usage(dest.parent).free > total - min(existing, total) + 10 * G,
        f"Allow {total / G:.2f} GiB for the output plus 10 GiB of free space.",
    )
    print("Pinned snapshot", REVISION, "\nOutput", dest, f"({total / G:.2f} GiB)", flush=True)
    t = time.monotonic()
    guard()
    ids = check(src)
    encoder = Encoder(src, ids)
    planned = schema()
    w = resume_writer(part) if part.is_file() else ModelWriter(str(part), exclusive=True)
    try:

        def write(key, chunks):
            if key in existing_keys:
                return
            ensure(list(planned)[len(w.entries)] == key, "Unexpected checkpoint order")
            expected, sha = planned[key]
            ensure(shutil.disk_usage(dest.parent).free > expected + 8 * G, "Output disk is nearly full")
            guard()
            n = w.add_chunks(key, chunks)
            digest = w.entries[-1][-1].hex()
            ensure(n == expected and (not sha or sha == digest), f"Section mismatch: {key} {n} {digest}")
            checkpoint(w)
            print(
                f"  Packed {key:21} {w.f.tell() / G:7.2f}/{total / G:.2f} GiB   {time.monotonic() - t:.1f}s",
                flush=True,
            )

        existing_keys = {x[0] for x in w.entries}
        for k, v in small_sections().items():
            write(k, [v])
        write("preview/tokenizer.json", [(src / "tokenizer.json").read_bytes()])
        write("preview/codebook", [encoder.book])
        write("preview/dense", dense_chunks(src, ids, encoder))
        for i, layer in enumerate(sizes(*masks())):
            write(layer_key(i), expert_chunks(src, ids, i, encoder, layer))
        ensure(all(identity(src / k) == v for k, v in ids.items()), "Source changed during conversion")
        ensure(w.f.tell() == total, "Invalid total length")
        w.close()
    finally:
        if not w.f.closed:
            w.f.close()
    print("Reading every section back from disk...", flush=True)
    inspect_pack(part, full=True, progress=progress)
    ensure(not os.path.lexists(dest), "Destination appeared during conversion")
    part.rename(dest)
    print("Verified pack:", dest, f"({time.monotonic() - t:.1f}s)", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, nargs="?", help="Local folder with the original 46 shards")
    p.add_argument("--output", type=Path, default=ROOT / "models" / NAME)
    p.add_argument(
        "--resume", action="store_true", help="Recheck an interrupted partial file and continue"
    )
    p.add_argument("--verify", type=Path, metavar="PACK", help="Verify all sections of an existing pack")
    args = p.parse_args()
    if args.verify:
        if args.source or args.resume:
            p.error("Use --verify without a source or --resume")
        path = args.verify.resolve(strict=True)
        inspect_pack(path, full=True, progress=progress)
        print("All packed sections match their checksums.", flush=True)
    elif args.source:
        path = args.output.absolute()
        convert(args.source, path, args.resume)
    else:
        p.error("Pass a Preview source directory or --verify PACK")


if __name__ == "__main__":
    main()
