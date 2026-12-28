"""Persistent W2.25 pages for legacy F3008. The v2 single-file loader already stores them."""
from pathlib import Path
from contextlib import contextmanager
import ctypes as c
import hashlib
import json
import mmap
import os
import shutil
import tempfile

import numpy as np

BLOCK = 7077888


def digest(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def signature(root, src, mask):
    s = src.stat()
    return {"format": "F3008-w2-1", "bytes": int(mask.sum()) * BLOCK,
            "routes": hashlib.sha256(mask.astype("u1").tobytes()).hexdigest(),
            "source": [s.st_size, s.st_mtime_ns, s.st_ino],
            "layout": digest(src.parent / "layout.json"),
            "lut": digest(root / "w2map.npz"),
            "encoder": digest(root / "small4_cache.dll")}


def paths(root):
    return root / "F3008-W2-v1.cold", root / "F3008-W2-v1.json"


def seal(root, sig, sha):
    path, meta = paths(root)
    if path.stat().st_size != sig["bytes"]:
        raise RuntimeError("Incomplete cold cache")
    with tempfile.NamedTemporaryFile("w", dir=root, delete=False, encoding="utf8") as f:
        json.dump(dict(sig, sha256=sha), f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, meta)


@contextmanager
def pages(r, src, cold, root):
    import msvcrt
    path, meta = paths(root)
    sig = signature(root, src, cold)
    n = sig["bytes"]
    if not n:
        yield None, False
        return
    for p in (path, meta, root / "F3008-W2-v1.lock"):
        if p.is_symlink() or (p.exists() and (p.stat().st_nlink != 1 or not p.is_file())):
            raise RuntimeError("Refusing linked cache file")
    with (root / "F3008-W2-v1.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            old = json.loads(meta.read_bytes()) if meta.exists() else {}
        except (ValueError, UnicodeError):
            old = {}
        valid = (path.is_file() and path.stat().st_size == n and
                 all(old.get(k) == v for k, v in sig.items()))
        if valid:
            # Hash the actual mapping to pre-fault it before the worker starts decoding.
            f = path.open("rb")
            mm = mmap.mmap(f.fileno(), n, access=mmap.ACCESS_READ)
            valid = hashlib.sha256(mm).hexdigest() == old.get("sha256")
            if not valid:
                mm.close()
                f.close()
        if valid:
            print("W2.25 cache verified, read-only", n, flush=True)
        else:
            if shutil.disk_usage(root).free < n + 10 * (1 << 30):
                raise OSError("Not enough space for initial cold cache")
            print("Creating persistent W2.25 cache", n, flush=True)
            if meta.exists():
                meta.unlink()
            if path.exists():
                path.unlink()
            f = path.open("x+b")
            f.truncate(n)
            mm = mmap.mmap(f.fileno(), n, access=mmap.ACCESS_WRITE)
        r.mapped.extend([f, mm])
        yield np.frombuffer(mm, "u1").ctypes.data, valid
        if not valid:
            mm.flush()
            os.fsync(f.fileno())
            if sig != signature(root, src, cold):
                raise RuntimeError("Source changed while creating cache")
            seal(root, sig, digest(path))
            print("W2.25 cache saved", flush=True)


def fill_cached(r, hot, cold, root):
    src = r.path.parent.parent / "DS-V4-Flash-Preview-MXFP4-BF16.gguf"
    layout = json.loads((src.parent / "layout.json").read_bytes())
    base, n = 5335456, 4456448
    if src.stat().st_size != 161869607392 or base + max(v[0]+v[1] for v in layout.values()) != src.stat().st_size:
        raise ValueError("Invalid original MXFP4 file")
    r.lib.rare_bind.argtypes = [c.c_int, c.c_int, c.c_void_p]
    count = 0
    with pages(r, src, cold, root) as (addr, cached), src.open("rb", buffering=0) as fd:
        for i in range(3,41):
            if cached:
                for k in np.where(cold[i])[0]:
                    r.check(r.lib.rare_bind(i, int(k), addr + BLOCK * count))
                    count += 1
            ids = np.where(hot[i] if cached else hot[i] | cold[i])[0]
            for a in range(0, len(ids), 16):
                group = ids[a:a+16]
                v = np.empty((len(group), 3, n), "u1")
                for wi,part in ((1,0),(2,2),(3,1)):
                    p,total,ty,_ = layout[f"layers.{i}.ffn.experts.0.w{wi}.weight"]
                    if total != n*256 or ty != "MXFP4":
                        raise ValueError("Incorrect MXFP4 slice")
                    for j,k in enumerate(group):
                        fd.seek(base + p + int(k)*n)
                        if fd.readinto(v[j,part]) != n:
                            raise IOError("short read")
                for j,k in enumerate(group):
                    if hot[i,k]:
                        r.check(r.lib.upgrade_mx(i,int(k),v[j].ctypes.data))
                    else:
                        r.check(r.lib.rare_put(i,int(k),v[j].ctypes.data,addr+BLOCK*count))
                        count += 1
            if i % 5 == 0:
                print("MX restoration + W2 cache through layer", i, count, flush=True)
        if count != int(cold.sum()):
            raise RuntimeError("Cache route count mismatch")
