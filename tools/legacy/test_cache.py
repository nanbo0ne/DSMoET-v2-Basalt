"""Offline lifecycle regression. Uses synthetic pages only, under 8 MiB."""
import ctypes
from pathlib import Path
import tempfile
from types import SimpleNamespace
import numpy as np
from cold_cache import BLOCK, pages, paths

def run_test():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        src = root / "source"
        for f in (src, root / "layout.json", root / "w2map.npz", root / "small4_cache.dll"):
            f.write_bytes(b"fixture")
        path, meta = paths(root)
        mask = np.array([True,False])
        for step, expected in enumerate([False, True, False, True, False]):
            if step == 2:
                with path.open("r+b") as f:
                    f.write(b"corrupt")
            if step == 4:
                mask = ~mask
            runtime = SimpleNamespace(mapped=[])
            before = path.stat().st_mtime_ns if path.exists() else None
            with pages(runtime, src, mask, root) as (ptr, cached):
                assert cached == expected
                if cached:
                    assert ctypes.string_at(ptr, 16) == bytes([7])*16
                    assert runtime.mapped[1].size() == BLOCK
                    assert memoryview(runtime.mapped[1]).readonly
                else:
                    ctypes.memset(ptr,7,BLOCK)
            for handle in reversed(runtime.mapped):
                handle.close()
            assert meta.exists()
            if cached:
                assert path.stat().st_mtime_ns == before
        print("Cache creation, reuse, corruption and mask invalidation passed")

if __name__ == "__main__":
    run_test()
