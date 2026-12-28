"""Read-only, process-local NVML collection. Unavailable samples stay null."""

import atexit, ctypes as c, json, os, shutil, time
from pathlib import Path
import psutil
from protocol import PROFILE
import sys

sys.path.insert(0, str(PROFILE))
from format_v2 import masks, model_path

G = 2**30


class Monitor:
    def __init__(self):
        self.dll = None
        self.h = c.c_void_p()
        self.name = "NVIDIA GPU"
        self.status = ""
        self.profile = json.loads((PROFILE / "profile.json").read_bytes())
        try:
            nv = c.WinDLL(str(Path(os.environ["SystemRoot"]) / "System32" / "nvml.dll"))
            if nv.nvmlInit_v2():
                raise RuntimeError("NVML 初始化失败")
            atexit.register(nv.nvmlShutdown)
            if nv.nvmlDeviceGetHandleByIndex_v2(0, c.byref(self.h)):
                raise RuntimeError("未找到 GPU 0")
            s = c.create_string_buffer(128)
            if not nv.nvmlDeviceGetName(self.h, s, len(s)):
                self.name = s.value.decode(errors="replace")
            self.dll = nv
        except Exception as exc:
            self.status = str(exc)
        psutil.cpu_percent()

    def one(self, key, *args, div=1):
        v = c.c_uint()
        if not self.dll:
            return None
        try:
            fn = getattr(self.dll, "nvmlDeviceGet" + key)
            if not fn(self.h, *args, c.byref(v)):
                return round(v.value / div, 2) if div != 1 else v.value
        except (AttributeError, OSError):
            pass
        return None

    def sample(self, ctx):
        free = total = used = util = memutil = None
        if self.dll:
            mem = (c.c_ulonglong * 3)()
            u = (c.c_uint * 2)()
            if not self.dll.nvmlDeviceGetMemoryInfo(self.h, mem):
                total, free, used = [round(x / G, 3) for x in mem]
            if not self.dll.nvmlDeviceGetUtilizationRates(self.h, u):
                util, memutil = u
        ram = psutil.virtual_memory()
        temp = self.one("Temperature", 0)
        pr = self.profile
        need = None
        if free is not None:
            # Mirrors desk4.reserve() for the deployed small4 profile. Final decision belongs to the worker.
            need = round(
                7.329218626022339
                + 103.21875
                + ctx * 6880 / G
                - free
                + pr["reserve"]
                + (pr["promoted"] * 3.5625 - pr["rare"] * 2.4375) / 1024
                + 7.03
                + pr["slots"] * 0.341
                + 0.02,
                2,
            )
        try:
            disk = round(shutil.disk_usage(model_path()).free / G, 2)
        except OSError:
            disk = None
        return dict(
            ts=time.time(),
            gpu=util,
            gpu_mem_busy=memutil,
            vram=used,
            vram_free=free,
            vram_total=total,
            temp=temp,
            power=self.one("PowerUsage", div=1000),
            power_limit=self.one("EnforcedPowerLimit", div=1000),
            rx=self.one("PcieThroughput", 1, div=1024),
            tx=self.one("PcieThroughput", 0, div=1024),
            clock=self.one("ClockInfo", 0),
            cpu=psutil.cpu_percent(),
            ram=round((ram.total - ram.available) / G, 2),
            ram_total=round(ram.total / G, 2),
            ram_free=round(ram.available / G, 2),
            disk_free=disk,
            ram_needed=need,
        )


def map_info():
    import numpy as np

    hot, cold = masks()
    hot[[0, 1, 2, 41, 42]] = True
    if hot.shape != (43, 256) or cold.shape != hot.shape or np.any(hot & cold):
        raise RuntimeError("专家图不匹配。")
    rows = np.ones((43, 256), dtype="u1")
    rows[hot] = 0
    rows[cold] = 2
    return dict(
        layers=43,
        experts=256,
        counts=np.bincount(rows.ravel()).tolist(),
        rows=["".join(map(str, row.tolist())) for row in rows],
    )


if __name__ == "__main__":
    m = Monitor()
    print(m.name, m.status, m.sample(204800), map_info()["counts"])
