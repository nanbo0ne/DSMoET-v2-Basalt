"""Preflight for the single-GPU Windows Preview adapter."""

import ctypes as c
import json
import os
from pathlib import Path
import sys
import time

import psutil

from format_v2 import HERE, G, inspect_pack, ensure, masks


def read(name):
    return json.loads((HERE / name).read_bytes())


def check_files(r, config):
    ensure(
        sys.platform == "win32" and c.sizeof(c.c_void_p) == 8 and sys.flags.optimize == 0,
        "Use 64-bit Windows Python without -O or PYTHONOPTIMIZE.",
    )
    ensure(
        os.environ.get("CUDA_VISIBLE_DEVICES", "") in ("", "0"),
        "Use GPU 0 without CUDA remapping. This adapter monitors GPU 0 through NVML.",
    )
    inspect_pack(r.path)
    hot, cold = masks()
    ensure(
        (int(hot.sum()), int(cold.sum())) == (config["promoted"], config["rare"]),
        "Model and expert map are inconsistent.",
    )
    lib = c.CDLL(str(HERE / "small4.dll"))
    ensure(lib.d4_pack_abi() == 2 and hasattr(lib, "rolling_state"), "This package needs the v2 DLL. Run Build.cmd.")
    nv = c.WinDLL(str(Path(os.environ["SystemRoot"]) / "System32" / "nvml.dll"))
    ensure(nv.nvmlInit_v2() == 0, "NVML failed. Check the NVIDIA driver.")
    try:
        device = c.c_void_p()
        major = c.c_int()
        minor = c.c_int()
        ensure(
            nv.nvmlDeviceGetHandleByIndex_v2(0, c.byref(device)) == 0
            and nv.nvmlDeviceGetCudaComputeCapability(device, c.byref(major), c.byref(minor)) == 0
            and (major.value, minor.value) == (12, 0),
            "Windows SM120 GPU 0 is required",
        )
    finally:
        nv.nvmlShutdown()


def reserve(r, config):
    for i in range(7):
        vr, temp = r.sensor()
        ram = psutil.virtual_memory().available / G
        base = 7.329218626022339 + 103.21875 + r.context * 6880 / G
        change = (config["promoted"] * 3.5625 - config["rare"] * 2.4375) / 1024
        required = base - vr / 1024 + config["reserve"] + change + 7.03 + config["slots"] * 0.341
        if temp >= 85:
            raise RuntimeError(f"GPU {temp:.1f} °C. Allow it to cool before retrying.")
        if vr >= 86.5 * 1024 and ram > required + 0.02:
            break
        if i == 6:
            raise RuntimeError(
                f"空闲显存 {vr / 1024:.1f} GiB，内存 {ram:.1f} GiB。"
                f"当前需至少 86.5 GiB 空闲显存及约 {required:.1f} GiB 可用内存。请关闭其他占用或降低上下文。"
            )
        print(f"等待其他任务释放显存或内存… 当前空闲 {vr / 1024:.1f} / {ram:.1f} GiB")
        time.sleep(2)
    used, limit = r.commit()
    # A system-managed pagefile may be on a different volume from the program or weights.
    if limit - used < 101:
        print("请确认 Windows 已启用系统管理的页面文件，所在盘有足够的扩展空间。")
    print(
        f"当前空闲显存 {vr / 1024:.1f} GiB、内存 {ram:.1f} GiB。Windows 提交 {used:.1f}/{limit:.1f} GiB。"
    )
