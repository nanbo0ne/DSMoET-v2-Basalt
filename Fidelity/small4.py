"""Local DeepSeek V4 Flash Preview port. One process, one prompt at a time."""

import sys, ctypes as c, time, json, hashlib, subprocess, os
from pathlib import Path
from format_v2 import HERE as root, inspect_pack, model_path, sizes, layer_key, MX, IQ, OUTER, ensure
from tokenizers import Tokenizer
import numpy as np, psutil

GiB = 1 << 30
context = int(os.environ.get("BS_D4_CONTEXT", "204800"))
if not 2048 <= context <= 204800 or context % 128:
    raise ValueError("Context must be a multiple of 128 in [2048,204800]")
path = model_path()
proc = psutil.Process()
import mmap

mapped = []


def commit():
    p = (c.c_size_t * 16)()
    c.windll.psapi.GetPerformanceInfo(c.byref(p), c.sizeof(p))
    return [round(p[i] * p[10] / GiB, 2) for i in [1, 2]]


_gpu = None


def sensor():
    global _gpu
    if _gpu is None:
        try:
            nv = c.WinDLL(str(Path(os.environ["SystemRoot"]) / "System32" / "nvml.dll"))
            if nv.nvmlInit_v2():
                raise OSError
            import atexit

            atexit.register(nv.nvmlShutdown)
            h = c.c_void_p()
            if nv.nvmlDeviceGetHandleByIndex_v2(0, c.byref(h)):
                raise OSError
            _gpu = nv, h
        except Exception:
            _gpu = False
    if _gpu:
        nv, h = _gpu
        m = (c.c_ulonglong * 3)()
        t = c.c_uint()
        if not nv.nvmlDeviceGetTemperature(h, 0, c.byref(t)) and not nv.nvmlDeviceGetMemoryInfo(h, m):
            return m[1] / 1048576, t.value
    return list(
        map(
            float,
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.free,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
            )
            .strip()
            .split(","),
        )
    )


def guard():
    v, temp = sensor()
    r = psutil.virtual_memory().available / GiB
    if temp >= 85 or r < 4 or v < 2500:
        raise RuntimeError(f"Resource limit, free RAM {r:.1f} GiB, free VRAM {v:.0f} MiB, GPU {temp} C")
    return dict(
        free_vram=round(v / 1024, 3),
        temp=temp,
        free_ram=round(r, 3),
        rss=round(proc.memory_info().rss / GiB, 3),
        read=proc.io_counters().read_bytes,
        disk={k: v.read_bytes for k, v in psutil.disk_io_counters(perdisk=True).items()},
    )


def check(code):
    if code:
        raise RuntimeError("CUDA/engine status " + str(code))


def setup():
    global tok, lib
    start = time.perf_counter()
    initial = guard()
    base_commit = commit()[0]
    expected = (
        7.329218626022339
        + 103.21875
        + context * 6880 / GiB
        + float(os.getenv("BS_RESERVE", "4.8"))
        + 7.03
        + int(os.getenv("BS_SLOTS", "4")) * 0.341
        + (int(os.getenv("BS_PROMOTE", "0")) * 3.5625 - int(os.getenv("BS_RARE", "0")) * 2.4375) / 1024
    )
    for attempt in range(13):
        if initial["free_ram"] + initial["free_vram"] >= expected + 0.03:
            break
        if attempt % 4 == 0:
            print(
                "Settling GPU/RAM",
                initial["free_ram"],
                initial["free_vram"],
                round(expected, 3),
                flush=True,
            )
        time.sleep(1)
        initial = guard()
        base_commit = commit()[0]
    print("Resources", initial, flush=True)
    f = inspect_pack(path)
    meta = json.loads(f.read("meta"))
    assert meta["arch"] == "deepseek4" and meta["geometry"]["block_count"] == 43
    names = json.loads(f.read("preview/names"))
    tokens = f.read("preview/tokenizer.json")
    assert (
        hashlib.sha256(tokens).hexdigest()
        == "8f9f37ca37fdc4f5fd36d5cf4d3b0e8392edb4e894fd10cc0d70b4957c8633cf"
    )
    tok = Tokenizer.from_str(tokens.decode())
    matrix = meta["tensors"]
    off, size = f.section("preview/dense")
    # This is the *virtual*, all-IQ3 middle-layer reference, used only
    # for the identical GPU/host placement budget. Real offsets are per layer.
    esize = int(103.21875 * GiB)
    original_size = size
    compact = []
    size = 0
    for k, alias in sorted(names.items(), key=lambda kv: matrix.get(kv[1], {}).get("offset", -1)):
        if alias not in matrix:
            continue
        v = matrix[alias]
        pack = v["type"] == "E4M3_64"
        n = 8192 if k == "embed.weight" else v["bytes"]
        compact.append((v["offset"], v["bytes"], size, pack, k))
        v["offset"] = size
        size = (size + n + 255) // 256 * 256
    assert len(compact) == len(matrix) and sum(x[3] for x in compact) == 365, (
        len(compact),
        len(matrix),
        sum(x[3] for x in compact),
    )
    print("Dense storage GiB", original_size / GiB, "->", size / GiB, flush=True)
    cache = []

    def point(k):
        if not k:
            cache.append(-1)
            return
        m = matrix[names[k]]
        assert m["offset"] < size and m["offset"] % 4 == 0
        cache.append(m["offset"])

    for k in [
        "embed.weight",
        "head.weight",
        "norm.weight",
        "hc_head_fn",
        "hc_head_scale",
        "hc_head_base",
    ]:
        point(k)
    for i in range(43):
        p = f"layers.{i}."
        for k in [
            "hc_attn_fn",
            "hc_attn_scale",
            "hc_attn_base",
            "hc_ffn_fn",
            "hc_ffn_scale",
            "hc_ffn_base",
            "attn_norm.weight",
            "ffn_norm.weight",
            "attn.q_norm.weight",
            "attn.kv_norm.weight",
            "attn.attn_sink",
            "ffn.gate.bias" if i >= 3 else None,
            "attn.compressor.ape" if i >= 2 else None,
            "attn.compressor.norm.weight" if i >= 2 else None,
            "attn.wq_a.weight",
            "attn.wq_b.weight",
            "attn.wkv.weight",
            "attn.wo_a.weight",
            "attn.wo_b.weight",
            "attn.compressor.wkv.weight" if i >= 2 else None,
            "attn.compressor.wgate.weight" if i >= 2 else None,
            "ffn.gate.weight",
            "ffn.shared_experts.w1.weight",
            "ffn.shared_experts.w3.weight",
            "ffn.shared_experts.w2.weight",
            "ffn.gate.tid2eid" if i < 3 else None,
        ]:
            point(p + k if k else None)
    assert len(cache) == 6 + 26 * 43
    ptr = np.array(cache, dtype=np.int64)
    lib = c.CDLL(str(root / "small4.dll"))
    ensure(lib.d4_pack_abi() == 2, "Wrong native library version. Run Build.cmd.")
    P, I, Q = c.c_void_p, c.c_int, c.c_size_t
    lib.init.argtypes = [Q]
    lib.allocate.argtypes = [I, I, I, Q]
    lib.put.argtypes = [I, Q, P, Q]
    lib.bind_offsets.argtypes = [P]
    lib.step.argtypes = [I, I, P]
    check(lib.init(size))
    check(lib.init_choice())
    lib.next_id.argtypes = [I, I]
    check(lib.bind_offsets(ptr.ctypes.data))
    ix = []
    for i in range(2, 43, 2):
        for suffix in [
            "wq_b.weight",
            "weights_proj.weight",
            "compressor.wkv.weight",
            "compressor.wgate.weight",
            "compressor.ape",
            "compressor.norm.weight",
        ]:
            ix.append(matrix[names[f"layers.{i}.attn.indexer." + suffix]]["offset"])
    ix = np.array(ix, np.int64)
    lib.index_init.argtypes = [I, P]
    check(lib.index_init(context, ix.ctypes.data))
    estimate = (size + esize + context * (21 * 320 + 20 * 8)) / GiB
    safety = float(os.environ.get("BS_RESERVE", "4.8"))
    target = max(1, estimate - initial["free_vram"] + safety)
    from triplan import plan_mix, prepare

    promote = int(os.getenv("BS_PROMOTE", "0"))
    assert 0 <= promote <= 4300
    rare_n = int(os.getenv("BS_RARE", "0"))
    assert 0 <= rare_n <= 4096
    recovered = rare_n * 2.4375 / 1024
    extra = promote * (12.75 - 9.1875) / 1024
    target += extra - recovered
    slots = min(int(os.getenv("BS_SLOTS", "22")), int((initial["free_ram"] - target - 7.03) / 0.341))
    # A GPU cache is necessary for the fast graph and for scratch reuse.
    if slots < int(os.getenv("BS_SLOTS", "4")):
        raise RuntimeError(
            "Not enough free RAM for the expert cache. Close other memory-heavy applications."
        )
    if not (
        int(os.getenv("BS_WORKERS", "4")) > 0
        and os.getenv("BS_DEMAND", "1") == "1"
        and os.getenv("BS_RO", "0") == "0"
    ):
        raise ValueError("This profile requires demand mode")
    if slots > 0:
        check(lib.cache_count(slots))
        target += slots * 38 * 9.1875 / 1024
    print("LRU slots/layer", slots, flush=True)
    if initial["free_ram"] < target + 7:
        raise RuntimeError(
            f"Free GPU/RAM first. Need {target + 7:.2f} GiB available RAM with current GPU usage"
        )
    workers = int(os.environ.get("BS_WORKERS", "4"))
    pin = min(
        float(os.environ.get("BS_PIN", "14")),
        max(0, 144.5 - base_commit - initial["free_vram"] + safety),
    )
    fp4 = int(os.getenv("BS_FP4", "5"))
    assert fp4 in (0, 3, 5)
    assert fp4 == 5
    plan, mask, cold = plan_mix(target + recovered, pin, promote, rare_n)
    assert not rare_n or (workers and slots >= 1 and os.getenv("BS_DEMAND", "1") == "1")
    print("W2.25 rare", rare_n, "recovered GiB", round(recovered, 4), flush=True)
    assert not promote or (fp4 == 5 and not np.any(plan[mask]))
    lib.upgrade_mx.argtypes = [I, I, P]
    lib.get_mx.argtypes = [P]
    lib.scale_iq.argtypes = [c.c_float]
    check(lib.scale_iq(float(os.getenv("BS_IQ_GAIN", "1"))))
    print("promoted", int(mask.sum()), "extra GiB", round(extra, 3), flush=True)
    print("SM120a FP4 MMA full MX layers:", fp4, flush=True)
    check(lib.set_fp4(fp4))
    lib.upload_mx.argtypes = [I, I, P]
    overlap = int(os.getenv("BS_OVERLAP", "1"))
    check(lib.overlap_mode(overlap))
    check(lib.set_workers(workers))
    check(lib.set_mode(int(os.environ.get("BS_MODE", "0"))))
    lib.pool_init.argtypes = [I, I, Q, P, P]
    lib.pool_put.argtypes = [I, I, P]
    lib.capture.argtypes = [P] * 3
    lib.traffic_read.argtypes = [P, I]
    check(lib.configure(0))
    print(
        "Context",
        context,
        "host GiB",
        round(target, 2),
        "pin GiB limit",
        round(pin, 2),
        "cpu workers",
        workers,
        flush=True,
    )
    counts = np.zeros(3)
    with open(path, "rb", buffering=0) as fd:
        for src, total, dst, packed, key in compact:
            if key == "embed.weight":
                start_map = (off + src) // 65536 * 65536
                shift = off + src - start_map
                mm = mmap.mmap(fd.fileno(), total + shift, access=mmap.ACCESS_READ, offset=start_map)
                mapped.append(mm)
                arr = np.frombuffer(mm, np.uint8, total, shift)
                _ = int(arr[:4096:64].sum())
                lib.set_emb.argtypes = [P]
                check(lib.set_emb(arr.ctypes.data))
                continue
            fd.seek(off + src)
            for p in range(0, total, 64 << 20):
                n = min(total - p, 64 << 20)
                v = np.fromfile(fd, np.uint8, n)
                if v.size != n:
                    raise IOError("short read")
                check(lib.put(-1, dst + p, v.ctypes.data, n))
        print("dense ready", guard(), flush=True)
        layer_sizes = sizes(mask, cold)
        # The tier planner and the frozen format agree on every expert.
        # Each file-backed range stays alive for the entire worker lifetime.
        cpu_maps = {}
        for i in sorted(range(43), key=lambda k: (plan[k].max() != 1, k)):
            pos, nb = f.section(layer_key(i))
            row = plan[i]
            ensure(nb == int(layer_sizes[i].sum()) and pos % 65536 == 0, "Bad expert layer section")
            ty, b = (39, MX) if i in OUTER else (18, IQ)
            addr = None
            if row.max() == 2:
                mm = mmap.mmap(fd.fileno(), nb, access=mmap.ACCESS_READ, offset=pos)
                cpu_maps[i] = mm
                mapped.append(mm)
                addr = np.frombuffer(mm, np.uint8).ctypes.data
            info = row.copy()
            info[mask[i]] = 3
            info[cold[i]] = 4
            check(lib.pool_init(i, ty, b, info.ctypes.data, addr))
        print("pool allocation done", commit(), guard(), flush=True)
        prepare(sys.modules[__name__], f.read("preview/codebook"))
        for i in range(43):
            pos, nb = f.section(layer_key(i))
            row = plan[i]
            fd.seek(pos)
            offset = 0
            for k, b in enumerate(layer_sizes[i]):
                b = int(b)
                counts[int(row[k])] += b / GiB
                if row[k] == 2:
                    # Touch all 4 KiB pages so ordinary decode need not fetch cold weights from storage.
                    buf = np.frombuffer(cpu_maps[i], np.uint8, b, offset)
                    _ = int(buf[::4096].sum())
                    fd.seek(b, 1)
                else:
                    v = np.fromfile(fd, np.uint8, b)
                    if v.size != b:
                        raise IOError("Short expert read")
                    if mask[i, k]:
                        check(lib.upgrade_mx(i, k, v.ctypes.data))
                    else:
                        check(lib.upload_mx(i, k, v.ctypes.data))
                offset += b
            ensure(offset == nb, "Invalid mixed layout")
            if i % 2 == 0 or i == 42:
                print(
                    "loaded",
                    i + 1,
                    "/43",
                    round(time.perf_counter() - start, 2),
                    counts.round(2),
                    commit(),
                    guard(),
                    flush=True,
                )
    registered = 0
    left = len(cpu_maps)
    check(lib.graph_mode(int(os.getenv("BS_GRAPH", "1"))))
    if left and slots and workers and os.getenv("BS_DEMAND", "1") == "1":
        import atexit

        check(lib.start_demand())
        check(lib.graph_mode(int(os.getenv("BS_GRAPH", "1"))))
        atexit.register(lib.stop_demand)
        print("device demand enabled", flush=True)
    elapsed = time.perf_counter() - start
    return dict(
        engine="Basalt CUDA 16c67cba + local Preview adapter, W2.25/IQ3_XXS/MXFP4, Q8_1",
        context=context,
        workers=workers,
        overlap=overlap,
        startup=elapsed,
        initial=initial,
        ready=guard(),
        residency_GiB=counts.tolist(),
        tensor_layers=fp4,
        promoted=promote,
        extra_gib=extra,
        rare_count=rare_n,
        recovered=recovered,
        registered=registered,
        unmapped_layers=left,
        slots=slots,
        commit_GiB=commit(),
    )


def rare():
    v = c.c_ulonglong()
    check(lib.get_rare(c.byref(v)))
    return v.value


def mx():
    v = c.c_ulonglong()
    check(lib.get_mx(c.byref(v)))
    return v.value


def counters():
    t = np.zeros(3, np.uint64)
    check(lib.traffic_read(t.ctypes.data, 1))
    return t.tolist()
