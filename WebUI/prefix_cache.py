"""Single-branch prefix reuse. Nothing is serialized to disk."""
import ctypes as ct
import time

import psutil


class Pressure(Exception):
    """Recoverable request-level resource limit. CUDA errors are still fatal."""


def headroom(engine, check):
    # Preserve the original limits. Let transient desktop usage settle instead
    # of killing the CUDA worker and invalidating the whole model.
    for attempt in range(21):
        check()
        mib, temp = engine.sensor()
        ram = psutil.virtual_memory().available / (1 << 30)
        if temp < 85 and ram >= 4 and mib >= 2500:
            return mib / 1024
        if attempt < 20:
            time.sleep(0.25)
    raise Pressure(f"资源保护暂停本次请求，模型仍驻留。剩余显存 {mib:.0f} MiB，"
                   f"内存 {ram:.1f} GiB，温度 {temp} °C。释放资源后重试。")


def group_size(engine, remaining, free):
    if remaining < 256:
        return 0
    # Small tails are shared between the last two groups. A low-memory
    # fallback processes at most 64 positions before checking again.
    block = min(remaining, 6144)
    if 0 < remaining - block < 512:
        block = (remaining // 32) * 16
    while block >= 256:
        needed = ct.c_size_t()
        engine.check(engine.lib.batch_bytes(block, ct.byref(needed)))
        if free - needed.value / (1 << 30) >= 2.76:
            return block
        block //= 2
    return 0


class PrefixCache:
    def __init__(self, engine):
        self.engine = engine
        self.tokens = []
        self.points = {}
        self.live = 0
        self.move = engine.lib.rolling_state
        self.move.argtypes = [ct.c_void_p, ct.c_int, ct.POINTER(ct.c_size_t)]
        self.size = ct.c_size_t()
        engine.check(self.move(None, 0, ct.byref(self.size)))
        if not 0 < self.size.value < 32 << 20:
            raise RuntimeError("Unexpected rolling KV size")

    def reset(self):
        self.tokens.clear()
        self.live = 0
        self.points.clear()

    def begin(self, ids, enabled):
        if not enabled:
            self.reset()
            return 0
        # At least one position is evaluated to produce fresh logits.
        common = 0
        for x, y in zip(self.tokens, ids):
            if x != y or common >= len(ids) - 1:
                break
            common += 1
        self.points = {p: s for p, s in self.points.items() if p <= common}
        at = self.live if 0 < self.live <= common else max(self.points, default=0)
        if at and at != self.live:
            self.engine.check(self.move(self.points[at], 1, ct.byref(self.size)))
        self.tokens = ids[:at]
        self.live = 0
        return at

    def save(self, ids, at):
        if at < 256 or at in self.points:
            return
        if psutil.virtual_memory().available < 5 << 30:
            return
        # Up to eight rolling windows, keeping older anchors when possible.
        if len(self.points) >= 8:
            keys = sorted(self.points)
            drop = min(keys[:-2], key=lambda p: (p & -p, p))
            del self.points[drop]
        try:
            buf = ct.create_string_buffer(self.size.value)
        except MemoryError:
            return
        self.engine.check(self.move(buf, 0, ct.byref(self.size)))
        self.points[at] = buf
        self.tokens = ids[:at]

    def commit(self, tokens):
        self.tokens = tokens
        self.live = len(tokens)
