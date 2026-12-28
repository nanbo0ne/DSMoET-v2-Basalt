"""This is the only process with a CUDA context. Single writer, single active sequence."""

import ctypes as ct
import json, os, queue, re, sys, threading, time
from time import perf_counter as clock
from protocol import PROFILE, VOCAB, EOS, Output, validate_context

from prefix_cache import PrefixCache, Pressure, headroom, group_size

wire = sys.stdout.buffer
requests = queue.Queue()
cancelled = set()
finishing = threading.Event()


def emit(kind, **fields):
    data = json.dumps(
        dict(event=kind, **fields), ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    wire.write(data.encode("utf-8") + b"\n")
    wire.flush()


def pipe_read():
    # An outstanding synchronous read on the inherited stdin handle can stall
    # GetFileType while Windows initializes a DLL. Never issue an empty read.
    if os.name != "nt":
        return lambda: os.read(0, 65536)
    import msvcrt

    handle = ct.c_void_p(msvcrt.get_osfhandle(0))
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    peek = kernel.PeekNamedPipe
    peek.argtypes = [
        ct.c_void_p,
        ct.c_void_p,
        ct.c_uint32,
        ct.c_void_p,
        ct.POINTER(ct.c_uint32),
        ct.c_void_p,
    ]
    peek.restype = ct.c_int
    read = kernel.ReadFile
    read.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_uint32, ct.POINTER(ct.c_uint32), ct.c_void_p]
    read.restype = ct.c_int
    buf = ct.create_string_buffer(65536)
    count = ct.c_uint32()

    def next_block():
        while True:
            if not peek(handle, None, 0, None, ct.byref(count), None):
                return b""
            if count.value:
                break
            time.sleep(0.018)
        if not read(handle, buf, min(count.value, len(buf)), ct.byref(count), None):
            return b""
        return buf.raw[: count.value]

    return next_block


def listen():
    # Plain OS pipe. Its owner is the panel only; closing the parent window must free CUDA as well.
    line = bytearray()
    try:
        read = pipe_read()
        while True:
            part = read()
            if not part:
                break
            line.extend(part)
            while True:
                n = line.find(b"\n")
                if n < 0:
                    break
                obj = json.loads(line[:n])
                del line[: n + 1]
                op = obj.get("op")
                if op == "cancel":
                    cancelled.add(obj["id"])
                elif op == "quit":
                    finishing.set()
                    requests.put(None)
                    return
                elif op == "generate":
                    requests.put(obj)
    finally:
        if not finishing.is_set():
            os._exit(0)


class LoadProgress:
    buf = ""

    def write(self, s):
        self.buf += s
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            self.report(line.strip())
        return len(s)

    def flush(self):
        pass

    def report(self, s):
        n = re.match(r"loaded (\d+) /43", s)
        if n:
            k = int(n[1])
            emit("load", stage="装入混合精度专家", percent=18 + round(k * 79 / 43), layer=k)
        else:
            for prefix, pct, label in [
                ("等待其他任务", 2, s),
                ("Settling GPU", 3, "等待其他任务释放资源"),
                ("Resources", 4, "校验本地 Basalt 权重段"),
                ("Dense storage", 7, "规划显存和主存"),
                ("Context", 10, "准备注意力与共享权重"),
                ("dense ready", 14, "分配专家缓存"),
                ("pool allocation", 18, "映射预量化专家"),
                ("device demand", 98, "启用按需传输与 CUDA Graph"),
            ]:
                if s.startswith(prefix):
                    emit("load", stage=label, percent=pct)
                    break


def setup(context, check=False):
    for key in list(os.environ):
        if key.startswith("BS_"):
            del os.environ[key]
    sys.path.insert(0, str(PROFILE))
    import desk4

    cfg = desk4.read("profile.json")
    if cfg["module"] != "small4" or cfg["modulated"] or cfg["source"] != "f3008":
        raise RuntimeError("需要 small4 高保真固定配置，请恢复 Fidelity 原始安装。")
    opts = dict(
        D4_CONTEXT=validate_context(context),
        FP4=5,
        GRAPH=1,
        OVERLAP=1,
        MODE=0,
        DEMAND=1,
        SLOTS=cfg["slots"],
        WORKERS=4,
        PIN=14,
        RO=0,
        GROUP=1024,
        GROUP_SIZE=6144,
        PROMOTE=cfg["promoted"],
        RARE=cfg["rare"],
        RESERVE=cfg["reserve"],
        GAIN2=cfg["gain2"],
        IQ_GAIN=cfg["iq_gain"],
    )
    os.environ.update({"BS_" + k: str(v) for k, v in opts.items()})
    import small4 as r

    desk4.check_files(r, cfg)
    if check:
        return
    desk4.reserve(r, cfg)
    state = r.setup()
    import seqrun

    seqrun.bind(r.lib)
    emit("ready", state=state)
    return r


class Cancelled(Exception):
    pass


class Sampler:
    def __init__(self, cfg):
        import numpy as np

        self.np = np
        self.cfg = cfg
        self.penalty = (
            cfg["frequency_penalty"] != 0 or cfg["presence_penalty"] != 0 or cfg["repeat_penalty"] != 1
        )
        self.fast = cfg["temperature"] == 0 and not self.penalty
        self.rng = np.random.default_rng(None if cfg["seed"] is None else cfg["seed"] % (2**64))
        self.history = {}
        if self.penalty:
            for i in cfg["ids"]:
                self.remember(i)

    def remember(self, tok):
        if self.penalty:
            self.history[tok] = self.history.get(tok, 0) + 1

    def pick(self, x):
        np, c = self.np, self.cfg
        if not np.isfinite(x).all():
            raise RuntimeError("引擎返回非有限分数，已停止生成。")
        if self.penalty:
            ids = np.fromiter(self.history, dtype="i4")
            counts = np.fromiter(self.history.values(), dtype="f4")
            scores = x[ids]
            x[ids] = np.where(scores < 0, scores * c["repeat_penalty"], scores / c["repeat_penalty"])
            x[ids] -= counts * c["frequency_penalty"] + c["presence_penalty"]
        if c["temperature"] <= 1.0e-6 or c["top_k"] == 1 or c["top_p"] == 0 or c["min_p"] == 1:
            return int(x.argmax())
        k = c["top_k"]
        ids = np.argpartition(x, -k)[-k:] if 0 < k < x.size else np.arange(x.size)
        vals = x[ids].astype("f8")
        weights = np.exp((vals - vals.max()) / c["temperature"])
        if c["min_p"] > 0:
            weights[weights < c["min_p"]] = 0
        if c["top_p"] < 1:
            order = np.argsort(-weights)
            cumulative = np.cumsum(weights[order])
            cutoff = int(np.searchsorted(cumulative, c["top_p"] * cumulative[-1])) + 1
            ids = ids[order[:cutoff]]
            weights = weights[order[:cutoff]]
        return int(self.rng.choice(ids, p=weights / weights.sum()))


class Session:
    def __init__(self, r):
        self.r = r
        self.prefix = PrefixCache(r)

    def run(self, job):
        from tokenizers.decoders import DecodeStream
        import numpy as np

        start = clock()
        uid = job["id"]
        cfg = job["params"]
        r = self.r
        ids = cfg["ids"]
        n = len(ids)
        assert n > 0 and cfg["limit"] > 0 and n + cfg["limit"] <= r.context
        assert min(ids) >= 0 and max(ids) < VOCAB
        cached = self.prefix.begin(ids, cfg["cache"])
        decoder = DecodeStream(skip_special_tokens=False)
        output = Output(cfg)
        sample = Sampler(cfg)
        x = np.empty(VOCAB, "f4")
        at = cached
        first = None
        first_answer = None
        first_delta = None
        last = start
        generated = []
        reasoning = 0
        steps = 0
        traffic = mx = w2 = 0
        last_steps = 0
        last_at = at
        mode = "逐词预填"
        rate = None

        def counts():
            nonlocal traffic, mx, w2
            traffic += sum(r.counters())
            mx += r.mx()
            w2 += r.rare()

        def stats(stage, force=False, layer=None, batch=0):
            nonlocal last, last_at, last_steps, rate
            now = clock()
            if not force and now - last < 0.46:
                return
            if first is not None:
                counts()
                if now - last > 0.15:
                    rate = (steps - last_steps) / (now - last)
                last_steps = steps
            elif now - last > 0.15:
                # In grouped prefill each completed layer advances all tokens.
                # Keep processed as actual committed positions, but avoid a
                # misleading zero followed by one huge rate at the last layer.
                estimate = at + batch * (layer or 0) / 43
                rate = max(0, estimate - last_at) / (now - last)
                last_at = estimate
            pre = (first if first is not None else now) - start
            ttft = round(pre, 4) if first is not None else None
            duration = now - first if first is not None else 0
            routes = steps * 258
            metrics = dict(
                stage=stage,
                prompt=n,
                cached=cached,
                processed=at,
                output=len(generated),
                reasoning=reasoning,
                ttft=ttft,
                elapsed=round(now - start, 4),
                answer_s=first_answer,
                delta_s=first_delta,
                context=r.context,
                mode=mode,
                batch_layer=layer,
                batch=batch,
                steps=steps,
                prefill=round((at - cached + batch * (layer or 0) / 43) / pre, 2)
                if (at > cached or layer) and pre else None,
                checkpoints=len(self.prefix.points),
                decode=round(steps / duration, 2) if steps and duration else None,
                live=round(rate, 2) if rate is not None else None,
                expert_mib=round(traffic / (2**20 * steps), 3) if steps else None,
                transfer_bytes=traffic,
                mx=mx,
                w2=w2,
                iq3=routes - mx - w2 if routes else 0,
            )
            last = now
            if stage not in ("finished", "cancelled"):
                emit("progress", id=uid, metrics=metrics)
            return metrics

        def check():
            if uid in cancelled or finishing.is_set():
                raise Cancelled()

        def dispatch(parts):
            nonlocal first_answer, first_delta
            for key, value in parts:
                if not value:
                    continue
                if first_delta is None:
                    first_delta = round(clock() - start, 4)
                if key in ("content", "tool_calls") and first_answer is None:
                    first_answer = round(clock() - start, 4)
                emit("delta", id=uid, field=key, value=value)

        try:
            check()
            headroom(r, check)
            r.counters()
            r.mx()
            r.rare()
            stats("prefill", True)
            # Leave a short tail so a retry or edited chat template can resume
            # even when the previous answer or reasoning tokens are omitted.
            anchor = n - 16 if cfg["cache"] and n - cached >= 272 else n
            while at < n:
                check()
                free = headroom(r, check)
                left = (anchor if at < anchor else n) - at
                block = group_size(r, left, free)
                if block:
                    mode = "分组预填"
                    a = np.asarray(ids[at : at + block], dtype="i4", order="C")
                    p = np.arange(at, at + block, dtype="i4")
                    r.check(r.lib.begin_group(block, a.ctypes.data, p.ctypes.data))
                    try:
                        for i in range(43):
                            check()
                            if i % 4 == 0:
                                headroom(r, check)
                            r.check(r.lib.layer_group(i, p.ctypes.data, x.ctypes.data if at+block==n else None, 0, None))
                            stats("prefill", layer=i + 1, batch=block)
                    finally:
                        r.check(r.lib.end_group())
                    at += block
                else:
                    if mode == "分组预填":
                        mode = "分组与逐词预填"
                    for _ in range(min(64, left)):
                        check()
                        r.check(r.lib.step(ids[at], at, x.ctypes.data if at == n - 1 else None))
                        at += 1
                        stats("prefill")
                if cfg["cache"] and (block or at in (anchor, n) or at % 4096 == 0):
                    self.prefix.save(ids, at)
            token = sample.pick(x)
            first = clock()
            r.counters()
            r.mx()
            r.rare()
            last = first
            rate = None
            reason = "stop"
            while True:
                check()
                if not 0 <= token < VOCAB:
                    raise RuntimeError("引擎输出异常代码 " + str(token))
                generated.append(token)
                if token == EOS:
                    break
                if output.thinking:
                    reasoning += 1
                part = decoder.step(r.tok, token)
                if part:
                    dispatch(output.feed(part))
                if output.stopped:
                    break
                if len(generated) >= cfg["limit"]:
                    reason = "length"
                    break
                stats("decode", len(generated) == 1)
                sample.remember(token)
                pos = n + steps
                if sample.fast:
                    token = r.lib.next_id(token, pos)
                else:
                    r.check(r.lib.step(token, pos, x.ctypes.data))
                    token = sample.pick(x)
                steps += 1
                if steps % 32 == 0:
                    headroom(r, check)
            tail, reason = output.finish(reason)
            dispatch(tail)
            metrics = stats("finished", True)
            headroom(r, check)
            if cfg["cache"] and not output.stopped:
                self.prefix.commit(ids + generated[:-1])
            emit("done", id=uid, reason=reason, metrics=metrics)
        except Pressure as exc:
            emit("error", id=uid, message=str(exc), status=503, metrics=stats("paused", True))
        except Cancelled:
            emit("done", id=uid, reason="cancelled", metrics=stats("cancelled", True))
        finally:
            cancelled.discard(uid)


def main():
    if "--check" in sys.argv:
        setup(int(sys.argv[1]), True)
        print("Fidelity profile, local CUDA DLL, manifest and model sizes OK")
        return
    sys.stdout = LoadProgress()
    # Keep pipe ownership independent of CUDA, including during the initial multi-GB read.
    threading.Thread(target=listen, name="local-pipe", daemon=True).start()
    try:
        emit("load", stage="核对程序与显存余量", percent=1)
        engine = Session(setup(int(sys.argv[1])))
        while not finishing.is_set():
            job = requests.get()
            if job is None:
                break
            engine.run(job)
            del job
    except Exception as exc:
        emit("fatal", message=str(exc)[:480] or type(exc).__name__)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
