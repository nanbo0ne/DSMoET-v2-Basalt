"""Serialized GPU worker lifecycle and the common FIFO for both UI and HTTP clients."""

import asyncio, collections, json, os, subprocess, sys, time, uuid
from protocol import HERE, ROOT, MODEL, VERSION, MAX_CONTEXT, Invalid, validate_context, tokenizer
from telemetry import Monitor, map_info


def line(data):
    return (json.dumps(data, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n").encode()


class Job:
    def __init__(self, params, source, uid):
        self.id = uid or "req_" + uuid.uuid4().hex[:20]
        self.params = params
        self.source = source
        self.metrics = dict(stage="queued", prompt=len(params["ids"]), output=0, cached=0, processed=0)
        self.created = time.time()
        self.start = None
        self.cancelled = False
        self.events = asyncio.Queue(1024)
        self.ended = False

    def public(self):
        return dict(
            id=self.id,
            source=self.source,
            created=self.created,
            start=self.start,
            effort=self.params["effort"],
            queue_s=round((self.start or time.time()) - self.created, 3),
            cancelling=self.cancelled,
            metrics=self.metrics,
        )

    def send(self, data):
        if self.ended:
            return
        if self.events.full():
            # Do not let a back-pressured API client block CUDA or the rest of the queue.
            while not self.events.empty():
                self.events.get_nowait()
            self.events.put_nowait(
                dict(event="error", message="客户端读取流的速度过慢，请重试。", status=408)
            )
            self.ended = True
            return
        self.events.put_nowait(data)
        if data["event"] in ("done", "error"):
            self.ended = True


class Manager:
    def __init__(self, context=MAX_CONTEXT):
        self.ctx = validate_context(context)
        self.proc = None
        self.lifecycle = None
        self.begin = None
        self.state = "idle"
        self.progress = dict(stage="等待加载", percent=0)
        self.last_error = ""
        self.info = {}
        self.sensors = Monitor()
        self.samples = collections.deque(maxlen=60)
        self.history = collections.deque(maxlen=40)
        self.jobs = collections.deque()
        self.current = None
        self.stopped = asyncio.Event()
        self.stopped.set()
        self.exit = asyncio.Event()
        self.created = int(time.time())
        self.map = map_info()
        self.tok = tokenizer()
        self.prepare_gate = asyncio.Semaphore(2)
        self.sample()

    def sample(self):
        sample = self.sensors.sample(self.ctx)
        m = self.current.metrics if self.current else {}
        for k, stage in [("decode", "decode"), ("prefill", "prefill")]:
            sample[k] = (
                (m.get("live") if m.get("live") is not None else m.get(k))
                if m.get("stage") == stage
                else 0
            )
        sample["expert_mib"] = m.get("expert_mib") if m.get("stage") == "decode" else 0
        self.samples.append(sample)

    async def monitor(self):
        while True:
            await asyncio.sleep(1)
            try:
                self.sample()
            except Exception as ex:
                self.sensors.status = str(ex)[:160]

    def status(self, history=False):
        ret = dict(
            service="dsmoet-v2-basalt",
            version=VERSION,
            model=MODEL,
            started=self.created,
            state=self.state,
            context=self.ctx,
            progress=self.progress,
            error=self.last_error,
            loading_s=round(time.monotonic() - self.begin, 2)
            if self.begin and self.state == "loading"
            else None,
            ready=self.info,
            gpu_name=self.sensors.name,
            sensor_error=self.sensors.status,
            system=self.samples[-1],
            active=self.current.public() if self.current else None,
            queue=[j.public() for j in self.jobs],
            recent=list(self.history)[:20],
            experts=self.map["counts"],
        )
        if history:
            ret["history"] = list(self.samples)
        return ret

    def load(self, context):
        ctx = validate_context(context)
        if self.exit.is_set():
            raise Invalid("控制台正在退出。", 409)
        if self.state in ("ready", "loading") and self.ctx == ctx:
            return False
        if not self.stopped.is_set():
            raise Invalid("已有加载任务，请先卸载。", 409)
        self.ctx = ctx
        self.state = "loading"
        self.stopped.clear()
        self.progress = dict(stage="启动独立引擎进程", percent=0)
        self.info = {}
        self.last_error = ""
        self.begin = time.monotonic()
        self.lifecycle = asyncio.create_task(self._lifecycle())
        return True

    def write(self, payload):
        if self.proc is None or self.proc.returncode is not None or self.proc.stdin.is_closing():
            return False
        try:
            self.proc.stdin.write(line(payload))
            return True
        except (OSError, RuntimeError):
            return False

    def dispatch(self):
        if self.state != "ready" or self.current or not self.jobs:
            return
        self.current = j = self.jobs.popleft()
        j.start = time.time()
        j.metrics["stage"] = "starting"
        if not self.write(dict(op="generate", id=j.id, params=j.params)):
            self.last_error = "引擎连接中断，请重新加载。"
            self.abort_all(self.last_error)
            if self.proc and self.proc.returncode is None:
                self.proc.terminate()

    def submit(self, params, source, uid=None):
        if self.state != "ready":
            raise Invalid("引擎尚未就绪，请先在控制台加载模型。", 503, "model_not_ready")
        if len(params["ids"]) + params["limit"] > self.ctx:
            raise Invalid("上下文长度刚刚变更，请重新发送。", 409)
        if len(self.jobs) >= 12:
            raise Invalid("队列已满，请稍后再试。", 429, "queue_full")
        if uid and ((self.current and self.current.id == uid) or any(j.id == uid for j in self.jobs)):
            raise Invalid("请求编号重复。", 409)
        j = Job(params, source, uid)
        self.jobs.append(j)
        self.dispatch()
        return j

    def cancel(self, uid):
        if self.current and self.current.id == uid:
            if not self.current.cancelled:
                self.current.cancelled = True
                self.write(dict(op="cancel", id=uid))
            return True
        for j in self.jobs:
            if j.id == uid:
                self.jobs.remove(j)
                j.metrics["stage"] = "cancelled"
                self.finish(j, dict(event="done", id=uid, reason="cancelled", metrics=j.metrics))
                return True
        return False

    def finish(self, j, event):
        if "metrics" in event:
            j.metrics = event["metrics"]
        rec = dict(**j.public(), end=time.time(), reason=event.get("reason", "error"))
        rec["cancelling"] = False
        self.history.appendleft(rec)
        j.send(event)

    def abort_all(self, message):
        while self.jobs:
            self.finish(self.jobs.popleft(), dict(event="error", message=message, status=503))
        if self.current:
            self.finish(self.current, dict(event="error", message=message, status=503))
            self.current = None

    def event(self, obj):
        kind = obj["event"]
        if kind == "fatal":
            self.last_error = obj.get("message") or "引擎异常退出。"
            return
        if self.state == "unloading":
            return
        if kind == "load":
            self.progress = {k: v for k, v in obj.items() if k != "event"}
            print(
                f"  {obj['percent']:3}%  {obj['stage']}",
                ("· " + str(obj["layer"]) + "/43") if obj.get("layer") else "",
                flush=True,
            )
        elif kind == "ready":
            self.state = "ready"
            self.info = obj["state"]
            self.progress = dict(stage="就绪", percent=100)
            self.sample()
            print(f"  已就绪 · {self.info['startup']:.1f} 秒 · {self.ctx:,} token", flush=True)
        elif self.current and obj.get("id") == self.current.id:
            j = self.current
            if kind == "progress":
                j.metrics = obj["metrics"]
            elif kind == "delta" and not j.cancelled:
                j.send(obj)
                if j.ended:
                    self.cancel(j.id)
            elif kind in ("done", "error"):
                self.current = None
                self.finish(j, obj)
                self.dispatch()

    async def _lifecycle(self):
        p = None
        try:
            env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
            p = self.proc = await asyncio.create_subprocess_exec(
                sys.executable,
                "-B",
                "-u",
                str(HERE / "worker.py"),
                str(self.ctx),
                cwd=str(ROOT),
                env=env,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=None,
                limit=8 * 1024**2,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if self.state == "unloading" and p.returncode is None:
                p.terminate()
            while True:
                raw = await p.stdout.readline()
                if not raw:
                    break
                if raw.startswith(b'{"event":'):
                    self.event(json.loads(raw))
            await asyncio.wait_for(p.wait(), timeout=8)
            if self.state != "unloading" and not self.last_error:
                self.last_error = f"引擎进程已退出（{p.returncode}），可重新加载。"
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if self.state != "unloading":
                self.last_error = str(exc)[:400] or type(exc).__name__
        finally:
            if p and p.returncode is None:
                try:
                    p.kill()
                except ProcessLookupError:
                    pass
                await p.wait()
            if p and p.stdin:
                p.stdin.close()
            self.abort_all(self.last_error or "模型已卸载。")
            self.proc = None
            self.info = {}
            self.begin = None
            if self.state == "unloading":
                self.last_error = ""
            self.state = "error" if self.last_error else "idle"
            self.progress = dict(stage="加载失败" if self.last_error else "等待加载", percent=0)
            self.stopped.set()
            print("  " + (self.last_error or "引擎已卸载。"), flush=True)
            self.sample()

    def unload(self):
        if self.state == "unloading":
            return
        if self.stopped.is_set():
            self.last_error = ""
            self.state = "idle"
            self.progress = dict(stage="等待加载", percent=0)
            return
        was_loading = self.state == "loading"
        self.state = "unloading"
        self.progress = dict(stage="释放显存与主存", percent=0)
        self.abort_all("模型正在卸载。")
        if self.proc and self.proc.returncode is None:
            if was_loading:
                self.proc.terminate()
            else:
                self.write(dict(op="quit"))
        self.reap = asyncio.create_task(self._force_if_needed(self.lifecycle))

    async def _force_if_needed(self, task):
        try:
            await asyncio.wait_for(asyncio.shield(task), 8)
        except asyncio.TimeoutError:
            if self.lifecycle is task and self.proc and self.proc.returncode is None:
                self.proc.kill()

    async def close(self):
        self.exit.set()
        self.unload()
        if self.lifecycle:
            await asyncio.shield(self.lifecycle)
