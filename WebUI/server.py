"""DSMoET v2 • Basalt local panel. This process never imports the CUDA engine."""

import argparse, asyncio, contextlib, json, os, re, socket, subprocess, sys, uuid
from aiohttp import web
from manager import Manager
from protocol import HERE, ROOT, VERSION, ALIASES, MODEL, MAX_CONTEXT, Invalid, validate_context, prepare

HOST = "127.0.0.1"
PORT = 18196
STATIC = HERE / "static"
SECURITY = {
    "Content-Security-Policy": "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; font-src 'self'; connect-src 'self'; frame-src 'none'; frame-ancestors 'none'; form-action 'none'; object-src 'none'; base-uri 'none'",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Cache-Control": "no-store",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
}


def dumps(o):
    return json.dumps(o, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def reply(o, status=200):
    return web.json_response(o, dumps=dumps, status=status)


def error_obj(msg, code="invalid_request", status=400):
    return dict(
        error=dict(
            message=msg,
            type="invalid_request_error" if status < 500 else "server_error",
            code=code,
            param=None,
        )
    )


async def body(req):
    if req.content_type != "application/json":
        raise Invalid("需要 Content-Type: application/json。", 415)
    try:
        raw = await req.read()
        data = json.loads(raw, parse_constant=lambda v: (_ for _ in ()).throw(ValueError()))
        if not isinstance(data, dict):
            raise ValueError()
        dumps(data).encode()
        return data
    except (ValueError, TypeError, RecursionError, UnicodeError):
        raise Invalid("JSON 格式无效。")


def usage(m):
    return dict(
        prompt_tokens=m["prompt"],
        completion_tokens=m["output"],
        total_tokens=m["prompt"] + m["output"],
        prompt_tokens_details=dict(cached_tokens=m.get("cached", 0)),
        completion_tokens_details=dict(reasoning_tokens=m.get("reasoning", 0)),
    )


async def complete(req, b, chat):
    m = req.app[MANAGER]
    if m.state != "ready":
        raise Invalid("模型未就绪。请先打开控制台，选择「加载模型」。", 503, "model_not_ready")
    uid = req.headers.get("X-DSMoET-Request-Id")
    if uid and not re.fullmatch(r"web_[\da-f]{24}", uid):
        raise Invalid("网页请求标识无效。")
    async with m.prepare_gate:
        opts = await asyncio.to_thread(prepare, b, m.tok, m.ctx, chat)
    source = "网页" if uid and req.headers.get("X-DSMoET") == "panel" else "API"
    j = m.submit(opts, source, uid)
    stream = opts["stream"]
    created = int(j.created)
    base = dict(
        id=("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex,
        created=created,
        model=opts["model"],
        object=("chat.completion.chunk" if stream else "chat.completion") if chat else "text_completion",
    )

    def obj(delta, reason=None):
        c = dict(index=0, finish_reason=reason, logprobs=None)
        if chat:
            c["delta" if stream else "message"] = delta
        else:
            c["text"] = delta.get("content", "")
        return dict(**base, choices=[c])

    async def packet(data):
        await resp.write(("data: " + dumps(data) + "\n\n").encode())

    async def done():
        await resp.write(b"data: [DONE]\n\n")
        await resp.write_eof()

    try:
        if stream:
            resp = web.StreamResponse(
                headers={
                    "Content-Type": "text/event-stream; charset=utf-8",
                    "Cache-Control": "no-cache, no-store",
                    "X-Accel-Buffering": "no",
                    "X-Request-Id": j.id,
                }
            )
            await resp.prepare(req)
            if chat:
                await packet(obj({"role": "assistant", "content": ""}))
        content = []
        thinking = []
        tools = []
        while True:
            try:
                ev = await asyncio.wait_for(j.events.get(), timeout=10)
            except asyncio.TimeoutError:
                if not req.transport or req.transport.is_closing():
                    raise ConnectionResetError()
                if stream:
                    await resp.write(b": keep-alive\n\n")
                continue
            if ev["event"] == "error":
                if not stream:
                    raise Invalid(ev["message"], ev["status"], "engine_error")
                await packet(error_obj(ev["message"], "engine_error", ev["status"]))
                await done()
                return resp
            if ev["event"] == "delta":
                k, v = ev["field"], ev["value"]
                if stream:
                    if k == "tool_calls":
                        v = [dict(index=i, **t) for i, t in enumerate(v)]
                    await packet(obj({k: v}))
                elif k == "tool_calls":
                    tools = v
                elif k == "reasoning_content":
                    thinking.append(v)
                else:
                    content.append(v)
            if ev["event"] == "done":
                metrics = ev["metrics"]
                reason = ev["reason"]
                if reason == "cancelled":
                    if not stream:
                        raise Invalid("请求已取消。", 409, "cancelled")
                    await packet(error_obj("请求已取消。", "cancelled", 409))
                    await done()
                    return resp
                timing = {**metrics, "queue_s": round((j.start - j.created), 4)}
                if stream:
                    await packet(obj({}, reason))
                    if opts["include_usage"]:
                        await packet(dict(**base, choices=[], usage=usage(metrics), timings=timing))
                    await done()
                    return resp
                msg = {"role": "assistant", "content": "".join(content)}
                if thinking:
                    msg["reasoning_content"] = "".join(thinking)
                if tools:
                    msg["tool_calls"] = tools
                    if not content:
                        msg["content"] = None
                response = reply(dict(**obj(msg, reason), usage=usage(metrics), timings=timing))
                response.headers["X-Request-Id"] = j.id
                return response
    finally:
        if not j.ended:
            m.cancel(j.id)


MANAGER = web.AppKey("manager", Manager)


def create_app(m, port):
    hosts = {f"{host}:{port}" for host in ("127.0.0.1", "localhost")}

    @web.middleware
    async def local(req, handler):
        try:
            host = req.headers.get("Host", "").lower()
            if host not in hosts:
                raise Invalid("只接受本机地址。", 403, "bad_host")
            origin = req.headers.get("Origin")
            site = req.headers.get("Sec-Fetch-Site", "none")
            desktop = "chatbox" in req.headers.get("User-Agent", "").lower()
            # The Electron renderer is a local file. Never allow remote origins or panel controls.
            client = (req.path.rstrip("/") in ("/v1/models","/models","/v1/v1/models",
                       "/v1/chat/completions","/chat/completions","/v1/v1/chat/completions","/v1/completions")
                      and desktop and origin in (None, "file://", "null"))
            if client:
                req["desktop_origin"] = origin
                if req.method == "OPTIONS":
                    return web.Response(status=204)
            elif origin not in (None, "http://" + host) or site not in ("none", "same-origin"):
                raise Invalid("控制台仅允许同源访问。", 403, "bad_origin")
            if (
                req.method == "POST"
                and req.path.startswith("/api/")
                and req.headers.get("X-DSMoET") != "panel"
            ):
                raise Invalid("请从本机控制台执行操作。", 403, "local_control_only")
            return await handler(req)
        except Invalid as e:
            return reply(error_obj(str(e), e.code, e.status), e.status)
        except web.HTTPRequestEntityTooLarge:
            return reply(error_obj("请求超过 12 MiB。", "too_large", 413), 413)
        except web.HTTPException as e:
            return reply(error_obj(e.reason, "http_error", e.status), e.status)
        except (ConnectionError, asyncio.CancelledError):
            raise
        except Exception as ex:
            # No request bodies, filenames or model outputs go to the terminal.
            print("请求异常", type(ex).__name__, flush=True)
            return reply(error_obj("本地服务处理请求时出现异常。", "internal_error", 500), 500)

    app = web.Application(middlewares=[local], client_max_size=12 * 1024 * 1024)
    app[MANAGER] = m

    async def safe(req, resp):
        for k, v in SECURITY.items():
            resp.headers.setdefault(k, v)

        if req.get("desktop_origin"):
            resp.headers.update({
                "Access-Control-Allow-Origin": req["desktop_origin"],
                "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
                "Access-Control-Allow-Headers": "Authorization, Content-Type, Accept, X-Requested-With, X-API-Key, X-Title, HTTP-Referer",
                "Cross-Origin-Resource-Policy": "cross-origin",
                "Vary": "Origin",
            })
    app.on_response_prepare.append(safe)
    routes = web.RouteTableDef()

    @routes.get("/")
    async def home(req):
        return web.FileResponse(
            STATIC / "index.html", headers={"Content-Type": "text/html; charset=utf-8"}
        )

    assets = {
        p.relative_to(STATIC).as_posix(): p
        for p in STATIC.rglob("*")
        if p.is_file()
        and p.suffix.lower() in (".js", ".css", ".woff2", ".woff", ".ttf", ".svg", ".png", ".ico")
        and p.resolve().is_relative_to(STATIC.resolve())
    }

    @routes.get("/static/{path:.*}")
    async def asset(req):
        name = req.match_info["path"]
        if name not in assets:
            raise web.HTTPNotFound()
        path = assets[name]
        ct = {
            ".js": "text/javascript; charset=utf-8",
            ".css": "text/css; charset=utf-8",
            ".svg": "image/svg+xml",
            ".woff2": "font/woff2",
        }.get(path.suffix)
        return web.FileResponse(path, headers={"Content-Type": ct} if ct else None)

    @routes.get("/health")
    async def health(req):
        return reply(
            dict(
                service="dsmoet-v2-basalt",
                version=VERSION,
                state=m.state,
                model=MODEL,
                ready=m.state == "ready",
                context=m.ctx,
            )
        )

    @routes.get("/api/status")
    async def status(req):
        return reply(m.status(req.query.get("history") == "1"))

    @routes.get("/api/experts")
    async def experts(req):
        return reply(m.map)

    @routes.post("/api/load")
    async def load(req):
        b = await body(req)
        started = m.load(b.get("context", m.ctx))
        return reply(dict(started=started, state=m.state), 202 if started else 200)

    @routes.post("/api/unload")
    async def unload(req):
        await body(req)
        m.unload()
        return reply(dict(state=m.state))

    @routes.post("/api/cancel")
    async def cancel(req):
        uid = (await body(req)).get("id")
        return reply(dict(cancelled=m.cancel(uid)))

    @routes.post("/api/exit")
    async def exit_panel(req):
        await body(req)
        asyncio.get_running_loop().call_later(0.15, m.exit.set)
        return reply(dict(exiting=True))

    @routes.post("/api/tokenize")
    async def count(req):
        b = await body(req)
        async with m.prepare_gate:
            cfg = await asyncio.to_thread(prepare, b, m.tok, m.ctx, True, True)
        return reply(dict(count=len(cfg["ids"]), context=m.ctx))

    def model_info(k):
        return dict(
            id=k,
            object="model",
            owned_by="local",
            created=m.created,
            context_length=m.ctx,
            loaded=m.state == "ready",
            root=MODEL,
            parent=MODEL if k != MODEL else None,
            reasoning_effort=ALIASES[k],
        )

    @routes.get("/v1/models")
    async def models(req):
        return reply(dict(object="list", data=[model_info(k) for k in ALIASES]))

    @routes.get("/v1/models/{model}")
    async def one_model(req):
        k = req.match_info["model"]
        if k not in ALIASES:
            raise Invalid("本机无该模型。", 404, "model_not_found")
        return reply(model_info(k))

    @routes.post("/v1/chat/completions")
    async def completions(req):
        return await complete(req, await body(req), True)

    @routes.post("/v1/completions")
    async def text(req):
        return await complete(req, await body(req), False)

    for route in ("/models", "/v1/v1/models", "/v1/models/", "/models/"):
        routes.get(route)(models)
    for route in ("/chat/completions", "/v1/v1/chat/completions", "/v1/chat/completions/"):
        routes.post(route)(completions)
    app.add_routes(routes)
    return app


def open_browser(url):
    try:
        os.startfile(url)
    except Exception:
        print("请在浏览器打开", url)


def reserve(port):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
    try:
        sock.bind((HOST, port))
    except OSError:
        sock.close()
        return None
    sock.setblocking(False)
    return sock


def existing(url, load=False, context=None):
    # Never follow redirects or proxy this loopback identity probe.
    import http.client
    from urllib.parse import urlsplit

    conn = http.client.HTTPConnection(HOST, urlsplit(url).port, timeout=1)
    try:
        conn.request("GET", "/health")
        r = conn.getresponse()
        info = json.loads(r.read(4096))
        if r.status != 200 or info.get("service") != "dsmoet-v2-basalt" or info.get("model") != MODEL:
            return False
        if load and info.get("state") in ("idle", "error"):
            conn.request(
                "POST",
                "/api/load",
                body=dumps({"context": context}).encode(),
                headers={"X-DSMoET": "panel", "Content-Type": "application/json"},
            )
            r = conn.getresponse()
            r.read(4096)
            if r.status != 202:
                print("请在现有控制台中加载模型。")
        return True
    except Exception:
        return False
    finally:
        conn.close()


async def run(args, sock, url):
    manager = Manager(args.context)
    runner = web.AppRunner(
        create_app(manager, args.port), access_log=None, handler_cancellation=True, shutdown_timeout=3
    )
    await runner.setup()
    await web.SockSite(runner, sock).start()
    sampling = asyncio.create_task(manager.monitor())
    print("\n  DSMoET v2  /  Basalt 高保真  ·  DeepSeek V4 Flash Preview")
    print("  浏览器     " + url + "\n  API        " + url + "v1\n  模型       " + MODEL)
    print("\n  仅本机访问。退出控制台或关闭此窗口可释放模型。")
    print(
        "  在页面点击「加载模型」，也可直接发送第一条消息。"
        if not args.load
        else "  正在自动加载高保真模型。",
        flush=True,
    )
    if args.load:
        manager.load(args.context)
    if not args.no_browser:
        open_browser(url)
    try:
        await manager.exit.wait()
    finally:
        sampling.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await sampling
        await manager.close()
        await runner.cleanup()


def main():
    ap = argparse.ArgumentParser(description="DSMoET v2 · Basalt 首发高保真控制台")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--context", type=int, default=MAX_CONTEXT)
    ap.add_argument("--load", action="store_true", help="启动网页时同时装入模型")
    ap.add_argument("--no-browser", action="store_true", help="不打开默认浏览器")
    ap.add_argument("--check", action="store_true", help="只校验程序和模型文件")
    args = ap.parse_args()
    if not 1024 <= args.port <= 65535:
        ap.error("端口范围为 1024 到 65535。")
    validate_context(args.context)
    if args.check:
        m = Manager(args.context)
        for f in (
            "index.html",
            "app.js",
            "app.css",
            "icons.svg",
            "vendor/marked.js",
            "vendor/katex/dist/katex.min.js",
        ):
            if not (STATIC / f).is_file():
                raise FileNotFoundError(f)
        subprocess.run(
            [sys.executable, "-B", str(HERE / "worker.py"), str(args.context), "--check"],
            cwd=ROOT,
            check=True,
        )
        print("控制台、分词器与专家分布校验通过。未加载模型。", m.map["counts"])
        return
    url = f"http://{HOST}:{args.port}/"
    sock = reserve(args.port)
    if sock is None:
        if existing(url, args.load, args.context):
            print("已有控制台，复用 " + url)
            if not args.no_browser:
                open_browser(url)
            return
        raise RuntimeError(f"端口 {args.port} 被占用或保留。请用 --port 指定其他端口。")
    with sock:
        asyncio.run(run(args, sock, url))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except Exception as ex:
        print("启动失败：", ex, file=sys.stderr)
        sys.exit(1)
