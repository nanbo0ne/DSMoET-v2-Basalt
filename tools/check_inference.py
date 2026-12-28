"""An actual GPU and local HTTP acceptance test. Does not touch another server or save any chats."""

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import time

from aiohttp import web, ClientSession, ClientTimeout

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "WebUI"), str(ROOT / "Fidelity")]
from format_v2 import ensure, inspect_pack
from manager import Manager
from protocol import MODEL, MAX_CONTEXT, validate_context
from server import HOST, create_app

SAMPLES = (
    (
        "请用中文写一段80字的悬疑故事。主人公到家时，发现门内侧贴着一张刚刚寄出的明信片。不要解释。",
        "8e9ea03c8dc66424633fd12f0035344bfb3c50eaf5996e7179a492542dabfba5",
        57,
    ),
    (
        "请继续写一段中文小说，120字左右，克制，不解释。她在夜班车的后排，看见了二十年前的自己。",
        "bf4eb84b9a8b7550baada295d4c39a09c17f0b0cfadb38bbfa1d7556ebe99d78",
        63,
    ),
)


async def completion(client, prompt, *, stream=False, level="none", limit=192):
    body = dict(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=limit,
        reasoning_effort=level,
        stream=stream,
        cache_prompt=False,
    )
    if stream:
        body["stream_options"] = {"include_usage": True}
    async with client.post("/v1/chat/completions", json=body) as resp:
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status} {(await resp.text())[:240]}")
        if not stream:
            d = await resp.json()
            c = d["choices"][0]
            return c["message"]["content"], d["usage"], d["timings"], c["finish_reason"], 0
        out = []
        done = False
        usage = timings = reason = None
        thinking = 0
        async for raw in resp.content:
            if not raw.startswith(b"data: "):
                continue
            if raw.strip() == b"data: [DONE]":
                done = True
                break
            d = json.loads(raw[6:])
            if "error" in d:
                raise RuntimeError(d["error"]["message"])
            if "usage" in d:
                usage, timings = d["usage"], d["timings"]
            for choice in d["choices"]:
                delta = choice["delta"]
                out.append(delta.get("content") or "")
                thinking += len(delta.get("reasoning_content") or "")
                reason = choice.get("finish_reason") or reason
        ensure(done and usage and timings and reason, "Missing SSE finish/usage event")
        return "".join(out), usage, timings, reason, thinking


async def run(pack, context, strict=False):
    os.environ["DSMOET_MODEL"] = str(pack.resolve(strict=True))
    inspect_pack(pack)
    m = Manager(validate_context(context))
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((HOST, 0))
        sock.setblocking(False)
        port = sock.getsockname()[1]
        app = create_app(m, port)
        runner = web.AppRunner(app, access_log=None, handler_cancellation=True, shutdown_timeout=2)
        await runner.setup()
        await web.SockSite(runner, sock).start()
        result = {"model": MODEL, "context": context, "tests": []}
        try:
            m.load(context)
            started = time.monotonic()
            while m.state == "loading":
                if time.monotonic() - started > 3600:
                    raise TimeoutError("Model loading took over an hour")
                await asyncio.sleep(0.25)
            ensure(m.state == "ready", m.last_error or f"Worker startup failed: {m.state}")
            result["load_seconds"] = round(m.info["startup"], 3)
            result["free_vram_gib"] = m.info["ready"]["free_vram"]
            result["free_ram_gib"] = m.info["ready"]["free_ram"]
            async with ClientSession(
                f"http://{HOST}:{port}", trust_env=False, timeout=ClientTimeout(total=180)
            ) as client:
                async with client.get("/health") as r:
                    ensure((await r.json())["ready"], "Failed health check")
                async with client.get("/v1/models") as r:
                    ensure((await r.json())["data"][0]["id"] == MODEL, "Wrong model ID")
                async with client.get("/") as r:
                    ensure(r.status == 200 and "DSMoET" in await r.text(), "Missing web app")
                for i, (prompt, digest, ntok) in enumerate(SAMPLES):
                    text, usage, t, finish, _ = await completion(client, prompt, stream=bool(i))
                    n = usage["completion_tokens"]
                    ensure(
                        text and len(text) > 30 and n >= 20 and finish == "stop",
                        "Incomplete text regression",
                    )
                    same = hashlib.sha256(text.encode()).hexdigest() == digest and n == ntok
                    if not same:
                        print(
                            "Warning: different greedy sample. Check toolchain, engine and configuration."
                        )
                    ensure(not strict or same, "Exact greedy regression failed")
                    row = {
                        "mode": ("SSE" if i else "HTTP"),
                        "same_output": same,
                        "tokens": n,
                        "decode": t["decode"],
                        "ttft": t["ttft"],
                        "expert_mib": t["expert_mib"],
                    }
                    result["tests"].append(row)
                    print(json.dumps(row), flush=True)
                text, _, _, finish, thinking = await completion(
                    client, "只回答一个数字，1+2 等于几？", stream=True, level="high"
                )
                ensure(
                    "3" in text and "</think>" not in text and thinking > 0 and finish == "stop",
                    "Reasoning/chat check failed",
                )
                result["reasoning"] = True
                print("Reasoning, non-streaming and SSE checks passed.", flush=True)
        finally:
            await m.close()
            await runner.cleanup()
        ensure(m.proc is None and m.stopped.is_set(), "GPU worker did not shut down")
        print("Worker released. No test server remains running.", flush=True)
        return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--context", type=int, default=MAX_CONTEXT)
    p.add_argument("--strict", action="store_true", help="Require byte-for-byte reference generations")
    a = p.parse_args()
    print(json.dumps(asyncio.run(run(a.model, a.context, a.strict)), indent=2))
