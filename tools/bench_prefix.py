"""Real single-stream fill and replay on a dedicated local WebUI. Synthetic inputs only."""
import http.client
import json
from pathlib import Path
import random
import sys
import time
import uuid
import threading

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "WebUI"))
from protocol import tokenizer

PORT = 18196


def call(path, body=None, uid=None):
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=14400 if body else 8)
    headers = {"Content-Type": "application/json"}
    if uid:
        headers["X-DSMoET-Request-Id"] = uid
    try:
        conn.request("POST" if body else "GET", path, json.dumps(body) if body else None, headers)
        response = conn.getresponse()
        data = json.loads(response.read())
        if response.status != 200:
            raise RuntimeError(response.status, data.get("error", {}).get("message"))
        return data
    finally:
        conn.close()


def sample(uid, done):
    while not done.wait(10):
        try:
            data = call("/api/status")
            job = data.get("active") or {}
            if job.get("id") != uid:
                continue
            sysinfo = data["system"]
            m = job["metrics"]
            print("sample", *(m.get(k) for k in ("elapsed", "processed", "batch", "batch_layer",
                                                  "prefill", "live")),
                  *(sysinfo.get(k) for k in ("vram_free", "ram_free", "temp", "gpu", "rx")), flush=True)
        except Exception as exc:
            print("sampling", type(exc).__name__, flush=True)


def run(label, ids, cap=16, cache=True):
    state = call("/api/status")
    assert state["state"] == "ready" and not state["active"] and not state["queue"]
    print(time.strftime("%H:%M:%S"), label, len(ids), flush=True)
    uid = "web_" + uuid.uuid4().hex[:24]
    done = threading.Event()
    thread = threading.Thread(target=sample, args=(uid, done), daemon=True)
    thread.start()
    try:
        d = call("/v1/completions", dict(prompt=ids, max_tokens=cap, temperature=0, cache_prompt=cache), uid)
    finally:
        done.set()
        thread.join()
    m = d["timings"]
    print(label, json.dumps(m), flush=True)
    assert m["processed"] == len(ids) and m["output"] > 0
    return d["choices"][0]["text"], m


def corpus(tok, n, seed):
    rng = random.Random(seed)
    ids = [0]
    while len(ids) < n:
        lines = []
        for _ in range(128):
            site = rng.choice(["北岸", "东港", "南山", "西岭", "河口", "海岛", "松林"])
            lines.append(f"{site}观测站第{rng.randrange(10000)}号记录，气温{rng.randrange(34)}度，"
                         f"风速{rng.randrange(12)}米每秒，湿度{rng.randrange(25,99)}%。\n")
        ids.extend(tok.encode("".join(lines)).ids)
    tail = tok.encode("\n请用中文详细描述观测员的日常工作。\n第一步，").ids
    return ids[:n-len(tail)] + tail


def compare(tok):
    """Exercise grouped and token-by-token attention, then rewind after editing."""
    ids = corpus(tok, 3072, 148)
    a, m = run("group", ids, 32, cache=False)
    assert not m["cached"] and m["output"] == 32 and a.strip()
    for n in range(192, len(ids) + 1, 192):
        b, m = run("sequential", ids[:n], 32 if n == len(ids) else 1)
        assert m["cached"] == n - 192
    assert a == b and m["output"] == 32
    edit = ids[:-7] + tok.encode("下面是一篇关于观测员日常工作的文章。\n清晨，").ids
    changed, c = run("changed", edit, 32)
    cold, d = run("changed_cold", edit, 32, cache=False)
    assert c["cached"] > 0 and not d["cached"] and changed.strip() and changed == cold


def main():
    for _ in range(180):
        state = call("/api/status")
        if state["state"] != "loading":
            break
        time.sleep(2)
    assert state["context"] == 204800 and state["state"] == "ready"
    tok = tokenizer()
    if "--compare" in sys.argv:
        compare(tok)
    elif "--full-only" not in sys.argv:
        short = corpus(tok, 15725, 17)
        first, a = run("15k", short)
        repeat, b = run("retry", short)
        assert first.strip() and first == repeat and b["cached"] >= len(short)-16
        edit = short[:-7]+tok.encode("今天天气如何？").ids
        changed, c = run("edit", edit)
        assert c["cached"] >= len(short)-16
        cold, _ = run("edit_cold", edit, cache=False)
        assert changed == cold
    if "--full" in sys.argv or "--full-only" in sys.argv:
        long = corpus(tok, 204784, 87)
        first, a = run("200k", long)
        assert not a["cached"] and a["output"] == 16 and first.strip()
        repeat, b = run("200k_retry", long)
        assert first == repeat and b["cached"] >= len(long)-16
        _, m = run("edge", long + tok.encode("春夏秋冬的循环周而复始。"*4).ids[:15], 1)
        assert m["prompt"] + m["output"] == 204800
    print("PASS", flush=True)


if __name__ == "__main__":
    main()
