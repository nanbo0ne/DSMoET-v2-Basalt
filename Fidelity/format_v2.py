"""Pack ABI 2 for this adapter. A Basalt container with one mixed section per layer."""

import hashlib
from functools import lru_cache
import json
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "engine" / "tools"))
from model_file import ModelFile, HEADER_BYTES, SECTION_ALIGN

NAME = "DeepSeek-V4-Flash-Preview-Fidelity-v2.basalt"
FMT = "dsmoet-v2/deepseek4-preview/f3008/2"
REVISION = "60d8d70770c6776ff598c94bb586a859a38244f1"
MX, IQ, W2 = 13369344, 9633792, 7077888
OUTER = (0, 1, 2, 41, 42)
N = 43
G = 1 << 30
BOOK_SHA = "2db06f4b7bdc839e796603d56539593959a29ab1ae81c22d5e3f44613050401d"


def ensure(ok, msg):
    if not ok:
        raise ValueError(msg)


def model_path():
    cfg = ROOT / "model.path"
    value = os.getenv("DSMOET_MODEL") or (cfg.read_text("utf-8-sig").strip() if cfg.is_file() else "")
    p = Path(value.strip('"')) if value else Path("models") / NAME
    if not p.is_absolute():
        p = ROOT / p
    if p.is_dir():
        p /= NAME
    if not p.is_file():
        raise FileNotFoundError(f"Model pack not found: {p}. Run Prepare.cmd first. See README.md.")
    return p


@lru_cache(maxsize=1)
def recipe():
    obj = json.loads((HERE / "recipe.json").read_bytes())
    ensure(obj["format"] == "f3008-plan-1" and tuple(obj["all_mxfp4_layers"]) == OUTER, "Wrong recipe")
    all_ids = obj["mxfp4"] + obj["w2_25"] + obj["iq3_xxs_host_first"]
    ensure(
        sorted(all_ids) == list(range(3 * 256, 41 * 256))
        and sorted(obj["pin_layer_order"]) == list(range(43)),
        "Wrong priority list",
    )
    return obj


def masks():
    hot = np.zeros((43, 256), np.bool_)
    cold = np.zeros_like(hot)
    hot.ravel()[recipe()["mxfp4"]] = True
    cold.ravel()[recipe()["w2_25"]] = True
    ensure(
        hot.shape == cold.shape == (N, 256)
        and hot.dtype == cold.dtype == np.bool_
        and not (hot & cold).any()
        and not (hot | cold)[list(OUTER)].any()
        and hot.sum() == 3008
        and cold.sum() == 1632,
        "Wrong expert map",
    )
    return hot, cold


def sizes(hot, cold):
    values = np.where(hot, MX, np.where(cold, W2, IQ))
    values[list(OUTER)] = MX
    return values


def layer_key(i):
    return f"preview/experts/{i:02d}"


def dictionary(data):
    ensure(
        hashlib.sha256(data).hexdigest() == BOOK_SHA and len(data) == 35840,
        "The W2.25 dictionary could not be reproduced. Check Python/NumPy and the pinned snapshot.",
    )
    return [
        np.frombuffer(data, dtype=d, count=n, offset=o).copy()
        for o, d, n in ((0, "u1", 32768), (32768, "<u4", 256), (33792, "<f4", 256), (34816, "<f4", 256))
    ]


def is_projection(key):
    return key.endswith(
        (
            ".attn.wq_a.weight",
            ".attn.wq_b.weight",
            ".attn.indexer.wq_b.weight",
            ".attn.wkv.weight",
            ".attn.wo_a.weight",
            ".attn.wo_b.weight",
            ".ffn.shared_experts.w1.weight",
            ".ffn.shared_experts.w2.weight",
            ".ffn.shared_experts.w3.weight",
        )
    )


def table():
    return json.loads((ROOT / "tools" / "layout.json").read_bytes())


def dense_layout():
    t = table()
    matrix = t["meta"]["tensors"]
    cursor = 0
    packed = 0
    layout = {}
    for key, alias in sorted(t["names"].items(), key=lambda kv: matrix[kv[1]]["offset"]):
        descriptor = matrix[alias].copy()
        n = descriptor["bytes"]
        if is_projection(key):
            ensure(
                descriptor["type"] == "BF16" and 0 < n <= 67108864 and n % 1024 == 0,
                "Invalid projection layout",
            )
            descriptor.update(type="E4M3_64", type_id=-1, bytes=n // 2 + n // 128)
            packed += 1
        descriptor["offset"] = cursor
        layout[alias] = descriptor
        cursor = (cursor + descriptor["bytes"] + 4095) // 4096 * 4096
    ensure(packed == 365 and len(layout) == 1199, "Dense tensor set mismatch")
    return layout, cursor


def as_bytes(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def small_sections():
    t = table()
    metadata = dict(
        t["meta"],
        tensors=dense_layout()[0],
        format=FMT,
        revision=REVISION,
        expert_bytes={"mxfp4": MX, "iq3_xxs": IQ, "w2_25": W2},
        expert_order=["gate", "up", "down"],
        map_id=hashlib.sha256(sizes(*masks()).astype("<u4").tobytes()).hexdigest(),
    )
    return {"meta": as_bytes(metadata), "preview/names": as_bytes(t["names"])}


def schema():
    lock = json.loads((ROOT / "tools" / "preview.json").read_bytes())
    ensure(REVISION == lock["revision"], "Wrong model revision")
    tok = lock["files"]["tokenizer.json"]
    spec = {name: (len(b), hashlib.sha256(b).hexdigest()) for name, b in small_sections().items()}
    spec["preview/tokenizer.json"] = (tok["size"], tok["sha256"])
    spec["preview/codebook"] = (35840, BOOK_SHA)
    spec["preview/dense"] = (dense_layout()[1], None)
    by_layer = sizes(*masks()).sum(axis=1)
    spec.update({layer_key(i): (int(n), None) for i, n in enumerate(by_layer)})
    return spec


def aligned(n):
    return (n + SECTION_ALIGN - 1) // SECTION_ALIGN * SECTION_ALIGN


def disk_bytes():
    n = HEADER_BYTES
    for size, _ in schema().values():
        n = aligned(n) + size
    return n


def inspect_pack(path, full=False, partial=False, progress=None):
    pack = ModelFile(str(path), one_file=True)
    spec = schema()
    if partial:
        ensure(
            list(pack.sections) == list(spec)[: len(pack.sections)] and pack.sections,
            "Unrecognized checkpoint. Choose a new output name.",
        )
    else:
        ensure(
            list(pack.sections) == list(spec) and path.stat().st_size == disk_bytes(),
            "This adapter needs an intact DSMoET v2 Preview file. See Prepare.cmd.",
        )
    offset = HEADER_BYTES
    for key, (pos, n, sha) in pack.sections.items():
        size, wanted = spec[key]
        ensure(
            pos == aligned(offset) and n == size and (not wanted or sha.hex() == wanted),
            "Mismatched section: " + key,
        )
        if full or key in ("meta", "preview/names", "preview/tokenizer.json", "preview/codebook"):
            ensure(pack.verify(key), "Checksum failed: " + key)
        offset = pos + n
        if progress:
            progress(key, offset)
    ensure(offset == pack.part_bytes[0], "Invalid checkpoint length")
    return pack
