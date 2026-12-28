"""Checks independent of model weights. Safe to run before downloading the checkpoint."""

import ctypes
import hashlib
from pathlib import Path
import platform
import sys

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE / "Fidelity"), str(HERE / "WebUI")]
from format_v2 import ensure, masks, schema, disk_bytes, G, sizes, MX, IQ, W2
from protocol import TEMPLATE_SHA, validate_context
from telemetry import map_info
from tokenizers.decoders import DecodeStream
import aiohttp
import numpy as np
import psutil


def main():
    ensure(
        DecodeStream and aiohttp.ClientSession and np.__version__ and psutil.__version__,
        "Incomplete Python environment",
    )
    ensure(
        platform.system() == "Windows"
        and sys.version_info[:2] == (3, 13)
        and ctypes.sizeof(ctypes.c_void_p) == 8,
        "Install CPython 3.13 x64 on Windows",
    )
    ensure(not sys.flags.optimize, "Run without python -O")
    ensure(
        hashlib.sha256((HERE / "WebUI/encoding_dsv4.py").read_bytes()).hexdigest() == TEMPLATE_SHA,
        "Chat template mismatch",
    )
    x = sizes(*masks())
    counts = [int((x == b).sum()) for b in (MX, IQ, W2)]
    ensure(counts == [4288, 5088, 1632] and map_info()["counts"] == counts, "Bad tier plan")
    ensure(len(schema()) == 48 and disk_bytes() == 126881890304, "Wrong layout")
    ensure(validate_context(204800) == 204800, "Context bound changed")
    print("Windows checks passed. Profile", counts, "model disk %.2f GiB" % (disk_bytes() / G))
    if "--native" in sys.argv:
        for name, symbols in [
            ("pack", ["repack"]),
            ("encode", ["quant"]),
            ("small4", ["step", "next_id", "encode_rare", "encode_e4", "layer_group", "d4_pack_abi"]),
        ]:
            lib = ctypes.CDLL(str(HERE / "Fidelity" / (name + ".dll")))
            for symbol in symbols:
                getattr(lib, symbol)
        ensure(lib.d4_pack_abi() == 2, "Wrong DLL ABI")
        print("Native Windows modules loaded, ABI 2.")


if __name__ == "__main__":
    main()
