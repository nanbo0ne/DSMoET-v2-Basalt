"""Frozen quantization, adaptive residency. Only the locations depend on available memory."""

import ctypes as c
import numpy as np
from format_v2 import OUTER, masks, ensure, recipe, dictionary


def plan_mix(target, pin, native, rare):
    hot, cold = masks()
    ensure((int(hot.sum()), int(cold.sum())) == (native, rare), "Inconsistent precision map")
    order = np.asarray(recipe()["w2_25"] + recipe()["iq3_xxs_host_first"])
    tier = np.zeros((43, 256), dtype="i4")
    tier.ravel()[order[(np.arange(1, len(order) + 1) * 9.1875) < (target * 1024 + 1)]] = 2
    ensure(
        not tier[hot].any() and not tier[list(OUTER)].any() and np.all(tier[cold] == 2),
        "Not enough GPU or host headroom for fixed Fidelity tiers",
    )
    # Any layer with a W2.25 route must remain file-backed. Other layers
    # can put some routes in pinned memory, within the WDDM commit budget.
    for layer in recipe()["pin_layer_order"]:
        if cold[layer].any():
            continue
        amount = (tier[layer] == 2).sum() * 9.1875 / 1024
        if not amount or amount > pin:
            continue
        if (tier == 2).sum() - (tier[layer] != 0).sum() < rare * 1.20:
            continue
        if pin < 0.05:
            break
        tier[layer, tier[layer] != 0] = 1
        pin -= amount
    return tier, hot, cold


def prepare(r, book):
    lib = r.lib
    lib.config2.argtypes = [c.c_void_p] * 4
    lib.gain2.argtypes = [c.c_float]
    lib.get_rare.argtypes = [c.c_void_p]
    arr = dictionary(book)
    ensure([v.nbytes for v in arr] == [32768, 1024, 1024, 1024], "Invalid W2 table")
    r.check(lib.config2(*(v.ctypes.data for v in arr)))
    import os

    r.check(lib.gain2(float(os.environ["BS_GAIN2"])))
