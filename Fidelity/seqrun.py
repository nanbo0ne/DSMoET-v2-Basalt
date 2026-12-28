"""Layer-major group prefill. Prefers the sequential path when slack is tight."""

import ctypes as c


def bind(lib):
    P = c.c_void_p
    I = c.c_int
    lib.begin_group.argtypes = [I, P, P]
    lib.layer_group.argtypes = [I, P, P, I, P]
    lib.batch_bytes.argtypes = [I, P]
