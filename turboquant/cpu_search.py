"""TurboQuant_mse scores on the CPU from bit-plane codes (AgentMem Phase 2 · B2; protocol P2 §2).

`cpu_search.c` is compiled with the system C compiler (`cc`, OpenMP) the first time it is needed, into a cache folder
(`TQ_CPU_BUILD_DIR`, default `~/.cache/turboquant`), keyed by the source, the flags and this machine's CPU. Without a
compiler, `available()` is False and callers use the PyTorch path (`fastsearch.scores(..., backend="torch")`).

For each question a lookup table covers g = ⌊8 / b⌋ coordinates per entry (one byte of index): b = 1 → 8 coordinates,
2 → 4, 3 and 4 → 2. A memory's score is the sum of its table entries times its norm.

Two implementations in the C file give bit-for-bit the same scores: a portable loop and, where the compiler targets
AVX2, a version with AVX2 gathers. At load the two are timed on a small problem and the faster is used
(`TQ_CPU_IMPL=0` or `1` forces one); `info()` says which.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import subprocess
import tempfile

import numpy as np

__all__ = ["available", "group_size", "build_lut", "scores", "build_error", "info"]

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cpu_search.c")
_FLAG_SETS = (["-O3", "-march=native", "-fopenmp"], ["-O3", "-fopenmp"], ["-O3"])
_LIB = None
_ERR = None
_IMPL = 0
_CALIB: dict = {}


def group_size(b: int) -> int:
    if not 1 <= b <= 8:
        raise ValueError("bits must be 1–8")
    return 8 // b


def _cpu_id() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            lines = [ln for ln in f.read().splitlines() if ln.startswith(("model name", "flags"))][:2]
        return "|".join(lines)
    except OSError:
        return platform.processor() or platform.machine()


def _load():
    global _LIB, _ERR
    if _LIB is not None or _ERR is not None:
        return _LIB
    src = open(_SRC, "rb").read()
    cache = os.environ.get("TQ_CPU_BUILD_DIR", os.path.join(os.path.expanduser("~"), ".cache", "turboquant"))
    errors = []
    for flags in _FLAG_SETS:
        key = hashlib.sha256(src + " ".join(flags).encode() + _cpu_id().encode()).hexdigest()[:16]
        lib_path = os.path.join(cache, f"tq_cpu_search_{key}.so")
        try:
            if not os.path.exists(lib_path):
                os.makedirs(cache, exist_ok=True)
                fd, tmp = tempfile.mkstemp(suffix=".so", dir=cache)
                os.close(fd)
                r = subprocess.run(["cc", *flags, "-fPIC", "-shared", _SRC, "-o", tmp], capture_output=True, text=True)
                if r.returncode != 0:
                    os.remove(tmp)
                    errors.append(f"{' '.join(flags)}: {r.stderr.strip()[:200]}")
                    continue
                os.replace(tmp, lib_path)
            lib = ctypes.CDLL(lib_path)
            P = ctypes.c_void_p
            lib.tq_scores.argtypes = [P, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int, P,
                                      P, P, ctypes.c_int64, P, ctypes.c_int, ctypes.c_int]
            lib.tq_scores.restype = None
            lib.tq_has_avx2.restype = ctypes.c_int
            lib.flags = flags
            _LIB = lib
            _choose_impl(lib)
            return _LIB
        except (OSError, FileNotFoundError) as e:
            errors.append(f"{' '.join(flags)}: {e}")
    _ERR = "; ".join(errors) or "unknown"
    return None


def _choose_impl(lib) -> None:
    """The faster of the two implementations on a small problem (3 bits, d = 256, 32,768 memories, 2 threads)."""
    global _IMPL
    forced = os.environ.get("TQ_CPU_IMPL")
    if not lib.tq_has_avx2():
        _IMPL = 0
        _CALIB.update(avx2=False, chosen=0, reason="AVX2 not compiled in")
        return
    if forced in ("0", "1"):
        _IMPL = int(forced)
        _CALIB.update(avx2=True, chosen=_IMPL, reason="TQ_CPU_IMPL")
        return
    import time

    rng = np.random.default_rng(0)
    b, d, n = 3, 256, 32768
    planes = rng.integers(-2 ** 31, 2 ** 31, size=(b, d // 32, n), dtype=np.int64).astype(np.int32)
    norms = rng.random(n).astype(np.float32)
    lut = rng.standard_normal((d // 2, 64)).astype(np.float32)
    out = np.empty(n, np.float32)
    best = {}
    for impl in (0, 1):
        ts = []
        for _ in range(5):
            t = time.perf_counter()
            lib.tq_scores(planes.ctypes.data, n, n, b, d // 32, 2, lut.ctypes.data, norms.ctypes.data, None, 0,
                          out.ctypes.data, 2, impl)
            ts.append(time.perf_counter() - t)
        best[impl] = float(np.median(ts[1:]))
    _IMPL = int(best[1] < best[0])
    _CALIB.update(avx2=True, chosen=_IMPL, seconds=best, reason="timed")


def info() -> dict:
    """The compiler flags, whether AVX2 is compiled in, and which implementation is used (and why)."""
    lib = _load()
    return {"available": lib is not None, "flags": flags(), "impl": ["portable", "avx2"][_IMPL] if lib else None,
            **({k: v for k, v in _CALIB.items() if k != "chosen"} if lib else {"error": _ERR})}


def available() -> bool:
    return _load() is not None


def build_error() -> str | None:
    _load()
    return _ERR


def flags() -> list:
    lib = _load()
    return list(lib.flags) if lib is not None else []


_CODE_TABLES = {}


def _codes_table(b: int) -> np.ndarray:
    """(E, g) int: the code of each of the g coordinates for every plane-major (g·b)-bit index."""
    if b not in _CODE_TABLES:
        g = group_size(b)
        e = np.arange(1 << (g * b))[:, None, None]
        k = np.arange(b)[None, None, :]
        t = np.arange(g)[None, :, None]
        _CODE_TABLES[b] = (((e >> (k * g + t)) & 1) << k).sum(-1)
    return _CODE_TABLES[b]


def build_lut(qrot: np.ndarray, centroids: np.ndarray, b: int) -> np.ndarray:
    """(G, E) float32 lookup table for one rotated question (d,)."""
    g = group_size(b)
    Cv = np.asarray(centroids, np.float64)[_codes_table(b)]                    # (E, g)
    Qg = np.asarray(qrot, np.float64).reshape(-1, g)                          # (G, g): groups are consecutive
    return np.ascontiguousarray((Qg @ Cv.T).astype(np.float32))


def _plane_view(planes: np.ndarray):
    """A (b, W, n) int32 array, or a [:, :, :n] view of a larger buffer whose memory index is contiguous: the base
    pointer, the row stride in elements and n — no copy."""
    if planes.dtype != np.int32 or planes.ndim != 3:
        planes = np.ascontiguousarray(planes, np.int32)
    b, W, n = planes.shape
    s0, s1, s2 = (x // 4 for x in planes.strides)
    if s2 != 1 or s0 != W * s1 or s1 < n:
        planes = np.ascontiguousarray(planes)
        s1 = n
    return planes, s1, n


def scores(planes: np.ndarray, norms: np.ndarray, centroids: np.ndarray, qrot: np.ndarray, b: int,
           rows: np.ndarray | None = None, threads: int | None = None, impl: int | None = None) -> np.ndarray:
    """(m, n or len(rows)) float32 scores ‖x‖·⟨Πq, c[idx]⟩ for rotated questions qrot (m, d), on the CPU. `planes` may
    be a [:, :, :n] view of a larger buffer (no copy is made). impl: 0 portable, 1 AVX2 (default: the faster)."""
    lib = _load()
    if lib is None:
        raise RuntimeError(f"the CPU kernel could not be built: {_ERR}")
    planes, stride, n = _plane_view(planes)
    norms = np.ascontiguousarray(norms, np.float32)
    nb, W = planes.shape[:2]
    if nb != b or len(norms) < n:
        raise ValueError("planes do not hold b planes, or too few norms")
    qrot = np.atleast_2d(np.asarray(qrot, np.float32))
    if qrot.shape[1] != W * 32:
        raise ValueError("questions and codes have different dimensions")
    rws = None if rows is None else np.ascontiguousarray(rows, np.int64)
    if rws is not None and len(rws) and (rws.min() < 0 or rws.max() >= n):
        raise IndexError("rows out of range")
    m_out = n if rws is None else len(rws)
    out = np.empty((qrot.shape[0], m_out), np.float32)
    th = int(threads or os.cpu_count() or 1)
    g = group_size(b)
    for i in range(qrot.shape[0]):
        lut = build_lut(qrot[i], centroids, b)
        lib.tq_scores(planes.ctypes.data, n, stride, b, W, g, lut.ctypes.data, norms.ctypes.data,
                      None if rws is None else rws.ctypes.data, 0 if rws is None else len(rws),
                      out[i].ctypes.data, th, _IMPL if impl is None else int(impl))
    return out
