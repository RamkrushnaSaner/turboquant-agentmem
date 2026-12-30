"""TurboQuant_mse scores on the CPU from bit-plane codes (AgentMem Phase 2 · B2; protocol P2 §2).

`cpu_search.c` is compiled with the system C compiler (`cc`, OpenMP) the first time it is needed, into a cache folder
(`TQ_CPU_BUILD_DIR`, default `~/.cache/turboquant`), keyed by the source, the flags and this machine's CPU. Without a
compiler, `available()` is False and callers use the PyTorch path (`fastsearch.scores(..., backend="torch")`).

For each question a lookup table covers g = ⌊8 / b⌋ coordinates per entry (one byte of index): b = 1 → 8 coordinates,
2 → 4, 3 and 4 → 2. A memory's score is the sum of its table entries times its norm.

Two implementations in the C file give bit-for-bit the same scores: a portable loop and, where the compiler targets
AVX2, a version with AVX2 gathers. At load the two are timed on a small problem and the faster is used
(`TQ_CPU_IMPL=0` or `1` forces one); `info()` says which.

Two layouts of the codes in RAM (AgentMem B2b, protocol P2 §3): "plane" — (b, d/32, n), B1's bit-planes — and "memory" —
(n, b·d/32), one memory's words side by side (`to_memory_wise`). Same bytes, bit-for-bit the same scores.

The rotation and the lookup table are computed in C as well (`rotate`, `build_lut`), not with NumPy's matrix product:
its BLAS helper threads keep spinning after the product and hold cores that the search needs, which cost B2 about 8 ms
per question on a 2-core machine (docs/RESULTS.md, B2).
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import subprocess
import tempfile

import numpy as np

__all__ = ["available", "group_size", "rotate", "build_lut", "scores", "rescore", "to_memory_wise", "to_plane_wise",
           "build_error", "info"]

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
            lib.tq_scores_mem.argtypes = [P, ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int, P, P, P,
                                          ctypes.c_int64, P, ctypes.c_int, ctypes.c_int]
            lib.tq_scores_mem.restype = None
            lib.tq_prepare.argtypes = [P, P, ctypes.c_int, P, ctypes.c_int, ctypes.c_int, P, P]
            lib.tq_prepare.restype = None
            lib.tq_rescore.argtypes = [P, P, ctypes.c_int64, ctypes.c_int, P, P, ctypes.c_int]
            lib.tq_rescore.restype = ctypes.c_int64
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


def rotate(q: np.ndarray, PiT: np.ndarray) -> np.ndarray:
    """Πq for questions q (m, d), PiT = Πᵀ (d, d) float32: float64 sums rounded to float32, on the calling thread,
    without BLAS (NumPy's einsum when there is no C compiler)."""
    q = np.ascontiguousarray(np.atleast_2d(q), np.float32)
    PiT = np.ascontiguousarray(PiT, np.float32)
    d = q.shape[1]
    if PiT.shape != (d, d):
        raise ValueError("questions and rotation have different dimensions")
    lib = _load()
    if lib is None:
        return np.einsum("md,de->me", q.astype(np.float64), PiT.astype(np.float64)).astype(np.float32)
    out = np.empty_like(q)
    for i in range(q.shape[0]):
        lib.tq_prepare(q[i].ctypes.data, PiT.ctypes.data, d, None, 0, 0, out[i].ctypes.data, None)
    return out


def build_lut(qrot: np.ndarray, centroids: np.ndarray, b: int) -> np.ndarray:
    """(G, E) float32 lookup table for one rotated question (d,), without BLAS."""
    g = group_size(b)
    qrot = np.ascontiguousarray(qrot, np.float32).reshape(-1)
    cent = np.ascontiguousarray(centroids, np.float32)
    if qrot.size % g or cent.shape != (1 << b,):
        raise ValueError("the question or the centroids do not fit the bit width")
    lib = _load()
    if lib is None:
        return np.einsum("Gt,et->Ge", qrot.astype(np.float64).reshape(-1, g),
                         cent.astype(np.float64)[_codes_table(b)]).astype(np.float32)
    lut = np.empty((qrot.size // g, 1 << (g * b)), np.float32)
    lib.tq_prepare(None, None, qrot.size, cent.ctypes.data, b, g, qrot.ctypes.data, lut.ctypes.data)
    return lut


def rescore(fds: np.ndarray, offsets: np.ndarray, q: np.ndarray, threads: int = 1) -> np.ndarray:
    """Exact float64 scores (m, k) of questions q (m, d) against float16 vectors on disk: candidate (i, j) is the d
    values at byte offsets[i, j] of the open file fds[i, j]. Read and summed in C; OSError if one cannot be read. One
    thread: a second saves 0.2 ms for 640 candidates (d = 1,024, 2 cores), but when other programs keep the cores busy the
    first waits about 10 ms for it."""
    lib = _load()
    if lib is None:
        raise RuntimeError(f"the CPU kernel could not be built: {_ERR}")
    q = np.ascontiguousarray(np.atleast_2d(q), np.float32)
    fds, offsets = np.ascontiguousarray(fds, np.int32), np.ascontiguousarray(offsets, np.int64)
    if fds.shape != offsets.shape or fds.ndim != 2 or len(fds) != len(q):
        raise ValueError("one row of files and offsets per question")
    out = np.empty(fds.shape, np.float64)
    for i in range(len(q)):
        bad = lib.tq_rescore(fds[i].ctypes.data, offsets[i].ctypes.data, fds.shape[1], q.shape[1], q[i].ctypes.data,
                             out[i].ctypes.data, int(threads))
        if bad:
            raise OSError(f"vector at byte {offsets[i, bad - 1]} of file {fds[i, bad - 1]} could not be read")
    return out


def to_memory_wise(planes: np.ndarray) -> np.ndarray:
    """(b, W, n) plane-wise codes → (n, b·W) memory-wise codes (a copy)."""
    b, W, n = planes.shape
    out = np.empty((n, b * W), np.int32)
    for s in range(0, n, 8192):                                    # in blocks: a whole-array transpose misses the caches
        out[s:s + 8192] = planes[:, :, s:s + 8192].reshape(b * W, -1).T
    return out


def to_plane_wise(codes: np.ndarray, b: int) -> np.ndarray:
    """(n, b·W) memory-wise codes → (b, W, n) plane-wise codes (a copy)."""
    n, bw = codes.shape
    out = np.empty((bw, n), np.int32)
    for s in range(0, n, 8192):
        out[:, s:s + 8192] = codes[s:s + 8192].T
    return out.reshape(b, bw // b, n)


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


def scores(codes: np.ndarray, norms: np.ndarray, centroids: np.ndarray, qrot: np.ndarray, b: int,
           rows: np.ndarray | None = None, threads: int | None = None, impl: int | None = None,
           layout: str = "plane") -> np.ndarray:
    """(m, n or len(rows)) float32 scores ‖x‖·⟨Πq, c[idx]⟩ for rotated questions qrot (m, d), on the CPU. codes:
    plane-wise (b, d/32, n), which may be a [:, :, :n] view of a larger buffer (no copy is made), or, with
    layout="memory", memory-wise (n, b·d/32). impl: 0 portable, 1 AVX2 (default: the faster)."""
    lib = _load()
    if lib is None:
        raise RuntimeError(f"the CPU kernel could not be built: {_ERR}")
    if layout == "plane":
        codes, stride, n = _plane_view(codes)
        nb, W = codes.shape[:2]
    elif layout == "memory":
        codes = np.ascontiguousarray(codes, np.int32)
        n, bw = codes.shape
        nb, W = (b if bw % b == 0 else -1), bw // b
    else:
        raise ValueError("layout: plane or memory")
    norms = np.ascontiguousarray(norms, np.float32)
    if nb != b or len(norms) < n:
        raise ValueError("the codes do not hold b planes, or too few norms")
    qrot = np.atleast_2d(np.asarray(qrot, np.float32))
    if qrot.shape[1] != W * 32:
        raise ValueError("questions and codes have different dimensions")
    rws = None if rows is None else np.ascontiguousarray(rows, np.int64)
    if rws is not None and len(rws) and (rws.min() < 0 or rws.max() >= n):
        raise IndexError("rows out of range")
    m_out = n if rws is None else len(rws)
    out = np.empty((qrot.shape[0], m_out), np.float32)
    th = int(threads or os.cpu_count() or 1)
    g, how = group_size(b), _IMPL if impl is None else int(impl)
    r_ptr, r_n = (None, 0) if rws is None else (rws.ctypes.data, len(rws))
    for i in range(qrot.shape[0]):
        lut = build_lut(qrot[i], centroids, b)
        if layout == "plane":
            lib.tq_scores(codes.ctypes.data, n, stride, b, W, g, lut.ctypes.data, norms.ctypes.data, r_ptr, r_n,
                          out[i].ctypes.data, th, how)
        else:
            lib.tq_scores_mem(codes.ctypes.data, n, b, W, g, lut.ctypes.data, norms.ctypes.data, r_ptr, r_n,
                              out[i].ctypes.data, th, how)
    return out
