"""AgentMem memory store (protocols: `docs/AGENTMEM_P2_PROTOCOL.md` §2, `docs/AGENTMEM_P3_PROTOCOL.md` §2).

A long-term memory for an AI agent: embedding vectors with a repository (and optional metadata), kept compressed with
TurboQuant under a RAM budget, searched with a re-check against a float16 copy on disk, safe across crashes.

    store = MemoryStore.create("mem/", dim=1024, ram_budget=500e6)
    ids = store.add(vectors, repos=["owner/repo", ...], tasks=["bug-17", ...], meta=[{"attempt": 3}, ...])
    hits = store.search(question_vectors, k=5, repo="owner/repo", distinct=True)   # hits.ids, hits.scores (float64)
    store.delete(ids[:10]); store.compact()
    store.forget(keep=0.5)                                               # a random half of the memories
    store.close()
    store = MemoryStore.open("mem/")                                     # after a restart or a crash

**On disk.** Write-once segments (`segments/<name>/`: bit-plane codes, float32 norms, ids, repository codes, the
float16 copy, optional task hashes and metadata) and one `MANIFEST` (JSON with its own checksum) that lists them with the SHA-256 and
size of every file. A change writes new files and fsyncs them and their folder, then replaces the manifest in one step
(temporary file, fsync, rename, fsync of the store folder). A crash leaves the old manifest or the new one; files it does
not list are removed the next time the store is opened for writing. One writer at a time (a lock file, released by the
operating system if the process dies); any number of read-only openers.

**The rule** (`agentmem/rule.py`, Phase 1): fp16 with exact search while every memory fits; otherwise TurboQuant at the
largest bit width that keeps every memory, re-checking the top k(b) against the float16 copy. When the store outgrows
its width (or its budget changes), every segment is re-encoded from its float16 copy within the same change. When even
1 bit does not fit, the store refuses the change (`BudgetError`) or, created with `when_full="forget"`, forgets.

**Forgetting** (Phase 3) removes random single memories from RAM and disk: C1 found no rule that reliably beats chance.
Each id has a fixed pseudo-random priority under the store's seed and the highest are kept, so what is kept is a uniform
sample of everything ever added, however it was batched. To choose yourself, use `delete` and `compact`.

**One memory per task** (`search(distinct=True)`): memories added with the same task label (say, the same bug) take one
place in the answer, so that five results come from five tasks (C1: useful fixes are found more often).

**Codes are made from the float16 copy** (vectors rounded to float16, then quantized in float32), so re-encoding
reproduces them. TurboQuant needs no training: a memory's code does not depend on the other memories (up to float32
rounding, which can differ with the batch size on a GPU — A4 §15 D2).
"""
from __future__ import annotations

import functools
import hashlib
import io
import json
import os
import shutil
import uuid
from dataclasses import dataclass

import numpy as np

from . import rule as R

FORMAT = 1
MANIFEST = "MANIFEST"
LOCK = "LOCK"
LAYOUTS = ("plane", "memory")
DEFAULT_CPU_LAYOUT = "memory"  # codes in RAM for a CPU store, picked by B2b's rule (docs/RESULTS.md); a GPU store: "plane"
TIE_MARGIN = 32           # candidates beyond the depth kept so that score ties resolve to the lower row (as A5)

__all__ = ["MemoryStore", "SearchResult", "StoreError", "ChecksumError", "BudgetError", "FileOps", "InjectedFailure"]


class StoreError(Exception):
    pass


class ChecksumError(StoreError):
    pass


class BudgetError(StoreError):
    pass


class InjectedFailure(Exception):
    """Raised by `FileOps` when a test makes a given file operation fail (a simulated crash)."""


# ---------------------------------------------------------------------------------- file operations
class FileOps:
    """Every write, fsync, rename and folder creation of a change goes through here. Tests set `fail_at` to make the
    n-th operation fail; a failing write leaves half of its bytes, as a crash in the middle of it would."""

    def __init__(self):
        self.count = 0
        self.fail_at: int | None = None
        self.log: list = []

    def _tick(self, what: str):
        self.count += 1
        self.log.append(what)
        if self.fail_at is not None and self.count == self.fail_at:
            raise InjectedFailure(f"operation {self.count}: {what}")

    def write(self, path: str, data: bytes) -> str:
        """Write and fsync a new file; returns its SHA-256."""
        name = os.path.basename(path)
        try:
            self._tick(f"write {name}")
        except InjectedFailure:
            with open(path, "wb") as f:
                f.write(data[:len(data) // 2])
            raise
        with open(path, "wb") as f:
            f.write(data)
            f.flush()
            self._tick(f"fsync {name}")
            os.fsync(f.fileno())
        return hashlib.sha256(data).hexdigest()

    def mkdir(self, path: str):
        self._tick(f"mkdir {os.path.basename(path)}")
        os.makedirs(path, exist_ok=True)

    def fsync_dir(self, path: str):
        self._tick(f"fsync dir {os.path.basename(path) or path}")
        if os.name == "nt":                                   # Windows cannot fsync a folder
            return
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def rename(self, src: str, dst: str):
        self._tick(f"rename {os.path.basename(src)} → {os.path.basename(dst)}")
        os.replace(src, dst)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def _npy(a: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, np.ascontiguousarray(a), allow_pickle=False)
    return buf.getvalue()


def _load_npy(path: str) -> np.ndarray:
    return np.load(path, allow_pickle=False)


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(f"{type(o).__name__} is not JSON serializable")


def _task_hashes(tasks) -> np.ndarray:
    """A 64-bit hash per task label; 0 for None (a memory without a task)."""
    table = {None: 0}
    for t in tasks:
        if t not in table:
            table[t] = int.from_bytes(hashlib.blake2b(str(t).encode(), digest_size=8).digest(), "little", signed=True) or 1
    return np.fromiter((table[t] for t in tasks), np.int64, len(tasks))


def keep_priority(ids, seed: int) -> np.ndarray:
    """Which memories stay when the store forgets: the ones with the highest value. Element `id` of the SplitMix64
    sequence that starts at the seed's hash — uniform, and different for different ids."""
    start = int.from_bytes(hashlib.blake2b(b"forget %d" % int(seed), digest_size=8).digest(), "little")
    with np.errstate(over="ignore"):
        z = np.uint64(start) + np.asarray(ids, np.int64).astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def _manifest_checksum(man: dict) -> str:
    body = {k: v for k, v in man.items() if k != "checksum"}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def _check_when_full(w: str) -> str:
    if w not in ("refuse", "forget"):
        raise ValueError("when_full: refuse or forget")
    return w


# ---------------------------------------------------------------------------------- helpers
@dataclass
class SearchResult:
    ids: np.ndarray        # (m, k) int64 memory ids, −1 where fewer than k memories qualify
    scores: np.ndarray     # (m, k) float64: exact scores against the float16 copy when re-checked (−inf where none)
    rows: np.ndarray       # (m, k) int64 positions in the store's current order (they change after compact)


class _Growable:
    """A (…, capacity) array whose last axis grows by doubling, so appending does not copy the whole store each time.
    `view()` is the [..., :n] slice (memory index contiguous, as the kernels need)."""

    def __init__(self, head: tuple, dtype, torch_device=None):
        self.head, self.dtype, self.device = head, dtype, torch_device
        self.n = 0
        self.buf = self._alloc(1024)

    def _alloc(self, cap):
        if self.device is None:
            return np.zeros((*self.head, cap), self.dtype)
        import torch

        return torch.zeros((*self.head, cap), dtype=self.dtype, device=self.device)

    def append(self, a):
        k = a.shape[-1]
        if self.n + k > self.buf.shape[-1]:
            new = self._alloc(max(2 * self.buf.shape[-1], self.n + k))
            new[..., :self.n] = self.buf[..., :self.n]
            self.buf = new
        self.buf[..., self.n:self.n + k] = a
        self.n += k

    def view(self):
        return self.buf[..., :self.n]


class _Codes:
    """The codes in RAM, in one of two layouts of the same bytes: "plane" — (b, d/32, n), B1's bit-planes — or "memory"
    — (n, b·d/32), one memory's words side by side, which a CPU search of scattered memories reads faster (B2b).
    Both take and give plane-wise blocks; the files on disk are plane-wise in either case."""

    def __init__(self, b: int, W: int, layout: str):
        self.b, self.W, self.layout, self.n = b, W, layout, 0
        self._g = _Growable((b, W), np.int32) if layout == "plane" else None
        self._buf = np.zeros((1024, b * W), np.int32) if layout == "memory" else None

    def append(self, planes: np.ndarray):
        k = planes.shape[-1]
        if self._g is not None:
            self._g.append(planes)
        else:
            from turboquant.cpu_search import to_memory_wise

            if self.n + k > self._buf.shape[0]:
                new = np.zeros((max(2 * self._buf.shape[0], self.n + k), self.b * self.W), np.int32)
                new[:self.n] = self._buf[:self.n]
                self._buf = new
            self._buf[self.n:self.n + k] = to_memory_wise(planes)
        self.n += k

    def raw(self) -> np.ndarray:
        """The codes as held, for `cpu_search.scores(..., layout=self.layout)`; no copy."""
        return self._g.view() if self._g is not None else self._buf[:self.n]

    def view(self, lo: int = 0, hi: int | None = None) -> np.ndarray:
        """Plane-wise codes (b, d/32, hi − lo) of memories lo..hi (a view when held plane-wise, else a copy)."""
        hi = self.n if hi is None else hi
        if self._g is not None:
            return self._g.view()[:, :, lo:hi]
        from turboquant.cpu_search import to_plane_wise

        return to_plane_wise(self._buf[lo:hi], self.b)


def _mutating(fn):
    """A change: refused on a read-only or broken store; if it fails after its manifest was renamed into place, the
    object no longer matches the disk and must be reopened."""

    @functools.wraps(fn)
    def wrap(self, *a, **kw):
        if self._closed:
            raise StoreError("the store is closed")
        if self._readonly:
            raise StoreError("the store was opened read-only")
        if self._broken:
            raise StoreError("an earlier change failed after it was committed; reopen the store")
        self._renamed = False
        try:
            return fn(self, *a, **kw)
        except BaseException:
            if self._renamed:
                self._broken = True
            raise

    return wrap


# ---------------------------------------------------------------------------------- the store
class MemoryStore:
    # ---------------------------------------------------------------- create / open / close
    @classmethod
    def create(cls, path: str, dim: int, ram_budget: float, seed: int = 0, device=None,
               ops: FileOps | None = None, layout: str | None = None, when_full: str = "refuse") -> "MemoryStore":
        """A new, empty store. dim: a multiple of 32. seed: of the quantizer's rotation and of what is forgotten. layout:
        how the codes lie in RAM, "plane" or "memory" (default: "plane" on a GPU, DEFAULT_CPU_LAYOUT on a CPU); answers
        and files are the same. when_full: when even 1 bit does not fit, "refuse" the change (BudgetError) or "forget"
        random single memories."""
        _check_when_full(when_full)
        if os.path.exists(os.path.join(path, MANIFEST)):
            raise StoreError(f"a store already exists at {path}")
        if int(dim) != dim or dim < 32 or dim % 32:
            raise ValueError("dim must be a positive multiple of 32")
        os.makedirs(path, exist_ok=True)
        man = {"format": FORMAT, "generation": 0, "dim": int(dim), "seed": int(seed), "ram_budget": float(ram_budget),
               "mode": None, "bits": 0, "recheck": 0, "next_id": 0, "repos": [], "segments": [], "tombstones": None,
               "when_full": when_full, "forgotten": 0}
        store = cls(path, man, device, ops or FileOps(), readonly=False, layout=layout)
        try:
            for sub in ("segments", "tomb"):
                store.ops.mkdir(os.path.join(path, sub))
            store.ops.fsync_dir(path)
            store._commit(man)
        except BaseException:
            store.close()
            raise
        return store

    @classmethod
    def open(cls, path: str, device=None, verify: str = "quick", readonly: bool = False,
             ops: FileOps | None = None, layout: str | None = None) -> "MemoryStore":
        """Open a store. verify: "quick" (sizes, and the checksums of what is loaded into RAM), "full" (every file,
        the float16 copies too) or "none" (sizes only). A missing or corrupt file raises ChecksumError rather than
        giving wrong answers. Writers take the store's lock and remove files the manifest does not list. layout: as in
        `create` (a matter of this process's RAM, not of the files)."""
        if verify not in ("none", "quick", "full"):
            raise ValueError("verify: none, quick or full")
        mp = os.path.join(path, MANIFEST)
        if not os.path.exists(mp):
            raise StoreError(f"no store at {path}")
        try:
            with open(mp, "rb") as f:
                man = json.loads(f.read())
        except (ValueError, UnicodeDecodeError) as e:
            raise ChecksumError(f"MANIFEST unreadable: {e}") from e
        if man.get("checksum") != _manifest_checksum(man):
            raise ChecksumError("MANIFEST checksum differs")
        if man.get("format") != FORMAT:
            raise StoreError(f"unsupported store format {man.get('format')}")
        store = cls(path, man, device, ops or FileOps(), readonly=readonly, layout=layout)
        try:
            store._load(verify)
            if not readonly:
                store._collect_garbage()
        except BaseException:
            store.close()
            raise
        return store

    def __init__(self, path: str, man: dict, device, ops: FileOps, readonly: bool, layout: str | None = None):
        import torch

        if layout is not None and layout not in LAYOUTS:
            raise ValueError("layout: plane or memory")

        self.path, self.man, self.ops, self._readonly = path, man, ops, readonly
        self.device = torch.device(device) if device is not None else (
            torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        self.layout = layout or ("plane" if self.device.type == "cuda" else DEFAULT_CPU_LAYOUT)
        self.threads: int | None = None             # CPU search threads (None: every core)
        self.gpu_config: dict = {}                 # B1 kernel block sizes, e.g. {"block_n": 128, "num_warps": 4}
        self._broken = self._renamed = self._closed = False
        self._lock_fd = None
        self._quantizers: dict = {}
        self._cpu_q: dict = {}
        if not readonly:
            self._take_lock()
        self._reset_memory()

    def _take_lock(self):
        try:
            import fcntl
        except ImportError:                       # Windows: no advisory lock; one writer is the caller's duty
            return
        fd = os.open(os.path.join(self.path, LOCK), os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            raise StoreError(f"another process is writing to the store at {self.path}") from None
        self._lock_fd = fd

    def _reset_memory(self):
        self._planes: _Codes | None = None         # the codes in RAM — TurboQuant mode
        self._f16_rows: list = []                  # float16 (n, d) blocks — fp16 mode
        self._norms = _Growable((), np.float32)
        self._ids = _Growable((), np.int64)
        self._repo = _Growable((), np.int32)
        self._dead = np.zeros(0, bool)
        self._seg_start: list = []
        self._copies: list = []
        self._tasks: list = []                     # per segment: its task hashes on disk (memory-mapped), or None
        self._dev: dict = {}
        self._repo_rows: dict = {}
        self._id_pos = None
        self._version = getattr(self, "_version", 0) + 1     # bumped by every change: device caches key on it

    def close(self):
        self._closed = True
        for fd in self._copies:
            try:
                os.close(fd)
            except OSError:
                pass
        self._copies, self._tasks = [], []
        self._dev = {}
        if self._lock_fd is not None:
            try:
                os.close(self._lock_fd)
            except OSError:
                pass
            self._lock_fd = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    # ---------------------------------------------------------------- properties
    @property
    def d(self) -> int:
        return int(self.man["dim"])

    @property
    def n(self) -> int:
        """Memories held, deleted ones included until `compact`."""
        return self._ids.n

    @property
    def n_live(self) -> int:
        return int(self.n - self._dead.sum())

    @property
    def mode(self):
        return self.man["mode"]

    @property
    def bits(self) -> int:
        return int(self.man["bits"])

    @property
    def recheck_depth(self) -> int:
        return int(self.man["recheck"])

    @property
    def ram_budget(self) -> float:
        return float(self.man["ram_budget"])

    @property
    def when_full(self) -> str:
        return self.man.get("when_full", "refuse")

    def ids(self, include_deleted: bool = False) -> np.ndarray:
        a = self._ids.view()
        return a.copy() if include_deleted else a[~self._dead].copy()

    def stats(self) -> dict:
        n, d = self.n, self.d
        ram = R.fp16_bytes(n, d) if self.mode == "fp16" else R.tq_bytes(n, d, self.bits) if self.mode == "tq" else 0
        return {"memories": n, "live": self.n_live, "mode": self.mode, "bits": self.bits, "recheck": self.recheck_depth,
                "segments": len(self.man["segments"]), "ram_bytes_rule": int(ram), "ram_budget": self.ram_budget,
                "generation": self.man["generation"], "repos": len(self.man["repos"]), "when_full": self.when_full,
                "forgotten": int(self.man.get("forgotten", 0))}

    # ---------------------------------------------------------------- the rule and the quantizer
    def _fit(self, new_ids: np.ndarray, ram: float, when_full: str) -> tuple:
        """The rule for the store plus new memories: (the format, which held memories stay, which new ones, how many
        are forgotten)."""
        n, n_new = self.n, len(new_ids)
        t = R.choose(n + n_new, self.d, ram)                            # deleted memories hold RAM until compact
        if t["mode"] is not None:
            return t, np.ones(n, bool), np.ones(n_new, bool), 0
        if when_full == "forget":
            live = np.concatenate([~self._dead, np.ones(n_new, bool)])
            total = int(live.sum())
            t = R.choose(total, self.d, ram)                            # leaving out the deleted ones may be enough
            if t["mode"] is not None:
                return t, live[:n], live[n:], 0
            room = int(R.FORGET_TO * R.capacity(self.d, ram))
            if room >= 1:
                keep = self._highest(np.concatenate([self._ids.view(), new_ids]), live, room)
                return R.choose(room, self.d, ram), keep[:n], keep[n:], total - room
        raise BudgetError(f"{n + n_new:,} memories of dimension {self.d} do not fit in {ram:,.0f} bytes even at 1 bit"
                          + ("" if when_full == "forget" else " (when_full=\"forget\" would forget some of them)"))

    def _highest(self, ids: np.ndarray, live: np.ndarray, n: int) -> np.ndarray:
        """Mask of the n live memories with the highest priority."""
        rows = np.flatnonzero(live)
        p = keep_priority(ids[rows], self.man["seed"])
        keep = np.zeros(len(ids), bool)
        keep[rows[np.argsort(p)[len(rows) - n:]]] = True
        return keep

    def _quantizer(self, b: int):
        if b not in self._quantizers:
            import torch

            from turboquant.quant_mse import TurboQuantMSE, TurboQuantMSEConfig

            cfg = TurboQuantMSEConfig(d=self.d, b=b, seed=self.man["seed"], norm_dtype=torch.float32,
                                      max_chunk_elements=1 << 24)
            self._quantizers[b] = TurboQuantMSE(cfg, device=self.device)
        return self._quantizers[b]

    def _cpu_quant(self, b: int):
        if b not in self._cpu_q:
            q = self._quantizer(b)
            self._cpu_q[b] = (np.ascontiguousarray(q.Pi.float().cpu().numpy().T),
                              np.ascontiguousarray(q.centroids.float().cpu().numpy()))
        return self._cpu_q[b]

    def _encode(self, x16: np.ndarray, b: int):
        """float16 vectors (n, d) → bit-planes (b, d/32, n) int32 and norms (n,) float32, as TurboQuantIndex.add does
        (chunks of 2²⁴ / d rows, float32, on the store's device)."""
        import torch

        from turboquant import fastsearch as FS

        q = self._quantizer(b)
        step = max(1, (1 << 24) // self.d)
        planes, norms = [], []
        for s in range(0, x16.shape[0], step):
            x = torch.as_tensor(np.ascontiguousarray(x16[s:s + step]), device=self.device).float()
            code = q.quant(x)
            planes.append(FS.to_planes(code.idx, b).cpu().numpy())
            norms.append(code.norm.reshape(-1).float().cpu().numpy())
        return np.concatenate(planes, axis=2), np.concatenate(norms)

    # ---------------------------------------------------------------- writing
    def _commit(self, man: dict):
        """Replace the manifest in one step: temporary file, fsync, rename, fsync of the store folder."""
        man["checksum"] = _manifest_checksum(man)
        tmp = os.path.join(self.path, MANIFEST + ".tmp")
        self.ops.write(tmp, json.dumps(man, indent=1, sort_keys=True).encode())
        self.ops.rename(tmp, os.path.join(self.path, MANIFEST))
        self._renamed = True
        self.man = man
        self.ops.fsync_dir(self.path)

    def _new_manifest(self) -> dict:
        m = json.loads(json.dumps(self.man))
        m["generation"] += 1
        return m

    def _seg_dir(self, name: str) -> str:
        return os.path.join(self.path, "segments", name)

    def _ensure_dir(self, path: str):
        if not os.path.isdir(path):
            self.ops.mkdir(path)
            self.ops.fsync_dir(os.path.dirname(path))

    def _write_segment(self, files: dict, n: int) -> dict:
        """A new segment: files written under tmp/, fsynced, the folder moved into segments/ by one rename."""
        tmp_root, seg_root = os.path.join(self.path, "tmp"), os.path.join(self.path, "segments")
        self._ensure_dir(tmp_root)
        self._ensure_dir(seg_root)
        name = f"s{self.man['generation'] + 1:06d}-{uuid.uuid4().hex[:8]}"
        tmp = os.path.join(tmp_root, name)
        self.ops.mkdir(tmp)
        entry = {"name": name, "n": int(n), "files": {}, "sha256": {}, "bytes": {}}
        for key, (fname, data) in files.items():
            entry["sha256"][key] = self.ops.write(os.path.join(tmp, fname), data)
            entry["files"][key], entry["bytes"][key] = fname, len(data)
        self.ops.fsync_dir(tmp)
        self.ops.rename(tmp, self._seg_dir(name))
        self.ops.fsync_dir(seg_root)
        return entry

    def _write_extra(self, seg: dict, files: dict) -> dict:
        """New files in an existing segment (re-encoding): new names, never over a file the manifest lists."""
        d = self._seg_dir(seg["name"])
        s = json.loads(json.dumps(seg))
        for key, (fname, data) in files.items():
            s["sha256"][key] = self.ops.write(os.path.join(d, fname), data)
            s["files"][key], s["bytes"][key] = fname, len(data)
        self.ops.fsync_dir(d)
        return s

    def _rewrite(self, man: dict, keep: np.ndarray, target: dict) -> list:
        """The store's segments holding only the memories in `keep` (a mask over its rows), in the target format; order
        kept. Written, not yet committed. A segment that loses memories is written anew; one that only changes its width
        gets new codes and norms, made from its float16 copy; any other stays as it is."""
        g, b, tq = man["generation"], target["bits"], target["mode"] == "tq"
        encode = tq and (self.mode != "tq" or self.bits != b)
        out = []
        for i, seg in enumerate(self.man["segments"]):
            lo, hi = self._seg_start[i], self._seg_start[i] + seg["n"]
            k = keep[lo:hi]
            if k.all():
                if encode:
                    planes, norms = self._encode(self._read_copy(seg), b)
                    seg = self._write_extra(seg, {"planes": (f"planes_b{b}_g{g}.npy", _npy(planes)),
                                                  "norms": (f"norms_g{g}.npy", _npy(norms))})
                out.append(seg)
                continue
            if not k.any():
                continue
            x16 = np.ascontiguousarray(self._read_copy(seg)[k])
            planes, norms = self._encode(x16, b) if encode else (self._planes.view(lo, hi)[:, :, k] if tq else None,
                                                                 self._norms.view()[lo:hi][k])
            files = {"ids": ("ids.npy", _npy(self._ids.view()[lo:hi][k])),
                     "repo": ("repo.npy", _npy(self._repo.view()[lo:hi][k])),
                     "norms": ("norms.npy", _npy(norms)), "copy": ("copy.f16", x16.tobytes())}
            if tq:
                files["planes"] = (f"planes_b{b}_g{g}.npy", _npy(planes))
            if self._tasks[i] is not None:
                files["task"] = ("task.npy", _npy(self._tasks[i][k]))
            if "meta" in seg["files"]:
                with open(os.path.join(self._seg_dir(seg["name"]), seg["files"]["meta"]), "rb") as f:
                    lines = f.read().splitlines(keepends=True)
                files["meta"] = ("meta.jsonl", b"".join(ln for ln, kk in zip(lines, k) if kk))
            out.append(self._write_segment(files, int(k.sum())))
        return out

    def _read_copy(self, seg: dict) -> np.ndarray:
        p = os.path.join(self._seg_dir(seg["name"]), seg["files"]["copy"])
        return np.fromfile(p, np.float16).reshape(-1, self.d)

    # ---------------------------------------------------------------- changes
    @_mutating
    def add(self, vectors, repos, ids=None, meta=None, tasks=None) -> np.ndarray:
        """Add memories (n, d) with one repository each (strings), optional task labels (strings, None for a memory
        without one; for `search(distinct=True)`) and optional metadata (JSON-able dicts); returns their ids. One
        segment, one commit (re-encoding every segment first if the rule's width changes). A full store that forgets does
        so in the same commit; `get` then gives None for a forgotten id, which can be one of the new ones."""
        x16 = np.asarray(vectors).astype(np.float16)
        if x16.ndim != 2 or x16.shape[1] != self.d:
            raise ValueError(f"expected (n, {self.d}) vectors")
        n_new = x16.shape[0]
        if n_new == 0:
            return np.zeros(0, np.int64)
        if not np.isfinite(x16).all():
            raise ValueError("vectors must be finite after rounding to float16")
        repos = [str(r) for r in repos]
        if any(a is not None and len(a) != n_new for a in (repos, meta, tasks)):
            raise ValueError("one repository (and one task and one metadata entry, if any) per memory")
        tasks = None if tasks is None else _task_hashes(list(tasks))
        if ids is None:
            ids = np.arange(self.man["next_id"], self.man["next_id"] + n_new, dtype=np.int64)
        else:
            ids = np.asarray(ids, np.int64).reshape(-1)
            if len(ids) != n_new or len(np.unique(ids)) != n_new or (ids < 0).any() or np.isin(ids, self._ids.view()).any():
                raise ValueError("ids must be new, unique and ≥ 0")
        target, keep_old, keep_new, forgotten = self._fit(ids, self.ram_budget, self.when_full)
        man = self._new_manifest()
        table = {r: i for i, r in enumerate(man["repos"])}
        for r in repos:
            if r not in table:
                table[r] = len(man["repos"])
                man["repos"].append(r)
        rcodes = np.fromiter((table[r] for r in repos), np.int32, n_new)
        changes = target["mode"] != self.mode or target["bits"] != self.bits or not keep_old.all()
        if changes:
            man["segments"] = self._rewrite(man, keep_old, target)
        if not keep_old.all():
            man["tombstones"] = None
        man["forgotten"] = man.get("forgotten", 0) + forgotten
        man["next_id"] = int(max(man["next_id"], ids.max() + 1))
        added = ids
        if not keep_new.all():
            x16, ids, rcodes = x16[keep_new], ids[keep_new], rcodes[keep_new]
            tasks = None if tasks is None else tasks[keep_new]
            meta = None if meta is None else [m for m, k in zip(meta, keep_new) if k]
        planes = norms = None
        if len(ids):
            planes, norms = self._add_segment(man, target, x16, ids, rcodes, tasks, meta)
        man["mode"], man["bits"], man["recheck"] = target["mode"], target["bits"], target["recheck"]
        self._commit(man)
        if changes:                                       # a new format or fewer memories: load the committed state
            self._reload()
        else:
            self._append_memory(man["segments"][-1], ids, rcodes, norms, planes, x16)
        self._collect_garbage()
        return added

    def _add_segment(self, man, target, x16, ids, rcodes, tasks, meta) -> tuple:
        files = {"ids": ("ids.npy", _npy(ids)), "repo": ("repo.npy", _npy(rcodes)),
                 "copy": ("copy.f16", np.ascontiguousarray(x16).tobytes())}
        planes = None
        if target["mode"] == "tq":
            planes, norms = self._encode(x16, target["bits"])
            files["planes"] = (f"planes_b{target['bits']}_g{man['generation']}.npy", _npy(planes))
        else:
            norms = np.linalg.norm(x16.astype(np.float32), axis=1).astype(np.float32)
        files["norms"] = ("norms.npy", _npy(norms))
        if tasks is not None:
            files["task"] = ("task.npy", _npy(tasks))
        if meta is not None:
            files["meta"] = ("meta.jsonl", "".join(json.dumps(m, sort_keys=True, default=_json_default) + "\n"
                                                   for m in meta).encode())
        man["segments"].append(self._write_segment(files, len(ids)))
        return planes, norms

    def _append_memory(self, entry, ids, rcodes, norms, planes, x16):
        self._seg_start.append(self.n)
        self._copies.append(os.open(os.path.join(self._seg_dir(entry["name"]), entry["files"]["copy"]), os.O_RDONLY))
        self._tasks.append(self._map_tasks(entry))
        self._ids.append(ids)
        self._repo.append(rcodes)
        self._norms.append(norms)
        self._dead = np.concatenate([self._dead, np.zeros(len(ids), bool)])
        if self.mode == "tq":
            if self._planes is None:
                self._planes = _Codes(self.bits, self.d // 32, self.layout)
            self._planes.append(planes)
            if "planes" in self._dev:
                import torch

                self._dev["planes"].append(torch.as_tensor(planes, device=self._dev["device"]))
                self._dev["norms"].append(torch.as_tensor(norms, device=self._dev["device"]))
        else:
            self._f16_rows.append(x16)
            self._dev.pop("f16", None)
        self._repo_rows, self._id_pos = {}, None
        self._version += 1

    @_mutating
    def set_budget(self, ram_budget: float, when_full: str | None = None):
        """A new RAM budget (and, if given, a new `when_full`); one commit, re-encoding every segment when the rule's
        width changes, forgetting when not even 1 bit fits and the store may forget."""
        when_full = self.when_full if when_full is None else _check_when_full(when_full)
        target, keep, _, forgotten = self._fit(np.zeros(0, np.int64), float(ram_budget), when_full)
        man = self._new_manifest()
        man["ram_budget"], man["when_full"] = float(ram_budget), when_full
        self._change_format(man, keep, target, forgotten)

    def _change_format(self, man: dict, keep: np.ndarray, target: dict, forgotten: int):
        """Commit `man` with only the memories in `keep`, in the target format."""
        changes = self.mode is not None and (target["mode"] != self.mode or target["bits"] != self.bits
                                             or not keep.all())
        if changes:
            man["segments"] = self._rewrite(man, keep, target)
            man["mode"], man["bits"], man["recheck"] = target["mode"], target["bits"], target["recheck"]
            if not keep.all():
                man["tombstones"] = None
            man["forgotten"] = man.get("forgotten", 0) + forgotten
        self._commit(man)
        if changes:
            self._reload()
        self._collect_garbage()

    @_mutating
    def forget(self, keep) -> int:
        """Keep random single memories and remove the others from RAM and disk, in one commit. keep: a share (a float,
        0 < keep ≤ 1) or a number (an int) of the live memories. Returns how many were forgotten. Deleted memories go
        too, and the rule picks the width for what is left."""
        live = self.n_live
        if isinstance(keep, (float, np.floating)):
            if not 0 < keep <= 1:
                raise ValueError("a share to keep must be above 0 and at most 1; for a number, pass an int")
            keep = int(np.floor(keep * live + 1e-9))
        elif isinstance(keep, bool) or not isinstance(keep, (int, np.integer)) or keep < 0:
            raise ValueError("keep: a share (float) or a number (int ≥ 0) of memories")
        if keep >= live:
            return 0
        mask = self._highest(self._ids.view(), ~self._dead, int(keep))
        self._change_format(self._new_manifest(), mask, R.choose(int(keep), self.d, self.ram_budget), live - int(keep))
        return live - int(keep)

    @_mutating
    def delete(self, ids) -> int:
        """Mark memories deleted (one tombstone file holding every deleted id, one commit). Returns how many of the
        given ids were live. Deleted memories are never returned; `compact` frees their space."""
        ids = np.asarray(ids, np.int64).reshape(-1)
        hit = np.isin(self._ids.view(), ids) & ~self._dead
        if not hit.any():
            return 0
        dead = np.sort(self._ids.view()[self._dead | hit])
        man = self._new_manifest()
        tomb = os.path.join(self.path, "tomb")
        self._ensure_dir(tomb)
        fname = f"tomb_g{man['generation']}.npy"
        data = _npy(dead)
        sha = self.ops.write(os.path.join(tomb, fname), data)
        self.ops.fsync_dir(tomb)
        man["tombstones"] = {"file": fname, "sha256": sha, "bytes": len(data), "n": int(len(dead))}
        self._commit(man)
        self._dead = self._dead | hit
        self._version += 1
        self._collect_garbage()
        return int(hit.sum())

    @_mutating
    def compact(self) -> int:
        """Rewrite the segments that hold deleted memories without them (one commit; order kept). Returns how many
        memories were removed."""
        if not self._dead.any():
            return 0
        removed = int(self._dead.sum())
        man = self._new_manifest()
        self._change_format(man, ~self._dead, {k: man[k] for k in ("mode", "bits", "recheck")}, 0)
        return removed

    # ---------------------------------------------------------------- loading and checking
    def _reload(self):
        for fd in self._copies:
            os.close(fd)
        self._reset_memory()
        self._load("none")

    def _load(self, verify: str):
        man, d = self.man, self.d
        tq = man["mode"] == "tq"
        need = {"ids", "repo", "norms", "copy"} | ({"planes"} if tq else set())
        for seg in man["segments"]:
            sd = self._seg_dir(seg["name"])
            if not need <= set(seg["files"]):
                raise ChecksumError(f"{seg['name']}: files {sorted(need - set(seg['files']))} missing from the manifest")
            for key, fname in seg["files"].items():
                p = os.path.join(sd, fname)
                if not os.path.exists(p) or os.path.getsize(p) != seg["bytes"][key]:
                    raise ChecksumError(f"{seg['name']}/{fname}: missing or the wrong size")
            check = (sorted((need | {"task"} & set(seg["files"])) - {"copy"}) if verify == "quick" else list(seg["files"]) if verify == "full" else [])
            for key in check:
                if _sha256_file(os.path.join(sd, seg["files"][key])) != seg["sha256"][key]:
                    raise ChecksumError(f"{seg['name']}/{seg['files'][key]}: checksum differs")
            ids, repo = _load_npy(os.path.join(sd, seg["files"]["ids"])), _load_npy(os.path.join(sd, seg["files"]["repo"]))
            norms = _load_npy(os.path.join(sd, seg["files"]["norms"]))
            n = seg["n"]
            if not (ids.shape == (n,) and repo.shape == (n,) and norms.shape == (n,)
                    and seg["bytes"]["copy"] == n * d * 2 and (n == 0 or int(repo.max()) < len(man["repos"]))):
                raise ChecksumError(f"{seg['name']}: contents do not match the manifest")
            self._seg_start.append(self.n)
            self._ids.append(ids.astype(np.int64))
            self._repo.append(repo.astype(np.int32))
            self._norms.append(norms.astype(np.float32))
            self._copies.append(os.open(os.path.join(sd, seg["files"]["copy"]), os.O_RDONLY))
            self._tasks.append(self._map_tasks(seg))
            if tq:
                p = _load_npy(os.path.join(sd, seg["files"]["planes"]))
                if p.shape != (man["bits"], d // 32, n) or p.dtype != np.int32:
                    raise ChecksumError(f"{seg['name']}: codes do not match the manifest")
                if self._planes is None:
                    self._planes = _Codes(man["bits"], d // 32, self.layout)
                self._planes.append(p)
            elif man["mode"] == "fp16":
                self._f16_rows.append(self._read_copy(seg))
        if len(np.unique(self._ids.view())) != self.n:
            raise ChecksumError("duplicate memory ids")
        self._dead = np.zeros(self.n, bool)
        t = man.get("tombstones")
        if t:
            p = os.path.join(self.path, "tomb", t["file"])
            if not os.path.exists(p) or os.path.getsize(p) != t["bytes"] or (
                    verify != "none" and _sha256_file(p) != t["sha256"]):
                raise ChecksumError(f"tombstones {t['file']}: missing, the wrong size or checksum differs")
            self._dead = np.isin(self._ids.view(), _load_npy(p))
        self._version += 1

    def _map_tasks(self, seg: dict):
        """A segment's task hashes, left on disk (memory-mapped); None if it was added without task labels."""
        if "task" not in seg["files"]:
            return None
        t = np.load(os.path.join(self._seg_dir(seg["name"]), seg["files"]["task"]), mmap_mode="r", allow_pickle=False)
        if t.shape != (seg["n"],) or t.dtype != np.int64:
            raise ChecksumError(f"{seg['name']}: task hashes do not match the manifest")
        return t

    def verify(self, full: bool = True):
        """Check listed files against their checksums (every file with full=True; raises ChecksumError)."""
        for seg in self.man["segments"]:
            sd = self._seg_dir(seg["name"])
            for key, fname in seg["files"].items():
                if (full or key not in ("copy", "meta")) and _sha256_file(os.path.join(sd, fname)) != seg["sha256"][key]:
                    raise ChecksumError(f"{seg['name']}/{fname}: checksum differs")
        t = self.man.get("tombstones")
        if t and _sha256_file(os.path.join(self.path, "tomb", t["file"])) != t["sha256"]:
            raise ChecksumError("tombstones: checksum differs")

    def _collect_garbage(self):
        """Remove what the manifest does not list: unfinished writes and replaced files. Writers only."""
        if self._readonly:
            return
        keep = {s["name"]: set(s["files"].values()) for s in self.man["segments"]}
        try:
            shutil.rmtree(os.path.join(self.path, "tmp"), ignore_errors=True)
            root = os.path.join(self.path, "segments")
            for name in (os.listdir(root) if os.path.isdir(root) else []):
                p = os.path.join(root, name)
                if name not in keep:
                    shutil.rmtree(p, ignore_errors=True)
                    continue
                for f in os.listdir(p):
                    if f not in keep[name]:
                        os.remove(os.path.join(p, f))
            tomb, t = os.path.join(self.path, "tomb"), self.man.get("tombstones")
            for f in (os.listdir(tomb) if os.path.isdir(tomb) else []):
                if not t or f != t["file"]:
                    os.remove(os.path.join(tomb, f))
            mt = os.path.join(self.path, MANIFEST + ".tmp")
            if os.path.exists(mt):
                os.remove(mt)
        except OSError:
            pass

    # ---------------------------------------------------------------- reading
    def _read_rows(self, rows: np.ndarray) -> np.ndarray:
        """float16 copy rows (any order), read with os.pread from each segment's file."""
        flat = np.asarray(rows, np.int64).reshape(-1)
        out = np.empty((len(flat), self.d), np.float16)
        starts = np.asarray(self._seg_start + [self.n], np.int64)
        seg = np.searchsorted(starts, flat, side="right") - 1
        rb = 2 * self.d
        for j in np.argsort(flat, kind="stable"):
            s = seg[j]
            out[j] = np.frombuffer(os.pread(self._copies[s], rb, int(flat[j] - starts[s]) * rb), np.float16)
        return out.reshape(*np.shape(rows), self.d)

    def _read_tasks(self, rows: np.ndarray) -> np.ndarray:
        """Task hashes of rows (0: no task), from the memory-mapped files."""
        flat = np.asarray(rows, np.int64).reshape(-1)
        starts = np.asarray(self._seg_start, np.int64)
        seg, out = np.searchsorted(starts, flat, side="right") - 1, np.zeros(len(flat), np.int64)
        for s in np.unique(seg):
            if self._tasks[s] is not None:
                at = np.flatnonzero(seg == s)
                out[at] = self._tasks[s][flat[at] - starts[s]]
        return out.reshape(np.shape(rows))

    def _pos(self, ids) -> np.ndarray:
        """Rows of live memories by id (−1: unknown or deleted)."""
        if self._id_pos is None:
            a = self._ids.view()
            o = np.argsort(a, kind="stable")
            self._id_pos = (a[o], o)
        srt, o = self._id_pos
        ids = np.asarray(ids, np.int64).reshape(-1)
        i = np.minimum(np.searchsorted(srt, ids), max(len(srt) - 1, 0))
        found = (len(srt) > 0) & (srt[i] == ids) if len(srt) else np.zeros(len(ids), bool)
        rows = np.where(found, o[i] if len(srt) else -1, -1)
        rows[(rows >= 0) & self._dead[np.maximum(rows, 0)]] = -1
        return rows

    def get_vectors(self, ids) -> np.ndarray:
        """float16 vectors of live memories by id (KeyError for an unknown or deleted id)."""
        rows = self._pos(ids)
        if (rows < 0).any():
            raise KeyError(f"unknown or deleted ids: {np.asarray(ids).reshape(-1)[rows < 0][:5].tolist()}")
        return self._read_rows(rows)

    def get(self, ids) -> list:
        """Metadata of memories by id: a dict with "repo" (and what `add` was given), or None for an unknown or
        deleted id."""
        rows = self._pos(ids)
        starts = np.asarray(self._seg_start, np.int64)
        cache, out = {}, []
        for r in rows:
            if r < 0:
                out.append(None)
                continue
            s = int(np.searchsorted(starts, r, side="right") - 1)
            seg = self.man["segments"][s]
            item = {}
            if "meta" in seg["files"]:
                if s not in cache:
                    with open(os.path.join(self._seg_dir(seg["name"]), seg["files"]["meta"]), "rb") as f:
                        cache[s] = f.read().splitlines()
                item = json.loads(cache[s][r - starts[s]])
            item["repo"] = self.man["repos"][int(self._repo.view()[r])]
            out.append(item)
        return out

    def repo_rows(self, repo: str) -> np.ndarray:
        """Rows of a repository's memories (deleted ones included), ascending."""
        if repo not in self._repo_rows:
            try:
                code = self.man["repos"].index(repo)
                self._repo_rows[repo] = np.flatnonzero(self._repo.view() == code).astype(np.int64)
            except ValueError:
                self._repo_rows[repo] = np.zeros(0, np.int64)
        return self._repo_rows[repo]

    # ---------------------------------------------------------------- device copies
    def _device_codes(self, dev):
        import torch

        from turboquant import fastsearch as FS

        if self._dev.get("device") != dev or "planes" not in self._dev:
            p = _Growable((self.bits, self.d // 32), torch.int32, dev)
            p.append(torch.as_tensor(self._planes.view(), device=dev))
            nr = _Growable((), torch.float32, dev)
            nr.append(torch.as_tensor(self._norms.view(), device=dev))
            self._dev = {"device": dev, "planes": p, "norms": nr}
        q = self._quantizer(self.bits)
        return FS.PlaneCodes(self._dev["planes"].view(), self._dev["norms"].view(),
                             q.centroids.to(dev, torch.float32).contiguous(), q.Pi.to(dev, torch.float32).contiguous(),
                             self.d, self.bits)

    def _device_rows(self, rows: np.ndarray, dev, key):
        import torch

        k = ("rows", key, self._version, str(dev))
        if self._dev.get("rows_key") != k:
            self._dev["rows_key"], self._dev["rows_t"] = k, torch.as_tensor(rows, device=dev)
        return self._dev["rows_t"]

    def _f16_all(self) -> np.ndarray:
        if len(self._f16_rows) != 1:
            self._f16_rows = [np.concatenate(self._f16_rows) if self._f16_rows else np.zeros((0, self.d), np.float16)]
        return self._f16_rows[0]

    # ---------------------------------------------------------------- searching
    def search(self, queries, k: int = 5, repo: str | None = None, device=None, recheck: int | None = None,
               engine: str | None = None, distinct: bool = False) -> SearchResult:
        """Top-k memories for each question (m, d): the whole store, or one repository. TurboQuant scores → top k(b),
        ties to the lower row → float64 re-check against the float16 copy → top k. fp16 mode: exact float32 scores,
        the top k re-scored in float64. device: "cuda" or "cpu" (default: the store's). recheck: override k(b) (0:
        TurboQuant's own order and scores). engine: "fastsearch" (B1's kernels on `device`; the default on a GPU;
        `gpu_config` passes block sizes or a backend), "c" (the C kernel; the default on a CPU) or "torch"
        (PyTorch on the CPU; used when no C compiler is available). distinct: at most one memory per task (`add(tasks=)`;
        one without a task always counts as its own). More memories are then re-checked, `rule.DISTINCT_DEPTH` or
        `recheck` at first and twice as many while fewer than k tasks are found."""
        import torch

        if self._closed:
            raise StoreError("the store is closed")
        q = np.ascontiguousarray(np.atleast_2d(np.asarray(queries, np.float32)))
        if q.shape[1] != self.d:
            raise ValueError(f"expected questions of dimension {self.d}")
        m = q.shape[0]
        dev = torch.device(device) if device is not None else self.device
        out_ids, out_rows = np.full((m, k), -1, np.int64), np.full((m, k), -1, np.int64)
        out_s = np.full((m, k), -np.inf)
        rows, key = None, None
        if repo is not None:
            rows = self.repo_rows(repo)
            rows, key = rows[~self._dead[rows]], ("repo", repo)
        elif self._dead.any():
            if getattr(self, "_live", (None,))[0] != self._version:
                self._live = (self._version, np.flatnonzero(~self._dead).astype(np.int64))
            rows, key = self._live[1], ("live",)
        pool = self.n if rows is None else len(rows)
        if pool == 0 or self.mode is None or k <= 0 or m == 0:
            return SearchResult(out_ids, out_s, out_rows)
        if self.mode == "fp16":
            kb = k if recheck is None else int(recheck)
        else:
            kb = self.recheck_depth if recheck is None else int(recheck)
        if distinct:
            kb = R.DISTINCT_DEPTH[self.bits] if recheck is None else kb
            if kb <= 0:
                raise ValueError("distinct needs a re-check: recheck must be above 0")
        depth = min(pool, max(kb, k))
        if engine is None:
            engine = "fastsearch" if dev.type == "cuda" else "c"
        if engine not in ("fastsearch", "c", "torch"):
            raise ValueError("engine: fastsearch, c or torch")
        if self.mode == "fp16":
            X = self._f16_all()
            if dev.type == "cuda":
                if self._dev.get("f16_key") != (self._version, str(dev)):
                    self._dev.update(f16_key=(self._version, str(dev)), f16=torch.as_tensor(X, device=dev))
                Xd = self._dev["f16"]
                if rows is not None:
                    Xd = Xd[self._device_rows(rows, dev, key)]
                s = torch.as_tensor(q, device=dev) @ Xd.float().T
            else:
                s = torch.from_numpy(q @ (X if rows is None else X[rows]).astype(np.float32).T)
        elif engine == "fastsearch":
            from turboquant import fastsearch as FS

            s = FS.scores(self._device_codes(dev), torch.as_tensor(q, device=dev), **self.gpu_config)
            if rows is not None:
                s = s[:, self._device_rows(rows, dev, key)]
        else:
            from turboquant import cpu_search as CS
            from turboquant import fastsearch as FS

            PiT, cent = self._cpu_quant(self.bits)
            qrot = CS.rotate(q, PiT)                       # not q @ PiT: BLAS threads would then hold cores (B2b)
            if engine == "c" and CS.available():
                s = torch.from_numpy(CS.scores(self._planes.raw(), self._norms.view(), cent, qrot, self.bits,
                                               rows=rows, threads=self.threads, layout=self.layout))
            else:
                codes = FS.PlaneCodes(torch.from_numpy(np.ascontiguousarray(self._planes.view())),
                                      torch.from_numpy(np.ascontiguousarray(self._norms.view())),
                                      torch.from_numpy(cent), torch.from_numpy(np.ascontiguousarray(PiT.T)),
                                      self.d, self.bits)
                s = FS.scores(codes, qrot=torch.from_numpy(qrot), backend="torch")
                if rows is not None:
                    s = s[:, torch.from_numpy(rows)]
        if distinct:
            found = self._distinct(s, rows, q, k, depth)
            for j, (r, e) in enumerate(found):
                out_rows[j, :len(r)], out_s[j, :len(r)], out_ids[j, :len(r)] = r, e, self._ids.view()[r]
            return SearchResult(out_ids, out_s, out_rows)
        c, vals = self._shortlist(s, rows, depth)
        if kb > 0:
            top, sc = self._recheck(c, q)
            top, sc = top[:, :k], sc[:, :k]
        else:
            top, sc = c[:, :k], vals[:, :k].astype(np.float64)
        kk = top.shape[1]
        out_rows[:, :kk], out_s[:, :kk], out_ids[:, :kk] = top, sc, self._ids.view()[top]
        return SearchResult(out_ids, out_s, out_rows)

    @staticmethod
    def _shortlist(s, rows, depth: int) -> tuple:
        """Rows (m, depth) with the highest scores s (m, pool), ties to the lower row (as A5), and those scores."""
        import torch

        vals, idx = torch.topk(s, min(s.shape[1], depth + TIE_MARGIN), dim=1)
        vals, idx = vals.cpu().numpy(), idx.cpu().numpy().astype(np.int64)
        cand = idx if rows is None else rows[idx]
        o = np.lexsort((cand, -vals), axis=1)[:, :depth]
        return np.take_along_axis(cand, o, axis=1), np.take_along_axis(vals, o, axis=1)

    def _recheck(self, c: np.ndarray, q: np.ndarray) -> tuple:
        """Candidates (m, depth) in the order of their exact float64 scores against the float16 copy, and those."""
        from turboquant import cpu_search as CS

        if CS.available():
            starts = np.asarray(self._seg_start, np.int64)
            seg = np.searchsorted(starts, c, side="right") - 1
            ex = CS.rescore(np.asarray(self._copies, np.int32)[seg], (c - starts[seg]) * (2 * self.d), q, self.threads)
        else:
            ex = np.einsum("mcd,md->mc", self._read_rows(c).astype(np.float64), q.astype(np.float64))
        o = np.lexsort((c, -ex), axis=1)
        return np.take_along_axis(c, o, axis=1), np.take_along_axis(ex, o, axis=1)

    def _distinct(self, s, rows, q: np.ndarray, k: int, depth: int) -> list:
        """Per question the best k memories of different tasks: (rows, exact scores), fewer if there are no more tasks."""
        out, todo, pool = [None] * len(q), np.arange(len(q)), s.shape[1]
        while True:
            c, _ = self._shortlist(s if len(todo) == len(q) else s[todo.tolist()], rows, depth)
            c, ex = self._recheck(c, q[todo])
            tasks = self._read_tasks(c)
            for i, j in enumerate(todo):
                take, seen = [], set()
                for at, t in enumerate(tasks[i].tolist()):
                    if t and t in seen:
                        continue
                    seen.add(t)
                    take.append(at)
                    if len(take) == k:
                        break
                out[j] = (c[i, take], ex[i, take])
            todo = np.array([j for j in todo if len(out[j][0]) < k], np.int64)
            if not len(todo) or depth == pool:
                return out
            depth = min(pool, 2 * depth)
