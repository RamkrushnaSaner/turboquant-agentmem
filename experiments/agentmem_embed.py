"""AgentMem Phase 1 · A3, part 2 — turning memories and questions into embeddings, on any GPU, resumably.

* Two models (protocol §6): Qwen3-Embedding-0.6B (last-token pooling, left padding, the question gets an instruction)
  and gte-modernbert-base (CLS pooling, no prefixes). Both pinned to one commit; inputs cut at 2,048 tokens;
  embeddings L2-normalised and stored as float16.
* Precision (protocol §6 with the clarification in §12): chosen once per model by comparing with float32 on 2,000
  texts — float16 first (it runs on every CUDA GPU, so a run can continue on another GPU type), bfloat16 on GPUs with
  native bf16 if float16 fails, float32 otherwise. The choice is saved and every shard uses it.
* Batching by a token budget, longest texts first; on out-of-memory the budget is halved (and remembered) and the
  batch retried. A batch with a non-finite row recomputes that row in float32 (counted; a check bounds the share).
* Storage: shards of 4,096 texts (float16 .npy, written atomically) plus a manifest line each; a restart skips every
  shard already saved. The store's fingerprint (recipe + texts) must match, so shards of different recipes never mix.
* Checks: the batched pipeline equals the models' official per-text usage code (float32); the chosen precision agrees
  with float32; every text embedded exactly once; all vectors finite and of unit norm; a later re-embedding of 250
  texts gives the same vectors.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import time
from dataclasses import asdict, dataclass

import numpy as np

from .checkpoint import append_jsonl, read_json, read_jsonl, repair_jsonl, write_json_atomic

ENCODER_VERSION = "a3-enc-1"     # change when anything that alters the vectors changes
MAX_TOKENS = 2048
SHARD = 4096
MAX_BATCH = 256
QUERY_TASK = "Given a bug report for a software repository, retrieve past agent steps that help fix it"

# thresholds, fixed before any embedding exists (protocol §6, §11, §12)
PRECISION_MIN = {"fp16": {"mean": 0.9999, "min": 0.999}, "bf16": {"mean": 0.999, "min": 0.99}}
REFERENCE_MIN = 0.9999           # batched pipeline vs the official per-text code, both float32: minimum cosine
REPEAT_MIN = {"fp32": 0.9999, "fp16": 0.9999, "bf16": 0.999}
NORM_TOL = 1e-3
MAX_FALLBACK_SHARE = 0.001
PRECISION_SAMPLE = {"longest": 100, "memory": 1700, "queries": 200}
REPEAT_SAMPLE = {"memory": 200, "queries": 50}
REFERENCE_SAMPLE = {"memory": 24, "queries": 24}


@dataclass(frozen=True)
class ModelSpec:
    key: str
    repo: str
    revision: str | None
    pooling: str            # "last" (last real token) or "cls" (first token)
    padding_side: str       # "left" or "right"
    dim: int
    query_prefix: str = ""
    doc_prefix: str = ""
    max_tokens: int = MAX_TOKENS

    def __post_init__(self):
        assert self.pooling in ("last", "cls") and self.padding_side in ("left", "right")
        assert not (self.pooling == "cls" and self.padding_side == "left"), "CLS pooling needs right padding"


MODELS = {
    "qwen3-0.6b": ModelSpec("qwen3-0.6b", "Qwen/Qwen3-Embedding-0.6B", "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
                            "last", "left", 1024, query_prefix=f"Instruct: {QUERY_TASK}\nQuery:"),
    "gte-modernbert": ModelSpec("gte-modernbert", "Alibaba-NLP/gte-modernbert-base",
                                "e7f32e3c00f91d699e8c43b53106206bcc72bb22", "cls", "right", 768),
}
ORDER = ("qwen3-0.6b", "gte-modernbert")


def spec_fingerprint(spec: ModelSpec, texts_sha: str, shard: int) -> str:
    blob = json.dumps({"enc": ENCODER_VERSION, "spec": asdict(spec), "texts": texts_sha, "shard": shard}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------------- devices and precision
def dtype_of(precision: str):
    import torch

    return {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[precision]


def device_info() -> dict:
    import torch

    if not torch.cuda.is_available():
        return {"device": "cpu", "name": "cpu", "memory_gb": 0.0, "bf16_native": False, "capability": None}
    p = torch.cuda.get_device_properties(0)
    return {"device": "cuda", "name": p.name, "memory_gb": round(p.total_memory / 1e9, 1),
            "bf16_native": p.major >= 8, "capability": f"{p.major}.{p.minor}"}


def default_budget(dev: dict) -> int:
    """Tokens per batch (texts × longest length). Large enough to keep the GPU busy, far below its memory."""
    if dev["device"] == "cpu":
        return 4096
    return 65536 if dev["memory_gb"] >= 39 else 32768 if dev["memory_gb"] >= 20 else 16384


def candidates(dev: dict) -> list:
    if dev["device"] == "cpu":
        return []
    return ["fp16"] + (["bf16"] if dev["bf16_native"] else [])


def runnable(precision: str, dev: dict) -> bool:
    return precision == "fp32" or (dev["device"] == "cuda" and (precision == "fp16" or dev["bf16_native"]))


def free_memory():
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def is_oom(e: BaseException) -> bool:
    import torch

    return isinstance(e, torch.cuda.OutOfMemoryError) or (isinstance(e, RuntimeError) and "out of memory" in str(e))


# ---------------------------------------------------------------------------------- loading
def load_tokenizer(spec: ModelSpec, cache_dir=None):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(spec.repo, revision=spec.revision, cache_dir=cache_dir,
                                        padding_side=spec.padding_side)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(spec: ModelSpec, precision: str, device: str, cache_dir=None):
    from transformers import AutoModel

    last = None
    for attn in ("sdpa", "eager"):
        kw = dict(revision=spec.revision, cache_dir=cache_dir, attn_implementation=attn)
        try:
            try:
                m = AutoModel.from_pretrained(spec.repo, dtype=dtype_of(precision), **kw)
            except TypeError:                                   # transformers < 4.56 names it torch_dtype
                m = AutoModel.from_pretrained(spec.repo, torch_dtype=dtype_of(precision), **kw)
            return m.eval().to(device)
        except (ValueError, ImportError) as e:                  # attention implementation not supported
            last = e
    raise last


def pool(hidden, mask, how: str):
    """CLS: the first position. last: the last real token of each row (any padding side)."""
    import torch

    if how == "cls":
        return hidden[:, 0]
    L = mask.shape[1]
    last = (L - 1) - torch.flip(mask, dims=[1]).argmax(dim=1)
    return hidden[torch.arange(hidden.shape[0], device=hidden.device), last]


def take_batch(lens: list, start: int, budget: int, max_batch: int = MAX_BATCH) -> int:
    """How many items from `start` (lengths sorted longest first) fit: count × longest ≤ budget (at least one)."""
    longest = lens[start]
    k = max(1, min(max_batch, budget // max(1, longest)))
    return min(k, len(lens) - start)


# ---------------------------------------------------------------------------------- the encoder
class HFEncoder:
    """Texts → float32 L2-normalised vectors (numpy), batched by tokens, longest first."""

    def __init__(self, spec: ModelSpec, device: str = "cpu", precision: str = "fp32", budget: int = 4096,
                 cache_dir=None, log=print, tok=None, model=None):
        self.spec, self.device, self.precision, self.budget, self.cache_dir, self.log = (
            spec, device, precision, int(budget), cache_dir, log)
        self.tok = tok or load_tokenizer(spec, cache_dir)
        self.model = model or load_model(spec, precision, device, cache_dir)
        self.pad_id = self.tok.pad_token_id
        self.fp32 = None
        self.stats = {"texts": 0, "tokens": 0, "truncated": 0, "fallback_rows": 0, "oom_events": 0}

    def close(self):
        self.model = self.fp32 = None
        free_memory()

    def tokenize(self, texts: list) -> list:
        return self.tok(list(texts), truncation=True, max_length=self.spec.max_tokens,
                        add_special_tokens=True)["input_ids"]

    def appends_eos(self) -> bool:
        ids = self.tok(["hello"], add_special_tokens=True)["input_ids"][0]
        return bool(ids) and ids[-1] in {self.tok.eos_token_id, self.tok.pad_token_id} - {None}

    def _forward(self, model, seqs: list):
        import torch

        n, L = len(seqs), max(len(s) for s in seqs)
        ids = torch.full((n, L), self.pad_id, dtype=torch.long)
        mask = torch.zeros((n, L), dtype=torch.long)
        for i, s in enumerate(seqs):
            if self.spec.padding_side == "left":
                ids[i, L - len(s):] = torch.tensor(s)
                mask[i, L - len(s):] = 1
            else:
                ids[i, :len(s)] = torch.tensor(s)
                mask[i, :len(s)] = 1
        ids, mask = ids.to(self.device), mask.to(self.device)
        kw = {"use_cache": False} if self.spec.pooling == "last" else {}
        with torch.inference_mode():
            h = model(input_ids=ids, attention_mask=mask, **kw).last_hidden_state
            v = pool(h, mask, self.spec.pooling).float()
            return torch.nn.functional.normalize(v, dim=-1)

    def _fallback(self, seqs: list):
        """Rows that came out non-finite, recomputed in float32 (model loaded on first need)."""
        if self.fp32 is None:
            self.log(f"  {self.spec.key}: non-finite output in {self.precision} — recomputing those rows in float32")
            self.fp32 = load_model(self.spec, "fp32", self.device, self.cache_dir)
        return self._forward(self.fp32, seqs)

    def encode(self, texts: list, prefix: str = "") -> np.ndarray:
        seqs = self.tokenize([prefix + t for t in texts])
        n = len(seqs)
        order = sorted(range(n), key=lambda i: (-len(seqs[i]), i))
        lens = [len(seqs[i]) for i in order]
        out = np.zeros((n, self.spec.dim), dtype=np.float32)
        i = 0
        while i < n:
            k = take_batch(lens, i, self.budget)
            idx = order[i:i + k]
            oom = False
            try:
                v = self._forward(self.model, [seqs[j] for j in idx])
            except Exception as e:                               # noqa: BLE001 — only out-of-memory is handled
                if not is_oom(e) or k == 1:
                    raise
                oom = True
            if oom:                                              # outside the except block: its frames are gone
                free_memory()
                self.budget = max(1, self.budget // 2)
                self.stats["oom_events"] += 1
                self.log(f"  {self.spec.key}: out of memory with {k} texts × {lens[i]} tokens — token budget "
                         f"halved to {self.budget}")
                continue
            arr = v.cpu().numpy()
            bad = np.flatnonzero(~np.isfinite(arr).all(axis=1)).tolist()
            if bad:
                arr[bad] = self._fallback([seqs[idx[b]] for b in bad]).cpu().numpy()
                self.stats["fallback_rows"] += len(bad)
            out[idx] = arr
            i += k
        self.stats["texts"] += n
        self.stats["tokens"] += sum(lens)
        self.stats["truncated"] += sum(1 for x in lens if x >= self.spec.max_tokens)
        return out


def reference_embed(spec: ModelSpec, tok, model, texts: list, device: str, prefix: str = "") -> np.ndarray:
    """The models' own usage code (model cards), one text at a time, float32 — the reference for our pipeline.
    Qwen3-Embedding: tokenizer(padding=True, truncation=True, max_length), last_token_pool, F.normalize.
    gte-modernbert: tokenizer(…), last_hidden_state[:, 0], F.normalize."""
    import torch
    import torch.nn.functional as F

    out = []
    with torch.inference_mode():
        for t in texts:
            bd = tok([prefix + t], padding=True, truncation=True, max_length=spec.max_tokens, return_tensors="pt")
            bd = {k: v.to(device) for k, v in bd.items() if k in ("input_ids", "attention_mask")}
            hs = model(**bd).last_hidden_state
            if spec.pooling == "last":
                am = bd["attention_mask"]
                if am[:, -1].sum() == am.shape[0]:
                    e = hs[:, -1]
                else:
                    e = hs[torch.arange(hs.shape[0], device=hs.device), am.sum(dim=1) - 1]
            else:
                e = hs[:, 0]
            out.append(F.normalize(e.float(), p=2, dim=1).cpu().numpy()[0])
    return np.stack(out)


# ---------------------------------------------------------------------------------- agreement
def agreement(a: np.ndarray, b: np.ndarray) -> dict:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    finite = bool(np.isfinite(a).all() and np.isfinite(b).all())
    if not finite:
        return {"n": len(a), "finite": False, "mean": float("nan"), "min": float("nan")}
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return {"n": len(a), "finite": True, "mean": float(cos.mean()), "min": float(cos.min()),
            "p01": float(np.quantile(cos, 0.01))}


def choose_precision(encode_fn, dev: dict, texts: list, log=print) -> dict:
    """encode_fn(precision, texts) → vectors. Tries float16, then bfloat16 (native GPUs), against float32."""
    cands = candidates(dev)
    if not cands:
        return {"precision": "fp32", "reason": "no GPU: float32", "tried": {}}
    t = time.time()
    ref = encode_fn("fp32", texts)
    tried = {}
    for p in cands:
        ag = agreement(ref, encode_fn(p, texts))
        th = PRECISION_MIN[p]
        ag["pass"] = bool(ag["finite"] and ag["mean"] >= th["mean"] and ag["min"] >= th["min"])
        tried[p] = ag
        log(f"  {p} vs float32 on {len(texts)} texts: mean cosine {ag['mean']:.6f}, minimum {ag['min']:.6f}, "
            f"finite {ag['finite']} → {'PASS' if ag['pass'] else 'fail'} (needs ≥ {th['mean']} / ≥ {th['min']})")
        if ag["pass"]:
            return {"precision": p, "reason": f"{p} agrees with float32", "tried": tried,
                    "seconds": round(time.time() - t, 1)}
    return {"precision": "fp32", "reason": "lower precisions disagree with float32", "tried": tried,
            "seconds": round(time.time() - t, 1)}


# ---------------------------------------------------------------------------------- the shard store
class ShardStore:
    """Rows plan[k·S:(k+1)·S] of a text list → shard k (float16 array) + one manifest line. A store whose saved
    fingerprint differs (other recipe or other texts) is moved aside, never mixed."""

    def __init__(self, d: str, n: int, dim: int, shard: int, fingerprint: str, log=print):
        self.d, self.n, self.dim, self.S, self.fp, self.log = d, n, dim, shard, fingerprint, log
        self.state_path = os.path.join(d, "state.json")
        st = read_json(self.state_path, None)
        if st is not None and st.get("fingerprint") != fingerprint:
            aside = f"{d}.stale-{time.strftime('%Y%m%d-%H%M%S')}"
            os.replace(d, aside)
            log(f"  {d}: saved shards are from another recipe or other texts — moved to {aside}, starting afresh")
            st = None
        os.makedirs(os.path.join(d, "shards"), exist_ok=True)
        if st is None:
            st = {"fingerprint": fingerprint, "n": n, "dim": dim, "shard": shard, "created": time.strftime("%Y-%m-%d %H:%M")}
            write_json_atomic(self.state_path, st, indent=1)
        self.state = st
        self.manifest = os.path.join(d, "manifest.jsonl")
        repair_jsonl(self.manifest)                             # a line cut by a disconnect must not glue to the next

    @property
    def n_shards(self) -> int:
        return math.ceil(self.n / self.S)

    def rows(self, k: int, plan: np.ndarray) -> np.ndarray:
        return plan[k * self.S:(k + 1) * self.S]

    def path(self, k: int) -> str:
        return os.path.join(self.d, "shards", f"s{k:05d}.npy")

    def _header_ok(self, k: int) -> bool:
        p = self.path(k)
        want = (min(self.S, self.n - k * self.S), self.dim)
        try:
            with open(p, "rb") as f:
                ver = np.lib.format.read_magic(f)
                read = np.lib.format.read_array_header_1_0 if ver == (1, 0) else np.lib.format.read_array_header_2_0
                shape, fortran, dtype = read(f)
                size = os.fstat(f.fileno()).st_size
                return tuple(shape) == want and dtype == np.float16 and size >= f.tell() + 2 * want[0] * want[1]
        except (OSError, ValueError):
            return False

    def done(self) -> dict:
        """Shards with a manifest line (the latest one counts) and a readable file of the right shape."""
        rows, _ = read_jsonl(self.manifest, keep=lambda r: r.get("fingerprint") == self.fp and "shard" in r)
        last = {}
        for r in rows:
            last[r["shard"]] = r
        return {k: r for k, r in last.items() if self._header_ok(k)}

    def write(self, k: int, vecs: np.ndarray, info: dict) -> None:
        arr = np.ascontiguousarray(vecs, dtype=np.float16)
        tmp = self.path(k) + ".tmp"
        with open(tmp, "wb") as f:
            np.save(f, arr)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path(k))
        append_jsonl(self.manifest, {"shard": k, "fingerprint": self.fp, "rows": int(arr.shape[0]),
                                     "sha": hashlib.sha256(arr.tobytes()).hexdigest()[:16], **info})

    def load(self, plan: np.ndarray, verify: bool = True) -> np.ndarray:
        """All shards → (n, dim) float16 in row order. Raises if a shard is missing or (verify) altered."""
        done = self.done()
        missing = [k for k in range(self.n_shards) if k not in done]
        if missing:
            raise FileNotFoundError(f"{self.d}: {len(missing)} shards missing (first {missing[:5]})")
        out = np.empty((self.n, self.dim), dtype=np.float16)
        for k in range(self.n_shards):
            a = np.load(self.path(k))
            if verify and hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16] != done[k]["sha"]:
                raise ValueError(f"{self.path(k)}: content differs from its manifest line")
            out[self.rows(k, plan)] = a
        return out


def order_by_length(chars) -> np.ndarray:
    """Longest first (ties by row): problems with long inputs (memory) show up in the first minutes."""
    chars = np.asarray(chars)
    return np.lexsort((np.arange(len(chars)), -chars)).astype(np.int64)


def embed_store(store: ShardStore, texts: list, plan: np.ndarray, make_encoder, prefix: str = "", log=print,
                label: str = "", chars=None) -> dict:
    """Embed every shard not saved yet. make_encoder() is called only if work remains. Returns timing stats."""
    done = store.done()
    todo = [k for k in range(store.n_shards) if k not in done]
    chars = np.asarray(chars if chars is not None else [len(t) for t in texts], dtype=np.int64)
    total = int(chars.sum())
    done_chars = int(sum(chars[store.rows(k, plan)].sum() for k in done))
    if not todo:
        log(f"  {label}: all {store.n_shards} shards saved earlier (kept)")
        return {"shards_new": 0}
    log(f"  {label}: {len(done)} / {store.n_shards} shards saved earlier, {len(todo)} to do")
    enc = make_encoder()
    t0, c0 = time.time(), done_chars
    try:
        for j, k in enumerate(todo, 1):
            rows = store.rows(k, plan)
            t = time.time()
            s0 = dict(enc.stats)
            v = enc.encode([texts[r] for r in rows], prefix)
            st = {key: enc.stats[key] - s0.get(key, 0) for key in enc.stats}
            store.write(k, v, {"seconds": round(time.time() - t, 2), "chars": int(chars[rows].sum()),
                               "precision": enc.precision, "budget": enc.budget, **st,
                               "when": time.strftime("%Y-%m-%d %H:%M:%S")})
            done_chars += int(chars[rows].sum())
            rate = (done_chars - c0) / max(1e-9, time.time() - t0)
            eta = (total - done_chars) / max(rate, 1e-9)
            if j == 1 or j % 5 == 0 or j == len(todo):
                log(f"  {label}: shard {k + 1}/{store.n_shards} saved · {100 * done_chars / total:5.1f} % of the text · "
                    f"{rate / 1e3:,.0f}k chars/s · about {eta / 3600:.1f} h left")
    finally:
        stats = dict(enc.stats)
        budget = enc.budget
        enc.close()
    return {"shards_new": len(todo), "seconds": round(time.time() - t0, 1), "budget_end": budget, **stats}


def manifest_totals(store: ShardStore) -> dict:
    rows = list(store.done().values())
    keys = ("rows", "seconds", "chars", "tokens", "truncated", "fallback_rows", "oom_events")
    out = {k: float(sum(r.get(k, 0) for r in rows)) for k in keys}
    out["precisions"] = sorted({r.get("precision") for r in rows})
    return out


def norms_and_offset(x: np.ndarray, chunk: int = 65536) -> dict:
    """Norms (min / max deviation from 1), finiteness, and ρ = ‖mean‖² — the offset share of SPEC D5 for unit
    vectors (the share of the average squared norm that a common offset explains)."""
    dev, finite, s = 0.0, True, np.zeros(x.shape[1], dtype=np.float64)
    for i in range(0, len(x), chunk):
        a = x[i:i + chunk].astype(np.float32)
        finite &= bool(np.isfinite(a).all())
        if not finite:
            break
        n = np.linalg.norm(a, axis=1)
        dev = max(dev, float(np.abs(n - 1).max()))
        s += a.sum(0, dtype=np.float64)
    m = s / max(1, len(x))
    return {"finite": finite, "max_norm_deviation": dev, "rho": float(m @ m)}
