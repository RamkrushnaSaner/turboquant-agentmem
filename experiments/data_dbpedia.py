"""DBpedia OpenAI3 embeddings for the paper's §4.1 / §4.4 experiments (ASSUMPTIONS A16).

Paper: "DBpedia Entities, OpenAI3 embeddings, d = 1536; 100,000 randomly sampled training vectors
and 1,000 query vectors". Source used here: Hugging Face `Qdrant/dbpedia-entities-openai3-text-
embedding-3-large-{1536,3072}-1M` (1,000,000 rows, 26 Parquet shards, float64 embeddings, MIT).

Uniform random sample without loading 1M rows at once: every row gets an i.i.d. Uniform(0,1) key
from a seeded generator (one stream per shard), and the rows with the n_db + n_q smallest keys are
kept — a uniform random subset, computed by streaming the shards with a running top-k. Sorted by
key, the first n_q become the queries and the rest the database, so the two sets are disjoint and
the split is itself uniformly random. Embeddings are converted float64 → float32 (the data path's
precision, A10). The sample is cached (arrays + SHA-256 checksums + the dataset revision) so the
~9.6 GB download happens once.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import dataclass

import numpy as np

from turboquant.seeding import derive_seed

__all__ = ["DBpediaSample", "REPOS", "sample_from_shards", "load_or_prepare", "synthetic_sample", "sha256"]

REPOS = {
    1536: ("Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M", "text-embedding-3-large-1536-embedding"),
    3072: ("Qdrant/dbpedia-entities-openai3-text-embedding-3-large-3072-1M", "text-embedding-3-large-3072-embedding"),
}


@dataclass
class DBpediaSample:
    db: np.ndarray          # (n_db, d) float32
    queries: np.ndarray     # (n_q, d)  float32
    db_ids: np.ndarray      # (n_db,) str
    q_ids: np.ndarray       # (n_q,)  str
    meta: dict


def sha256(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def _read_shard(path: str, column: str, d: int):
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=["_id", column])
    col = table.column(column).combine_chunks()
    if col.null_count:
        raise ValueError(f"{path}: {col.null_count} missing embeddings")
    lengths = pc.list_value_length(col).to_numpy(zero_copy_only=False)
    if not np.all(lengths == d):
        raise ValueError(f"{path}: embeddings are not all of length {d}")
    flat = col.flatten()
    if flat.null_count:
        raise ValueError(f"{path}: missing values inside embeddings")
    emb = flat.to_numpy(zero_copy_only=False).astype(np.float32).reshape(-1, d)
    ids = np.asarray(table.column("_id").to_pylist(), dtype=object)
    return emb, ids


def sample_from_shards(shard_paths, column: str, d: int, n_db: int, n_q: int, seed: int,
                       delete_after_read: bool = False, log=print, n_shards: int | None = None) -> DBpediaSample:
    """Uniform random (n_db + n_q)-row sample across shards, streamed with a running top-k on keys.

    shard_paths may be a list or any iterable (e.g. a generator that downloads shard i only when
    asked); the i-th shard always uses key stream i, so the result does not depend on how it is fed.
    """
    k = n_db + n_q
    if n_shards is None and hasattr(shard_paths, "__len__"):
        n_shards = len(shard_paths)
    keys = np.empty(0)
    emb = np.empty((0, d), dtype=np.float32)
    ids = np.empty(0, dtype=object)
    total = 0
    for i, path in enumerate(shard_paths):
        e, s_ids = _read_shard(path, column, d)
        rng = np.random.default_rng(derive_seed(seed, "dbpedia", "keys", i))
        s_keys = rng.random(e.shape[0])
        total += e.shape[0]
        keys = np.concatenate([keys, s_keys])
        emb = np.concatenate([emb, e])
        ids = np.concatenate([ids, s_ids])
        if keys.size > k:
            keep = np.argpartition(keys, k - 1)[:k]
            keys, emb, ids = keys[keep], emb[keep], ids[keep]
        if delete_after_read:
            os.remove(path)
        log(f"  shard {i + 1}/{n_shards or '?'}: {e.shape[0]} rows (total {total})")
    if keys.size < k:
        raise ValueError(f"only {keys.size} rows available, need {k}")
    order = np.argsort(keys, kind="stable")
    emb, ids = emb[order], ids[order]
    q, db = emb[:n_q], emb[n_q:]
    meta = {"rows_seen": total, "n_db": n_db, "n_q": n_q, "d": d, "seed": seed, "column": column,
            "db_sha256": sha256(db), "queries_sha256": sha256(q)}
    return DBpediaSample(db=np.ascontiguousarray(db), queries=np.ascontiguousarray(q),
                         db_ids=ids[n_q:].astype(str), q_ids=ids[:n_q].astype(str), meta=meta)


def _cache_name(d, n_db, n_q, seed):
    return f"dbpedia_openai3_large_{d}_db{n_db}_q{n_q}_seed{seed}"


def save_sample(sample: DBpediaSample, cache_dir: str) -> str:
    os.makedirs(cache_dir, exist_ok=True)
    name = _cache_name(sample.meta["d"], sample.meta["n_db"], sample.meta["n_q"], sample.meta["seed"])
    base = os.path.join(cache_dir, name)
    np.save(base + "_db.npy", sample.db)
    np.save(base + "_queries.npy", sample.queries)
    np.save(base + "_db_ids.npy", sample.db_ids)
    np.save(base + "_q_ids.npy", sample.q_ids)
    with open(base + "_meta.json", "w") as f:
        json.dump(sample.meta, f, indent=2)
    return base


def load_cached(cache_dir: str, d: int, n_db: int, n_q: int, seed: int) -> DBpediaSample | None:
    base = os.path.join(cache_dir, _cache_name(d, n_db, n_q, seed))
    if not os.path.exists(base + "_meta.json"):
        return None
    with open(base + "_meta.json") as f:
        meta = json.load(f)
    db = np.load(base + "_db.npy")
    q = np.load(base + "_queries.npy")
    if sha256(db) != meta["db_sha256"] or sha256(q) != meta["queries_sha256"]:
        raise ValueError(f"cached DBpedia sample at {base} fails its checksum — delete it and re-download")
    return DBpediaSample(db=db, queries=q, db_ids=np.load(base + "_db_ids.npy", allow_pickle=False),
                         q_ids=np.load(base + "_q_ids.npy", allow_pickle=False), meta=meta)


def load_or_prepare(d: int = 1536, n_db: int = 100_000, n_q: int = 1_000, seed: int = 0,
                    cache_dir: str = "data_cache", log=print, repo: str | None = None,
                    column: str | None = None) -> DBpediaSample:
    """Load the cached sample, or download the shards from Hugging Face, sample, and cache.

    repo/column default to REPOS[d]; overriding them is for other embedding sets (extensions).
    """
    cached = load_cached(cache_dir, d, n_db, n_q, seed)
    if cached is not None:
        log(f"Loaded cached sample ({cached.db.shape[0]} db, {cached.queries.shape[0]} queries, d={d}); "
            f"revision {cached.meta.get('revision', '?')}")
        return cached
    from huggingface_hub import HfApi, hf_hub_download

    if repo is None or column is None:
        repo, column = REPOS[d]
    api = HfApi()
    info = api.dataset_info(repo)
    files = sorted(f for f in api.list_repo_files(repo, repo_type="dataset") if f.endswith(".parquet"))
    log(f"Downloading {len(files)} shards of {repo} (revision {info.sha}); this happens once.")
    tmp = tempfile.mkdtemp(prefix="dbpedia_")
    try:
        paths = []

        def shard_iter():
            for fname in files:
                p = hf_hub_download(repo, fname, repo_type="dataset", revision=info.sha, local_dir=tmp)
                paths.append(p)
                yield p

        sample = sample_from_shards(shard_iter(), column, d, n_db, n_q, seed, delete_after_read=True, log=log,
                                    n_shards=len(files))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    sample.meta.update({"source": repo, "revision": info.sha, "files": files})
    base = save_sample(sample, cache_dir)
    log(f"Cached at {base}_*.npy")
    return sample


def synthetic_sample(d: int = 1536, n_db: int = 5000, n_q: int = 100, seed: int = 0) -> DBpediaSample:
    """Offline stand-in with embedding-like structure (unit norm, shared mean direction, anisotropic
    spectrum) — used ONLY to exercise the pipeline when the real data cannot be downloaded."""
    rng = np.random.default_rng(derive_seed(seed, "synthetic_embeddings"))
    scales = 1.0 / np.sqrt(1.0 + np.arange(d) / 16.0)
    mean_dir = rng.standard_normal(d) * scales
    mean_dir /= np.linalg.norm(mean_dir)
    z = rng.standard_normal((n_db + n_q, d)) * scales
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    x = 0.55 * mean_dir + 0.835 * z
    x = (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)
    ids = np.array([f"synthetic:{i}" for i in range(n_db + n_q)])
    meta = {"rows_seen": n_db + n_q, "n_db": n_db, "n_q": n_q, "d": d, "seed": seed, "source": "SYNTHETIC",
            "db_sha256": sha256(x[n_q:]), "queries_sha256": sha256(x[:n_q])}
    return DBpediaSample(db=x[n_q:], queries=x[:n_q], db_ids=ids[n_q:], q_ids=ids[:n_q], meta=meta)
