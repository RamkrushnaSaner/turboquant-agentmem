"""GloVe d = 200 for the paper's §4.4 (ASSUMPTIONS A17, A22).

Paper: "the standard GloVe embeddings … d = 200"; 100,000 randomly sampled training points; "GloVe uses
a pre-existing set of 10,000 queries". Data: ann-benchmarks `glove-200-angular` (1,183,514 train vectors +
exactly 10,000 test queries, float32). The 10,000 test vectors are the queries, as given. The database is
a fixed-seed uniform sample (without replacement) of 100,000 train vectors. Vectors are used exactly as
distributed (not normalised): the paper's metric is the inner product and it does not mention
normalisation; the Stage 7 report also runs the normalised (cosine) variant as a sensitivity check (A22).

Sources, tried in order (the one used is recorded in the cache's metadata and printed by the report):
  1. the original file, http://ann-benchmarks.com/glove-200-angular.hdf5 (918 MB). The request sends an
     explicit User-Agent: the server answered Python's default client with HTTP 403 on Colab.
  2. the Hugging Face mirror `open-vdb/glove-200-angular` (Parquet: idx + emb; train 1,183,514 rows,
     test 10,000, plus ann-benchmarks' neighbour lists), pinned to the revision it is read at.
Integrity check for either source: shapes must be exactly 1,183,514 × 200 and 10,000 × 200, and for the
first 50 queries the exact cosine nearest neighbour over all 1,183,514 train vectors must equal the
dataset's own stored first neighbour (ties within 1e-6 accepted). Any failure raises — nothing is used
silently.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import urllib.error
import urllib.request

import numpy as np

from turboquant.seeding import derive_seed

from .data_dbpedia import DBpediaSample, sha256

__all__ = ["GLOVE_URL", "MIRROR_REPO", "download", "sample_arrays", "sample_from_hdf5", "read_hdf5",
           "read_mirror", "check_neighbors", "load_or_prepare", "synthetic_sample"]

GLOVE_URL = "http://ann-benchmarks.com/glove-200-angular.hdf5"
MIRROR_REPO = "open-vdb/glove-200-angular"
USER_AGENT = "Mozilla/5.0 (compatible; turboquant-reproduction/0.7; research dataset download)"
N_TRAIN, N_TEST, DIM = 1_183_514, 10_000, 200
N_CHECK = 50


def download(url: str, path: str, log=print, chunk: int = 8 << 20, timeout: int = 60) -> str:
    """Stream `url` to `path` (explicit User-Agent); returns the file's SHA-256."""
    h = hashlib.sha256()
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r, open(path, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done, next_report = 0, 0.1
        while True:
            buf = r.read(chunk)
            if not buf:
                break
            f.write(buf)
            h.update(buf)
            done += len(buf)
            if total and done / total >= next_report:
                log(f"  downloaded {done / 1e6:.0f} / {total / 1e6:.0f} MB")
                next_report += 0.1
    return h.hexdigest()


# ---------------------------------------------------------------------------------- readers
def read_hdf5(path: str):
    """(train, test, first-neighbour ids of the first N_CHECK queries, attrs) from an ann-benchmarks file."""
    import h5py

    with h5py.File(path, "r") as f:
        train = np.ascontiguousarray(f["train"][:], dtype=np.float32)
        test = np.ascontiguousarray(f["test"][:], dtype=np.float32)
        nbr = np.asarray(f["neighbors"][:N_CHECK, 0], dtype=np.int64) if "neighbors" in f else None
        attrs = {k: (v.decode() if isinstance(v, bytes) else (v.item() if hasattr(v, "item") else v))
                 for k, v in f.attrs.items()}
    return train, test, nbr, {k: str(v) for k, v in attrs.items()}


def _read_idx_emb(paths):
    """Rows (idx, emb) from Parquet shards, returned in idx order; every embedding must have one length."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    idx, emb, d = [], [], None
    for p in paths:
        t = pq.read_table(p, columns=["idx", "emb"])
        col = t.column("emb").combine_chunks()
        lengths = pc.list_value_length(col).to_numpy(zero_copy_only=False)
        d = int(lengths[0]) if d is None and lengths.size else d
        if col.null_count or not np.all(lengths == d):
            raise ValueError(f"{p}: embeddings missing or of unequal length")
        emb.append(col.flatten().to_numpy(zero_copy_only=False).astype(np.float32).reshape(-1, d))
        idx.append(t.column("idx").to_numpy())
    idx, emb = np.concatenate(idx), np.concatenate(emb)
    order = np.argsort(idx, kind="stable")
    idx, emb = idx[order], emb[order]
    if not np.array_equal(idx, np.arange(idx.size)):
        raise ValueError("mirror rows are not exactly idx = 0 … n−1")
    return np.ascontiguousarray(emb)


def read_mirror(repo: str = MIRROR_REPO, log=print):
    """(train, test, first-neighbour ids of the first N_CHECK queries, meta) from the Hugging Face mirror."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    rev = api.dataset_info(repo).sha
    files = api.list_repo_files(repo, repo_type="dataset")
    pick = {s: sorted(f for f in files if f.startswith(s + "/") and f.endswith(".parquet"))
            for s in ("train", "test", "neighbors")}
    if not pick["train"] or not pick["test"] or not pick["neighbors"]:
        raise ValueError(f"{repo}: expected train/, test/ and neighbors/ Parquet files, found {files}")
    tmp = tempfile.mkdtemp(prefix="glove_mirror_")
    try:
        local = {s: [hf_hub_download(repo, f, repo_type="dataset", revision=rev, local_dir=tmp) for f in fs]
                 for s, fs in pick.items()}
        log(f"  read {repo} @ {rev[:12]}: {sum(len(v) for v in pick.values())} Parquet files")
        train = _read_idx_emb(local["train"])
        test = _read_idx_emb(local["test"])
        nt = pq.read_table(local["neighbors"][0], columns=["idx", "neighbors_id", "metric"])
        nbr_idx = nt.column("idx").to_numpy()
        firsts = np.array([row[0] for row in nt.column("neighbors_id").to_pylist()], dtype=np.int64)
        order = np.argsort(nbr_idx)
        nbr = firsts[order][:N_CHECK] if np.array_equal(nbr_idx[order][:N_CHECK], np.arange(N_CHECK)) else None
        metric = str(nt.column("metric")[0].as_py()) if nt.num_rows else "?"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return train, test, nbr, {"mirror": repo, "revision": rev, "files": pick, "metric": metric}


def check_neighbors(train: np.ndarray, test: np.ndarray, nbr: np.ndarray | None, tol: float = 1e-6) -> dict:
    """For the first len(nbr) queries: exact cosine top-1 over all train vectors vs the stored first neighbour."""
    if nbr is None:
        raise ValueError("the source has no stored neighbour lists to check against")
    norms = np.linalg.norm(train, axis=1)
    norms[norms == 0] = np.inf                                   # zero vectors have no angle: never the best
    q = test[: len(nbr)].astype(np.float64)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    cos = np.empty((len(nbr), train.shape[0]))
    for s in range(0, train.shape[0], 200_000):
        cos[:, s:s + 200_000] = (q @ train[s:s + 200_000].T.astype(np.float64)) / norms[s:s + 200_000]
    best = cos.max(1)
    stored = cos[np.arange(len(nbr)), nbr]
    ok = stored >= best - tol
    return {"checked": int(len(nbr)), "mismatches": int((~ok).sum())}


def sample_arrays(train: np.ndarray, test: np.ndarray, n_db: int, seed: int, expect=None) -> DBpediaSample:
    if expect is not None and (train.shape, test.shape) != expect:
        raise ValueError(f"unexpected shapes train {train.shape}, test {test.shape}; expected {expect}")
    if train.shape[0] < n_db:
        raise ValueError(f"only {train.shape[0]} train vectors, need {n_db}")
    if train.shape[1] != test.shape[1]:
        raise ValueError("train and test dimensions differ")
    rng = np.random.default_rng(derive_seed(seed, "glove", "db"))
    idx = np.sort(rng.choice(train.shape[0], n_db, replace=False))
    db = np.ascontiguousarray(train[idx], dtype=np.float32)
    q = np.ascontiguousarray(test, dtype=np.float32)
    meta = {"rows_seen": int(train.shape[0]), "n_db": n_db, "n_q": int(q.shape[0]), "d": int(q.shape[1]),
            "seed": seed, "db_sha256": sha256(db), "queries_sha256": sha256(q)}
    return DBpediaSample(db=db, queries=q, db_ids=idx.astype(str), q_ids=np.arange(q.shape[0]).astype(str), meta=meta)


def sample_from_hdf5(path: str, n_db: int, seed: int) -> DBpediaSample:
    train, test, _, attrs = read_hdf5(path)
    s = sample_arrays(train, test, n_db, seed)
    s.meta["hdf5_attrs"] = attrs
    return s


# ---------------------------------------------------------------------------------- cache
def _base(cache_dir, n_db, seed):
    return os.path.join(cache_dir, f"glove200_ann_db{n_db}_seed{seed}")


def load_or_prepare(n_db: int = 100_000, seed: int = 0, cache_dir: str = "data_cache", url: str = GLOVE_URL,
                    mirror: str | None = MIRROR_REPO, expect=((N_TRAIN, DIM), (N_TEST, DIM)), log=print) -> DBpediaSample:
    base = _base(cache_dir, n_db, seed)
    if os.path.exists(base + "_meta.json"):
        with open(base + "_meta.json") as f:
            meta = json.load(f)
        db, q = np.load(base + "_db.npy"), np.load(base + "_queries.npy")
        if sha256(db) != meta["db_sha256"] or sha256(q) != meta["queries_sha256"]:
            raise ValueError(f"cached GloVe sample at {base} fails its checksum — delete it and re-download")
        log(f"Loaded cached GloVe sample ({db.shape[0]} db, {q.shape[0]} queries, d={db.shape[1]}; source {meta.get('source')})")
        return DBpediaSample(db=db, queries=q, db_ids=np.load(base + "_db_ids.npy"),
                             q_ids=np.arange(q.shape[0]).astype(str), meta=meta)
    os.makedirs(cache_dir, exist_ok=True)
    train = None
    tmp = tempfile.mkdtemp(prefix="glove_")
    try:
        path = os.path.join(tmp, "glove-200-angular.hdf5")
        try:
            log(f"Downloading {url} (918 MB; once)")
            digest = download(url, path, log=log)
            train, test, nbr, attrs = read_hdf5(path)
            src = {"source": url, "file_sha256": digest, "hdf5_attrs": attrs}
        except (urllib.error.URLError, OSError, ValueError) as e:
            if mirror is None:
                raise
            log(f"  original source failed ({e}); using the Hugging Face mirror {mirror} instead")
            train, test, nbr, m = read_mirror(mirror, log=log)
            src = {"source": f"hf:{m['mirror']}", "revision": m["revision"], "mirror_files": m["files"],
                   "mirror_metric": m["metric"]}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    chk = check_neighbors(train, test, nbr)
    log(f"  integrity: first {chk['checked']} queries' exact cosine top-1 vs the dataset's stored neighbours: "
        f"{chk['mismatches']} mismatches")
    if chk["mismatches"]:
        raise ValueError(f"GloVe data from {src['source']} fails the neighbour check ({chk})")
    s = sample_arrays(train, test, n_db, seed, expect=expect)
    s.meta.update(src)
    s.meta["neighbor_check"] = chk
    np.save(base + "_db.npy", s.db)
    np.save(base + "_queries.npy", s.queries)
    np.save(base + "_db_ids.npy", s.db_ids)
    with open(base + "_meta.json", "w") as f:
        json.dump(s.meta, f, indent=2)
    log(f"Cached at {base}_*.npy")
    return s


def synthetic_sample(n_db: int = 5000, n_q: int = 500, d: int = 200, seed: int = 0) -> DBpediaSample:
    """Offline stand-in with word-vector-like structure (non-unit norms, anisotropic) — pipeline checks only."""
    rng = np.random.default_rng(derive_seed(seed, "synthetic_glove"))
    scales = 1.0 / np.sqrt(1.0 + np.arange(d) / 8.0)
    x = rng.standard_normal((n_db + n_q, d)) * scales * rng.lognormal(0, 0.3, (n_db + n_q, 1))
    x = x.astype(np.float32)
    meta = {"rows_seen": n_db + n_q, "n_db": n_db, "n_q": n_q, "d": d, "seed": seed, "source": "SYNTHETIC",
            "db_sha256": sha256(x[n_q:]), "queries_sha256": sha256(x[:n_q])}
    return DBpediaSample(db=x[n_q:], queries=x[:n_q], db_ids=np.arange(n_db).astype(str),
                         q_ids=np.arange(n_q).astype(str), meta=meta)
