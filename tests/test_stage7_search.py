"""Stage 7 gate — the search index (library), the §4.4 baselines and the recall/ground-truth engine.

Index: scores are exactly the paper's estimators (Stage 2/4 `inner_products`), codes do not depend on
what else is in the index (zero calibration), storage equals the Stage 5 formula, persistence is exact.
PQ baseline: the GPU k-means follows FAISS's algorithm step by step and matches FAISS in quality and in
its ADC scores. Engine: ground truth with ties, Recall@1@k against a direct loop. GloVe loader: offline,
on a local HDF5 file with the ann-benchmarks layout.
"""
import json
import math
import os

import numpy as np
import pytest
import torch

from experiments import baselines as bl
from experiments import data_glove as dg
from experiments.section44 import KS, ground_truth, recall_at_k
from turboquant.index import TurboQuantIndex
from turboquant.storage import storage_bits_per_vector

VARIANTS = [("mse", b) for b in (1, 2, 3, 4)] + [("prod", b) for b in (1, 2, 3, 4)]


def data(n=500, d=64, m=23, seed=0):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, d, generator=g) * (torch.rand(n, 1, generator=g) + 0.5)
    Q = torch.randn(m, d, generator=g)
    return X, Q


# ---------------------------------------------------------------------------------- TurboQuantIndex
@pytest.mark.parametrize("variant,b", VARIANTS)
def test_index_scores_are_the_paper_estimator(variant, b, device):
    X, Q = data()
    ix = TurboQuantIndex(64, b, variant, seed=5, device=device, max_chunk_elements=64 * 37)
    ix.add(X[:200]); ix.add(X[200:])
    ref = ix.quantizer.inner_products(Q.to(device), ix.quantizer.quant(X.to(device)))
    assert torch.allclose(ix.scores(Q), ref, rtol=1e-5, atol=1e-5)
    v, i = ix.search(Q, 17, query_chunk=5)
    rv, ri = ref.topk(17, dim=1)
    assert torch.allclose(v, rv, rtol=1e-5, atol=1e-5)
    assert (torch.gather(ref, 1, i) - v).abs().max() < 1e-4          # returned ids carry those scores
    assert i.dtype == torch.int64 and bool((v[:, :-1] >= v[:, 1:]).all())


@pytest.mark.parametrize("variant", ["mse", "prod"])
def test_zero_calibration_codes_do_not_depend_on_other_vectors(variant):
    """Adding vectors in any batches or order gives every vector the identical stored code (no training).
    Decoded floats may differ in the last bits: float32 matrix products round differently by batch size."""
    from turboquant.storage import unpack_mse_code, unpack_prod_code
    un = unpack_mse_code if variant == "mse" else unpack_prod_code
    fields = ("idx", "norm") if variant == "mse" else ("idx", "qjl", "gamma", "norm")

    def codes(ix):
        parts = [un(c) for c in ix._chunks]
        return {f: torch.cat([getattr(p, f) for p in parts]) for f in fields}

    X, Q = data(n=300)
    a = TurboQuantIndex(64, 3, variant, seed=1); a.add(X)
    b = TurboQuantIndex(64, 3, variant, seed=1)
    for lo, hi in ((0, 7), (7, 150), (150, 151), (151, 300)):
        b.add(X[lo:hi])
    c = TurboQuantIndex(64, 3, variant, seed=1); c.add(X.flip(0))
    ca, cb, cc = codes(a), codes(b), codes(c)
    for f in fields:
        if f in ("idx", "qjl"):          # the discrete codes: bit-identical
            assert torch.equal(ca[f], cb[f]) and torch.equal(ca[f], cc[f].flip(0))
        else:                            # stored floats (‖x‖, γ = ‖r‖): equal up to float32 rounding
            assert torch.allclose(ca[f], cb[f], rtol=1e-6) and torch.allclose(ca[f], cc[f].flip(0), rtol=1e-6)
    assert torch.allclose(a.reconstruct_all(), b.reconstruct_all(), atol=1e-5)
    assert torch.allclose(a.scores(Q), b.scores(Q), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("d", [64, 100])
@pytest.mark.parametrize("variant,b", [("mse", 2), ("mse", 4), ("prod", 2), ("prod", 4)])
def test_index_bytes_equal_storage_formula(d, variant, b):
    X, _ = data(n=123, d=d)
    ix = TurboQuantIndex(d, b, variant, max_chunk_elements=d * 50)
    ix.add(X)
    assert ix.nbytes() * 8 == 123 * storage_bits_per_vector(d, b, variant)
    assert ix.bits_per_vector() == storage_bits_per_vector(d, b, variant)


def test_reconstruct_all_is_dequant():
    X, _ = data(n=50)
    for variant in ("mse", "prod"):
        ix = TurboQuantIndex(64, 2, variant, seed=2); ix.add(X)
        q = ix.quantizer
        assert torch.allclose(ix.reconstruct_all(), q.dequant(q.quant(X)), atol=1e-6)


def test_save_load_roundtrip(tmp_path, device):
    X, Q = data()
    for variant in ("mse", "prod"):
        ix = TurboQuantIndex(64, 2, variant, seed=9); ix.add(X[:100]); ix.add(X[100:])
        path = str(tmp_path / f"{variant}.pt")
        ix.save(path)
        jx = TurboQuantIndex.load(path, device=device)
        assert jx.ntotal == ix.ntotal and jx.nbytes() == ix.nbytes()
        assert torch.allclose(jx.scores(Q).cpu(), ix.scores(Q), rtol=1e-5, atol=1e-5)
    state = ix.state_dict(); state["ntotal"] += 1
    with pytest.raises(ValueError, match="mismatch"):
        TurboQuantIndex.from_state_dict(state)


def test_index_edge_cases():
    X, Q = data(n=10)
    ix = TurboQuantIndex(64, 2)
    with pytest.raises(ValueError, match="empty"):
        ix.search(Q, 3)
    with pytest.raises(ValueError):
        ix.add(X[:, :10])
    with pytest.raises(ValueError):
        TurboQuantIndex(64, 2, "pq")
    ix.add(X)
    v, i = ix.search(Q, 50)
    assert v.shape == (Q.shape[0], 10) and sorted(i[0].tolist()) == list(range(10))
    with pytest.raises(ValueError):
        ix.search(Q[:, :5], 3)


def test_index_cpu_and_gpu_agree(device):
    if device.type != "cuda":
        pytest.skip("needs a CUDA GPU")
    X, Q = data(n=2000, d=128)
    a = TurboQuantIndex(128, 2, "prod", seed=4); a.add(X)
    b = TurboQuantIndex(128, 2, "prod", seed=4, device=device); b.add(X.to(device))
    va, ia = a.search(Q, 10)
    vb, ib = b.search(Q, 10)
    assert (ia == ib.cpu()).float().mean() > 0.99          # float rounding can flip near-ties only
    assert torch.allclose(va, vb.cpu(), rtol=1e-3, atol=1e-3)


# ---------------------------------------------------------------------------------- PQ baseline
def test_pq_layout_matches_the_paper():
    assert bl.pq_layout(200, 2) == (50, 4) and bl.pq_layout(200, 4) == (100, 2)        # 4 / 2 coordinates per byte
    assert bl.pq_layout(1536, 2) == (384, 4) and bl.pq_layout(3072, 4) == (1536, 2)
    with pytest.raises(ValueError):
        bl.pq_layout(200, 3)


def test_kmeans_iteration_matches_reference(device):
    """One Lloyd iteration from given centroids = numpy assignment + means, per sub-quantizer."""
    g = np.random.default_rng(0)
    n, d, b = 3000, 8, 4
    X = g.standard_normal((n, d)).astype(np.float32)
    M, dsub = bl.pq_layout(d, b)
    init = X[g.choice(n, 256, replace=False)].reshape(256, M, dsub).transpose(1, 0, 2).copy()
    pq = bl.GPUProductQuantizer(d, b, niter=1, device=device).train(torch.from_numpy(X), torch.from_numpy(init))
    for m in range(M):
        xs = X[:, m * dsub:(m + 1) * dsub].astype(np.float64)
        dist = ((xs[:, None, :] - init[m][None].astype(np.float64)) ** 2).sum(-1)
        a = dist.argmin(1)
        for k in range(256):
            if (a == k).any():
                assert np.allclose(pq.centroids[m, k].cpu().numpy(), xs[a == k].mean(0), atol=1e-5)
    assert pq.objective[0] == pytest.approx(dist.min(1).mean() * 0 + sum(
        ((X[:, mm * dsub:(mm + 1) * dsub, None].transpose(0, 2, 1) - init[mm][None]) ** 2).sum(-1).min(1).mean()
        for mm in range(M)), rel=1e-4)


def test_empty_clusters_use_faiss_split_rule():
    """A centroid that receives no points is replaced by a perturbed copy of a populated one (FAISS)."""
    g = np.random.default_rng(1)
    X = g.standard_normal((2000, 2)).astype(np.float32)
    init = np.repeat(X[:1], 256, axis=0)[None].copy()            # all centroids identical → 255 empty
    init[0, 1:] = X[1:256]
    init[0, 5] = 1e6                                             # far away: certainly empty
    pq = bl.GPUProductQuantizer(2, 4, niter=1).train(torch.from_numpy(X), torch.from_numpy(init))
    assert pq.n_splits >= 1
    C = pq.centroids[0].numpy()
    assert np.abs(C).max() < 100                                 # the far centroid was re-defined
    # the re-defined centroid is a (1 ± 1/1024)-perturbed copy of another centroid
    ratios = C[5][None, :] / np.where(np.abs(C) > 1e-12, C, np.nan)
    hits = np.all(np.isclose(np.abs(ratios), (1 + 1 / 1024) / (1 - 1 / 1024), rtol=1e-4)
                  | np.isclose(np.abs(ratios), (1 - 1 / 1024) / (1 + 1 / 1024), rtol=1e-4), axis=1)
    assert hits.any()


def test_encode_is_nearest_centroid_and_decode_concatenates():
    g = np.random.default_rng(2)
    X = torch.from_numpy(g.standard_normal((1500, 16)).astype(np.float32))
    pq = bl.GPUProductQuantizer(16, 2, niter=3).train(X)
    codes = pq.encode(X)
    C = pq.centroids.numpy()
    for m in range(pq.M):
        xs = X[:, m * pq.dsub:(m + 1) * pq.dsub].numpy()
        ref = ((xs[:, None] - C[m][None]) ** 2).sum(-1).argmin(1)
        assert (codes[:, m].numpy() == ref).mean() > 0.999     # float32 ties only
    Xh = pq.decode(codes)
    assert torch.allclose(Xh[:, 4:8], pq.centroids[1][codes[:, 1].long()])


def test_pq_matches_faiss_quality_and_adc_scores():
    faiss = pytest.importorskip("faiss")
    g = np.random.default_rng(3)
    d, b, n = 32, 2, 20_000
    X = (g.standard_normal((n, d)) / np.sqrt(1 + np.arange(d) / 4)).astype(np.float32)
    Q = g.standard_normal((50, d)).astype(np.float32)
    pq = bl.GPUProductQuantizer(d, b).train(torch.from_numpy(X))
    Xh = pq.decode(pq.encode(torch.from_numpy(X)))
    ours = ((torch.from_numpy(X) - Xh) ** 2).sum(1).mean().item()
    ref = bl.faiss_pq(X, Q, b, 10, max_points_per_centroid=None)
    assert 0.97 <= ours / ref["train_mse"] <= 1.03
    idx = faiss.IndexPQ(d, pq.M, 8, faiss.METRIC_INNER_PRODUCT)          # our codebooks inside FAISS
    faiss.copy_array_to_vector(pq.centroids.numpy().ravel(), idx.pq.centroids)
    idx.is_trained = True
    idx.add(X)
    D, I = idx.search(Q, 10)
    v, i = bl.topk_from_decoded(torch.from_numpy(Q), [(0, Xh)], 10)
    assert (I == i.numpy()).mean() > 0.99 and np.allclose(D, v.numpy(), atol=1e-4)


def test_faiss_rabitq_wrapper():
    faiss = pytest.importorskip("faiss")
    if not hasattr(faiss, "IndexRaBitQ"):
        pytest.skip("FAISS without RaBitQ")
    X, Q = data(n=3000, d=64)
    gt = ground_truth(X, Q)
    for b in (2, 4):
        r = bl.faiss_rabitq(X, Q, b, 64)
        assert r["ids"].shape == (Q.shape[0], 64)
        assert r["bytes_per_vector"] >= 64 * b // 8
        assert recall_at_k(gt, torch.from_numpy(r["ids"]))[64] > 0.9


# ---------------------------------------------------------------------------------- engine
def test_ground_truth_and_recall_with_ties():
    X, Q = data(n=200, d=16, m=30)
    X[150] = X[int(ground_truth(X, Q)["ids"][0, 0])]             # duplicate of query 0's best vector
    gt = ground_truth(X, Q)
    full = (Q.double() @ X.double().T)
    assert torch.equal(gt["ids"][:, 0], full.argmax(1)) or gt["n_ties"] >= 1
    assert gt["valid"][0].sum() == 2 and gt["n_ties"] >= 1
    other = [i for i in gt["ids"][0][gt["valid"][0]].tolist()]
    ret = torch.full((30, 64), 199, dtype=torch.int64)
    ret[0, 3] = other[1]                                          # retrieve only the duplicate
    r = recall_at_k(gt, ret)
    assert r[1] < r[4] and r[4] >= 1 / 30


def test_recall_matches_direct_loop():
    g = torch.Generator().manual_seed(7)
    X, Q = data(n=400, d=8, m=60)
    gt = ground_truth(X, Q)
    ret = torch.stack([torch.randperm(400, generator=g)[:64] for _ in range(60)])
    ret[::3, 2] = gt["ids"][::3, 0]
    r = recall_at_k(gt, ret)
    best = (Q.double() @ X.double().T).argmax(1)
    for k in KS:
        direct = np.mean([int(best[q]) in ret[q, :k].tolist() for q in range(60)])
        assert r[k] == pytest.approx(direct)


def test_ground_truth_chunking():
    X, Q = data(n=1000, d=16, m=40)
    a, b = ground_truth(X, Q), ground_truth(X, Q, db_chunk=97, query_chunk=7)
    assert torch.equal(a["ids"], b["ids"]) and torch.allclose(a["vals"], b["vals"])


# ---------------------------------------------------------------------------------- GloVe loader
def true_neighbors(train, test, k=100):
    t = train / np.linalg.norm(train, axis=1, keepdims=True)
    q = test / np.linalg.norm(test, axis=1, keepdims=True)
    return np.argsort(-(q @ t.T), axis=1)[:, :k]


def fake_arrays(n_train=3000, n_test=50, d=8, seed=0):
    g = np.random.default_rng(seed)
    return g.standard_normal((n_train, d)).astype(np.float32), g.standard_normal((n_test, d)).astype(np.float32)


def fake_glove(path, n_train=3000, n_test=50, d=8, seed=0):
    """A local file in the ann-benchmarks layout, with correct (angular) neighbour lists."""
    h5py = pytest.importorskip("h5py")
    train, test = fake_arrays(n_train, n_test, d, seed)
    with h5py.File(path, "w") as f:
        f.create_dataset("train", data=train)
        f.create_dataset("test", data=test)
        f.create_dataset("neighbors", data=true_neighbors(train, test).astype(np.int32))
        f.attrs["distance"] = "angular"
    return train, test


def test_glove_sampling(tmp_path):
    path = str(tmp_path / "glove.hdf5")
    train, test = fake_glove(path)
    s = dg.sample_from_hdf5(path, 1000, seed=0)
    idx = s.db_ids.astype(int)
    assert len(set(idx)) == 1000 and np.all(np.diff(idx) > 0)
    assert np.array_equal(s.db, train[idx]) and np.array_equal(s.queries, test)       # queries exactly as given
    assert s.meta["hdf5_attrs"]["distance"] == "angular"
    t = dg.sample_from_hdf5(path, 1000, seed=1)
    assert not np.array_equal(s.db_ids, t.db_ids)
    with pytest.raises(ValueError, match="only 3000"):
        dg.sample_from_hdf5(path, 5000, seed=0)
    with pytest.raises(ValueError, match="unexpected shapes"):
        dg.sample_arrays(train, test, 100, 0, expect=((1, 1), (1, 1)))


def test_neighbor_check_detects_wrong_data():
    train, test = fake_arrays()
    nbr = true_neighbors(train, test)[:, 0]
    assert dg.check_neighbors(train, test, nbr) == {"checked": 50, "mismatches": 0}
    bad = nbr.copy(); bad[3] = (bad[3] + 1) % 3000
    assert dg.check_neighbors(train, test, bad)["mismatches"] == 1
    with pytest.raises(ValueError, match="no stored neighbour"):
        dg.check_neighbors(train, test, None)


def test_download_sends_explicit_user_agent(tmp_path, monkeypatch):
    seen = {}

    class Resp:
        headers = {"Content-Length": "6"}

        def __init__(self):
            self.chunks = [b"abcdef", b""]

        def read(self, n):
            return self.chunks.pop(0)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=None):
        seen["ua"] = req.get_header("User-agent")
        return Resp()

    monkeypatch.setattr(dg.urllib.request, "urlopen", fake_urlopen)
    digest = dg.download("http://example.invalid/f", str(tmp_path / "f"), log=lambda *a: None)
    import hashlib
    assert digest == hashlib.sha256(b"abcdef").hexdigest()
    assert seen["ua"] and "Python-urllib" not in seen["ua"]


def test_glove_download_cache_and_checksum(tmp_path):
    path = str(tmp_path / "glove.hdf5")
    fake_glove(path)
    cache = str(tmp_path / "cache")
    url = "file://" + os.path.abspath(path)
    kw = dict(n_db=500, seed=0, cache_dir=cache, mirror=None, expect=None, log=lambda *a: None)
    s = dg.load_or_prepare(url=url, **kw)
    with open(path, "rb") as f:
        import hashlib
        assert s.meta["file_sha256"] == hashlib.sha256(f.read()).hexdigest()
    assert s.meta["neighbor_check"] == {"checked": 50, "mismatches": 0}
    t = dg.load_or_prepare(url="http://invalid.invalid/x", **kw)                       # cached: no network
    assert np.array_equal(t.db, s.db) and np.array_equal(t.queries, s.queries)
    base = os.path.join(cache, "glove200_ann_db500_seed0")
    bad = s.db.copy(); bad[0, 0] += 1
    np.save(base + "_db.npy", bad)
    with pytest.raises(ValueError, match="checksum"):
        dg.load_or_prepare(url=url, **kw)


def test_glove_falls_back_to_the_hugging_face_mirror(tmp_path, monkeypatch):
    """Original URL unreachable → Parquet mirror (idx + emb, shuffled across shards) → same arrays, checked."""
    import shutil
    import sys
    import types
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    train, test = fake_arrays()
    src = tmp_path / "src"; (src / "train").mkdir(parents=True); (src / "test").mkdir(); (src / "neighbors").mkdir()
    perm = np.random.default_rng(5).permutation(3000)
    for i, part in enumerate(np.array_split(perm, 2)):
        pq.write_table(pa.table({"idx": part.astype(np.int64),
                                 "emb": pa.array([train[j].tolist() for j in part], type=pa.list_(pa.float32()))}),
                       src / "train" / f"train-0000{i + 1}-of-00002.parquet")
    pq.write_table(pa.table({"idx": np.arange(50, dtype=np.int64),
                             "emb": pa.array([r.tolist() for r in test], type=pa.list_(pa.float32()))}),
                   src / "test" / "test.parquet")
    nb = true_neighbors(train, test)
    pq.write_table(pa.table({"idx": np.arange(50, dtype=np.int64)[::-1].copy(),
                             "neighbors_id": pa.array([nb[i].tolist() for i in range(50)][::-1]),
                             "metric": ["angular"] * 50}), src / "neighbors" / "neighbors.parquet")
    files = [str(p.relative_to(src)) for p in src.rglob("*.parquet")]

    class HfApi:
        def dataset_info(self, repo):
            return types.SimpleNamespace(sha="mirror123")

        def list_repo_files(self, repo, repo_type=None):
            return ["README.md"] + files

    def hf_hub_download(repo, fname, repo_type=None, revision=None, local_dir=None):
        assert revision == "mirror123"
        dst = os.path.join(local_dir, fname)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy(src / fname, dst)
        return dst

    fake = types.ModuleType("huggingface_hub")
    fake.HfApi, fake.hf_hub_download = HfApi, hf_hub_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    s = dg.load_or_prepare(n_db=700, seed=2, cache_dir=str(tmp_path / "cache"), url="http://invalid.invalid/x",
                           mirror="fake/glove", expect=((3000, 8), (50, 8)), log=lambda *a: None)
    ref = dg.sample_arrays(train, test, 700, 2)
    assert np.array_equal(s.db, ref.db) and np.array_equal(s.queries, test)
    assert s.meta["source"] == "hf:fake/glove" and s.meta["revision"] == "mirror123"
    assert s.meta["neighbor_check"]["mismatches"] == 0 and s.meta["mirror_metric"] == "angular"
