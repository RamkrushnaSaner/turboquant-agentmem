"""Stage 6 gate — the §4.1 pipeline: data sampling/caching, the streaming evaluator, and the exact
predictions (SPEC §8: D1, D3, D4) that the report compares the DBpedia measurements against.

Everything here runs offline: the loader is tested on locally written Parquet shards with the same
schema as the Hugging Face dataset (`_id`, `title`, list<float64> embedding column). The statistical
tests average over many independent quantizers, because the predictions are expectations over Π and S.
"""
import math
import sys

import numpy as np
import pytest
import torch

from experiments import data_dbpedia as dd
from experiments import section41 as s41
from turboquant import codebook as cb
from turboquant.quant_mse import TurboQuantMSE, TurboQuantMSEConfig
from turboquant.quant_prod import TurboQuantProd, TurboQuantProdConfig
from turboquant.seeding import derive_seed

COL = "text-embedding-3-large-1536-embedding"


# ---------------------------------------------------------------------------------- fake shards
def write_shards(tmp_path, sizes, d, seed=0, kind="list"):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    rng = np.random.default_rng(seed)
    paths, embs, ids, start = [], [], [], 0
    for i, n in enumerate(sizes):
        emb = rng.standard_normal((n, d))
        sid = [f"<dbpedia:E{start + j}>" for j in range(n)]
        if kind == "fixed":
            arr = pa.FixedSizeListArray.from_arrays(pa.array(emb.ravel()), d)
        else:
            arr = pa.array([row.tolist() for row in emb], type=pa.list_(pa.float64()))
        table = pa.table({"_id": sid, "title": [f"t{j}" for j in range(n)], COL: arr})
        p = str(tmp_path / f"train-{i:05d}-of-{len(sizes):05d}.parquet")
        pq.write_table(table, p)
        paths.append(p); embs.append(emb); ids += sid; start += n
    return paths, np.concatenate(embs), np.array(ids)


def reference_selection(sizes, emb, ids, n_db, n_q, seed):
    keys = np.concatenate([np.random.default_rng(derive_seed(seed, "dbpedia", "keys", i)).random(n)
                           for i, n in enumerate(sizes)])
    order = np.argsort(keys)[: n_db + n_q]
    return emb[order[:n_q]].astype(np.float32), emb[order[n_q:]].astype(np.float32), ids[order[:n_q]], ids[order[n_q:]]


@pytest.mark.parametrize("kind", ["list", "fixed"])
def test_sampler_equals_global_uniform_selection(tmp_path, kind):
    """Streaming top-k over shards = sorting all 1M keys at once (here 150 rows)."""
    sizes, d = [50, 70, 30], 16
    paths, emb, ids = write_shards(tmp_path, sizes, d, kind=kind)
    s = dd.sample_from_shards(paths, COL, d, n_db=25, n_q=10, seed=3, log=lambda *a: None)
    q, db, qi, dbi = reference_selection(sizes, emb, ids, 25, 10, 3)
    assert s.db.dtype == np.float32 and s.queries.dtype == np.float32
    assert np.array_equal(s.queries, q) and np.array_equal(s.db, db)
    assert list(s.q_ids) == list(qi) and list(s.db_ids) == list(dbi)
    assert s.meta["rows_seen"] == sum(sizes)
    assert s.meta["db_sha256"] == dd.sha256(s.db) and s.meta["queries_sha256"] == dd.sha256(s.queries)


def test_sampler_deterministic_disjoint_and_seed_dependent(tmp_path):
    sizes, d = [40, 40, 40], 8
    paths, _, _ = write_shards(tmp_path, sizes, d)
    quiet = dict(log=lambda *a: None)
    a = dd.sample_from_shards(paths, COL, d, 30, 10, seed=0, **quiet)
    b = dd.sample_from_shards(paths, COL, d, 30, 10, seed=0, **quiet)
    c = dd.sample_from_shards(paths, COL, d, 30, 10, seed=1, **quiet)
    assert np.array_equal(a.db, b.db) and np.array_equal(a.queries, b.queries)
    assert not np.array_equal(a.db, c.db)
    assert not set(a.db_ids) & set(a.q_ids)
    assert len(set(a.db_ids)) == 30 and len(set(a.q_ids)) == 10


def test_sampler_is_uniform_across_shards(tmp_path):
    """Over many seeds, each shard contributes in proportion to its size (hypergeometric, 4.5 SD)."""
    sizes, d, k, seeds = [50, 70, 30], 4, 20, 300
    paths, _, ids = write_shards(tmp_path, sizes, d)
    shard_of = dict(zip(ids, np.repeat(np.arange(3), sizes)))
    counts = np.zeros(3)
    for seed in range(seeds):
        s = dd.sample_from_shards(paths, COL, d, k - 5, 5, seed=seed, log=lambda *a: None)
        for sid in list(s.db_ids) + list(s.q_ids):
            counts[shard_of[sid]] += 1
    N = sum(sizes)
    for i, n in enumerate(sizes):
        p = n / N
        var = seeds * k * p * (1 - p) * (N - k) / (N - 1)
        assert abs(counts[i] - seeds * k * p) < 4.5 * math.sqrt(var), (i, counts)


def test_sampler_rejects_bad_shards(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    paths, _, _ = write_shards(tmp_path, [20], 8)
    with pytest.raises(ValueError, match="length 9"):
        dd.sample_from_shards(paths, COL, 9, 5, 2, seed=0, log=lambda *a: None)
    with pytest.raises(ValueError, match="only 20 rows"):
        dd.sample_from_shards(paths, COL, 8, 20, 5, seed=0, log=lambda *a: None)
    arr = pa.array([[1.0, 2.0], None], type=pa.list_(pa.float64()))
    p = str(tmp_path / "bad.parquet")
    pq.write_table(pa.table({"_id": ["a", "b"], COL: arr}), p)
    with pytest.raises(ValueError, match="missing"):
        dd.sample_from_shards([p], COL, 2, 1, 0, seed=0, log=lambda *a: None)


def test_delete_after_read(tmp_path):
    import os
    paths, _, _ = write_shards(tmp_path, [10, 10], 4)
    dd.sample_from_shards(paths, COL, 4, 5, 2, seed=0, delete_after_read=True, log=lambda *a: None)
    assert not any(os.path.exists(p) for p in paths)


def test_cache_roundtrip_checksum_and_offline_load(tmp_path, monkeypatch):
    paths, _, _ = write_shards(tmp_path, [30, 30], 8)
    s = dd.sample_from_shards(paths, COL, 8, 20, 5, seed=0, log=lambda *a: None)
    cache = str(tmp_path / "cache")
    base = dd.save_sample(s, cache)
    t = dd.load_cached(cache, 8, 20, 5, 0)
    assert np.array_equal(t.db, s.db) and np.array_equal(t.queries, s.queries)
    assert list(t.db_ids) == list(s.db_ids) and list(t.q_ids) == list(s.q_ids) and t.meta == s.meta
    assert dd.load_cached(cache, 8, 21, 5, 0) is None
    # A cached sample is used without touching the network (huggingface_hub made unimportable).
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    u = dd.load_or_prepare(d=8, n_db=20, n_q=5, seed=0, cache_dir=cache, log=lambda *a: None)
    assert np.array_equal(u.db, s.db)
    # Corruption is detected, never silently used.
    bad = s.db.copy(); bad[0, 0] += 1.0
    np.save(base + "_db.npy", bad)
    with pytest.raises(ValueError, match="checksum"):
        dd.load_cached(cache, 8, 20, 5, 0)


def test_download_branch_with_a_stand_in_hub(tmp_path, monkeypatch):
    """The download → stream-sample → delete → cache path of load_or_prepare, with the Hugging Face
    client replaced by a local stand-in serving fake shards (the real hub is reached only on Colab)."""
    import os
    import shutil
    import types
    sizes, d = [30, 25, 20], 8
    src = tmp_path / "src"; src.mkdir()
    paths, emb, ids = write_shards(src, sizes, d)
    names = [f"data/{os.path.basename(p)}" for p in paths]
    served = []

    class HfApi:
        def dataset_info(self, repo):
            return types.SimpleNamespace(sha="abc123")

        def list_repo_files(self, repo, repo_type=None):
            assert repo_type == "dataset"
            return ["README.md"] + names[::-1]          # unsorted on purpose

    def hf_hub_download(repo, fname, repo_type=None, revision=None, local_dir=None):
        assert repo_type == "dataset" and revision == "abc123"
        dst = os.path.join(local_dir, fname)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy(src / os.path.basename(fname), dst)
        served.append(dst)
        return dst

    fake = types.ModuleType("huggingface_hub")
    fake.HfApi, fake.hf_hub_download = HfApi, hf_hub_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    cache = str(tmp_path / "cache")
    s = dd.load_or_prepare(d=d, n_db=40, n_q=6, seed=2, cache_dir=cache, log=lambda *a: None,
                           repo="fake/repo", column=COL)
    q, db, qi, dbi = reference_selection(sizes, emb, ids, 40, 6, 2)
    assert np.array_equal(s.db, db) and np.array_equal(s.queries, q)
    assert s.meta["source"] == "fake/repo" and s.meta["revision"] == "abc123" and s.meta["files"] == names
    assert len(served) == 3 and not any(os.path.exists(p) for p in served)     # shards deleted
    t = dd.load_cached(cache, d, 40, 6, 2)                                       # and cached
    assert np.array_equal(t.db, db) and t.meta["revision"] == "abc123"


def test_synthetic_sample():
    a, b = dd.synthetic_sample(d=64, n_db=200, n_q=10), dd.synthetic_sample(d=64, n_db=200, n_q=10)
    assert a.db.shape == (200, 64) and a.queries.shape == (10, 64) and a.db.dtype == np.float32
    assert np.allclose(np.linalg.norm(a.db, axis=1), 1, atol=1e-6)
    assert np.array_equal(a.db, b.db) and not set(a.db_ids) & set(a.q_ids)
    assert a.meta["source"] == "SYNTHETIC"


# ---------------------------------------------------------------------------------- accumulator
def test_accumulator_matches_direct_computation(device):
    g = torch.Generator().manual_seed(0)
    q, n, nbins, hb = 37, 410, 8, 50
    c = torch.randn(q, n, generator=g)
    yn, xn = torch.rand(q, generator=g) + 0.5, torch.rand(n, generator=g) + 0.5
    lo, hi = -1.0, 1.0
    w = (hi - lo) / hb
    # errors at bin centres ± 0.3 bin widths, plus some out of range, so binning is unambiguous
    k = torch.randint(-3, hb + 3, (q, n), generator=g)
    e = lo + (k.double() + 0.5 + 0.6 * (torch.rand(q, n, generator=g, dtype=torch.float64) - 0.5)) * w
    e = e.float()
    edges = s41.c_bin_edges(c, nbins)
    acc = s41.PairAccumulator(c_edges=edges.to(device), h_lo=lo, h_hi=hi, h_bins=hb)
    for s in range(0, q, 10):
        acc.add(c[s:s + 10].to(device), e[s:s + 10].to(device), yn[s:s + 10].to(device), xn.to(device))
    r = acc.result()
    C, E = c.double().numpy().ravel(), e.double().numpy().ravel()
    inv = (1 / (yn.double()[:, None] * xn.double()[None, :])).numpy().ravel()
    EN, COS = E * inv, C * inv
    assert r["pairs"] == q * n
    assert r["mean_error"] == pytest.approx(E.mean(), rel=1e-10, abs=1e-12)
    assert r["mean_en2"] == pytest.approx((EN ** 2).mean(), rel=1e-10)
    assert r["mean_cos2"] == pytest.approx((COS ** 2).mean(), rel=1e-10)
    assert r["slope"] == pytest.approx(np.polyfit(C, E, 1)[0], rel=1e-8, abs=1e-12)
    b = np.searchsorted(edges.double().numpy(), c.numpy().ravel(), side="left")   # = bucketize(right=False)
    for i in range(nbins):
        m = b == i
        assert r["bins"]["count"][i] == m.sum()
        assert r["bins"]["mean_e"][i] == pytest.approx(E[m].mean(), rel=1e-9, abs=1e-12)
        assert r["bins"]["var_e"][i] == pytest.approx(E[m].var(), rel=1e-7, abs=1e-12)
        assert r["bins"]["mean_en2"][i] == pytest.approx((EN[m] ** 2).mean(), rel=1e-9)
        assert r["bins"]["mean_cos"][i] == pytest.approx(COS[m].mean(), rel=1e-9, abs=1e-12)
    counts, _ = np.histogram(E, bins=hb, range=(lo, hi))
    assert np.array_equal(np.array(r["hist"]["counts"]), counts)
    assert r["hist"]["under"] == (E < lo).sum() and r["hist"]["over"] == (E > hi).sum()


def test_c_bin_edges_give_equal_counts():
    T = torch.randn(60, 500, generator=torch.Generator().manual_seed(1))
    edges = s41.c_bin_edges(T, 10)
    counts = torch.bincount(torch.bucketize(T.flatten(), edges), minlength=10)
    assert counts.numel() == 10 and (counts - 3000).abs().max() <= 2
    big = s41.c_bin_edges(torch.randn(1500, 1000, generator=torch.Generator().manual_seed(2)), 10, sample=200_000)
    assert torch.allclose(big, torch.distributions.Normal(0, 1).icdf(torch.linspace(0.1, 0.9, 9)), atol=0.02)


@pytest.mark.parametrize("variant", ["mse", "prod"])
def test_evaluate_matches_direct_computation(device, variant):
    d, b = 32, 2
    g = torch.Generator().manual_seed(5)
    X = (torch.randn(200, d, generator=g) * (torch.rand(200, 1, generator=g) + 0.5)).to(device)
    Y = (torch.randn(15, d, generator=g) * 2).to(device)
    T = Y @ X.T
    q = (TurboQuantMSE(TurboQuantMSEConfig(d=d, b=b, seed=1), device=device) if variant == "mse"
         else TurboQuantProd(TurboQuantProdConfig(d=d, b=b, seed=1), device=device))
    edges = s41.c_bin_edges(T, 5)
    out = s41.evaluate(q, X, Y, T, edges, (-1e3, 1e3), query_chunk=4)
    Xt = q.dequant(q.quant(X))
    # same 4-query chunks as evaluate: a float32 matmul over 15 rows can round differently from 4 rows on some CPUs
    E = torch.cat([Y[s:s + 4] @ Xt.T - T[s:s + 4] for s in range(0, Y.shape[0], 4)]).double().cpu()
    inv = 1 / (Y.norm(dim=1).double().cpu()[:, None] * X.norm(dim=1).double().cpu()[None, :])
    assert out["mean_error"] == pytest.approx(E.mean().item(), rel=1e-9, abs=1e-12)
    assert out["mean_en2"] == pytest.approx(((E * inv) ** 2).mean().item(), rel=1e-9)
    rel = (((X - Xt) ** 2).sum(1).double() / (X.norm(dim=1).double() ** 2)).mean().item()
    assert out["relative_mse"] == pytest.approx(rel, rel=1e-12)
    assert out["hist"]["under"] == out["hist"]["over"] == 0


# ---------------------------------------------------------------------------------- predictions
def test_residual_moments_consistency():
    m0 = s41.residual_moments(64, 0)
    assert m0["D"] == 1.0 and m0["V"] == 0.0
    for b in (1, 2, 3):
        m = s41.residual_moments(64, b, n_samples=40_000)
        assert m["D"] == pytest.approx(cb.solve_codebook(64, b).unit_mse, rel=1e-12)
        assert abs(m["D_mc"] - m["D"]) < 4.5 * m["D_mc_se"]
        assert m["V"] > 0 and m["V_se"] < 0.05 * m["V"]


def test_d4_reduces_to_d3_corollary_for_random_y():
    """E[cos²] = 1/d for y independent of x: g = D/d, so d·D_prod = (π/2 − 1/d)·D and mse gives D/d."""
    for d in (16, 128, 1536):
        for D, V in ((1.0, 0.0), (0.36, 2e-4), (0.03, 5e-5)):
            assert s41.g_second_moment(1 / d, d, D, V) == pytest.approx(D / d, rel=1e-12)
            mom = {"D": D, "V": V}
            assert d * s41.predict_prod(1 / d, d, mom) == pytest.approx((math.pi / 2 - 1 / d) * D, rel=1e-12)


def haar_batch(n, d, seed):
    g = torch.Generator().manual_seed(seed)
    Q, R = torch.linalg.qr(torch.randn(n, d, d, generator=g, dtype=torch.float64))
    return Q * torch.sign(torch.diagonal(R, dim1=-2, dim2=-1)).unsqueeze(-2)


@pytest.mark.parametrize("b", [1, 2])
@pytest.mark.parametrize("cos", [0.0, 0.6, 0.95])
def test_d4_brute_force_over_haar_rotations(b, cos):
    """D1 and D4 directly: for one fixed pair (x, y), average over 40,000 Haar rotations."""
    d, n = 12, 40_000
    g = torch.Generator().manual_seed(11)
    x = torch.randn(d, generator=g, dtype=torch.float64); x /= x.norm()
    z = torch.randn(d, generator=g, dtype=torch.float64); z -= (z @ x) * x; z /= z.norm()
    y = cos * x + math.sqrt(1 - cos * cos) * z
    P = haar_batch(n, d, seed=100 + b)
    u, v = P @ x, P @ y
    cent, bnd = cb.solve_codebook(d, b).to_torch(dtype=torch.float64)
    r = u - cent[torch.bucketize(u, bnd)]
    s = (v * r).sum(1)                                   # <y, r> in the rotated frame
    mom = s41.residual_moments(d, b, n_samples=400_000)
    se1 = s.std().item() / math.sqrt(n)
    assert abs(s.mean().item() - mom["D"] * cos) < 4.5 * se1          # E<y,r> = D·cos  (D1)
    s2 = s * s
    se2 = s2.std().item() / math.sqrt(n)
    pred = s41.g_second_moment(cos * cos, d, mom["D"], mom["V"])
    assert abs(s2.mean().item() - pred) < 4.5 * se2 + 4.5 * mom["V_se"]   # E<y,r>² = g  (D4)


def test_predictions_on_structured_data_end_to_end():
    """The report's checks in miniature: correlated, non-unit data; 150 quantizers per variant."""
    d, b, K = 64, 2, 150
    data = dd.synthetic_sample(d=d, n_db=300, n_q=20, seed=4)
    rng = np.random.default_rng(0)
    X = torch.from_numpy(data.db * rng.uniform(0.5, 2.0, (300, 1)).astype(np.float32))
    Y = torch.from_numpy(data.queries * 3.0)
    T = Y @ X.T
    edges = s41.c_bin_edges(T, 6)
    mom = {k: s41.residual_moments(d, k, n_samples=100_000) for k in (b - 1, b)}
    for variant in ("mse", "prod"):
        outs = []
        for s in range(K):
            q = (TurboQuantMSE(TurboQuantMSEConfig(d=d, b=b, seed=s)) if variant == "mse"
                 else TurboQuantProd(TurboQuantProdConfig(d=d, b=b, seed=s)))
            outs.append(s41.evaluate(q, X, Y, T, edges, (-50.0, 50.0)))
        en2 = np.array([o["mean_en2"] for o in outs])
        slope = np.array([o["slope"] for o in outs])
        cos2 = outs[0]["mean_cos2"]
        bcos = np.array(outs[0]["bins"]["mean_cos"]); bcos2 = np.array(outs[0]["bins"]["mean_cos2"])
        ben, ben2 = (np.array([o["bins"][k] for o in outs]) for k in ("mean_en", "mean_en2"))
        if variant == "mse":
            pred2 = s41.predict_mse(0.0, cos2, d, mom[b])[1]
            pslope, pben, pben2 = -mom[b]["D"], *s41.predict_mse(bcos, bcos2, d, mom[b])
        else:
            pred2 = s41.predict_prod(cos2, d, mom[b - 1])
            pslope, pben, pben2 = 0.0, np.zeros(6), s41.predict_prod(bcos2, d, mom[b - 1])
        se = lambda a: a.std(0, ddof=1) / math.sqrt(K)
        assert abs(en2.mean() - pred2) < 4.5 * se(en2) + 1e-3 * pred2, (variant, en2.mean(), pred2)
        assert abs(slope.mean() - pslope) < 4.5 * se(slope) + 1e-3 * mom[b]["D"], (variant, slope.mean())
        assert np.all(np.abs(ben.mean(0) - pben) < 5 * se(ben) + 1e-3 * np.abs(pben)), variant
        assert np.all(np.abs(ben2.mean(0) - pben2) < 5 * se(ben2) + 1e-3 * pben2), variant
