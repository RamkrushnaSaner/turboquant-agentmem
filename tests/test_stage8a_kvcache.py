"""Stage 8a gate — the TurboQuant KV cache and the Needle-In-A-Haystack construction.

Offline: a tiny randomly initialised Qwen2 model with the real head dimension (128) and a byte-level tokenizer
stand in for Qwen2.5-3B-Instruct. Checked: the outlier split is two independent TurboQuant instances on the
right channels (QJL rule); prefill attention is exact and the stored cache is quantized; every generated token
is quantized on insertion and attended to quantized; an exact copy reproduces normal greedy generation;
quantizing after an exact prefill is identical to prefilling into the quantized cache; the error on the cached
vectors matches Theorem 1 / SPEC D3 per part; bit accounting; Fu et al.'s needle insertion and the scores.
"""
import hashlib
import math
import os

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")

from experiments import llm, niah                                     # noqa: E402
from experiments.standins import ByteTokenizer, tiny_qwen2             # noqa: E402
from turboquant.kvcache import (KVCacheConfig, KVQuantSpec, TurboQuantKVCache, bits_per_token,  # noqa: E402
                                expected_error_ratio, select_outlier_channels)
from turboquant.quant_mse import TurboQuantMSE, TurboQuantMSEConfig    # noqa: E402
from turboquant.quant_prod import TurboQuantProd, TurboQuantProdConfig  # noqa: E402
from turboquant.seeding import derive_seed                             # noqa: E402

SPLIT = KVCacheConfig(KVQuantSpec(2, "prod", 64, 3), KVQuantSpec(2, "mse", 64, 3), name="2.5")


@pytest.fixture(scope="module")
def model():
    return tiny_qwen2()


@pytest.fixture(scope="module")
def prompt():
    tok = ByteTokenizer()
    return tok, llm.chat_ids(tok, "You answer briefly.", "Rotations spread outliers. " * 6, "cpu")


def test_bits_accounting():
    assert KVQuantSpec(2, "mse", 64, 3).avg_bits(128) == 2.5
    assert KVQuantSpec(2, "mse", 32, 3).avg_bits(128) == 2.25          # the paper's literal split (E1)
    assert KVQuantSpec(3, "mse", 64, 4).avg_bits(128) == 3.5
    b = bits_per_token(KVCacheConfig(KVQuantSpec(2, "mse", 64, 3), KVQuantSpec(2, "prod", 64, 3)), 128)
    assert b["keys"] == {"index": 320, "total": 320 + 2 * 16}          # two parts → two norms
    assert b["values"] == {"index": 320, "total": 320 + 4 * 16}        # prod: a norm and a γ per part
    assert b["per_coordinate_index"] == 2.5
    full = bits_per_token(KVCacheConfig(None, None), 128)
    assert full["compression_vs_fp16"] == 1.0
    with pytest.raises(ValueError):
        KVQuantSpec(2, "mse", 32)


def test_outlier_channels_are_top_mean_magnitude_per_head():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(2, 3, 50, 128, generator=g)
    x[:, 1, :, [5, 77, 100]] *= 20
    idx = select_outlier_channels(x, 8)
    ref = x.abs().mean(dim=(0, 2)).topk(8, dim=-1).indices.sort(-1).values
    assert torch.equal(idx, ref) and idx.shape == (3, 8)
    assert {5, 77, 100} <= set(idx[1].tolist())


@pytest.mark.parametrize("variant", ["mse", "prod"])
def test_split_is_two_independent_turboquant_instances(variant):
    cfg = KVCacheConfig(KVQuantSpec(2, variant, 32, 3), None, seed=4)
    cache = TurboQuantKVCache.create(cfg)
    g = torch.Generator().manual_seed(1)
    x = torch.randn(1, 2, 40, 128, generator=g)
    cache.outliers[(3, "keys")] = select_outlier_channels(x, 32)
    y = cache.quantize(x, 3, "keys")
    out = cache.outliers[(3, "keys")]
    make = ((lambda d, b, s: TurboQuantMSE(TurboQuantMSEConfig(d=d, b=b, seed=s, norm_dtype=torch.float16)))
            if variant == "mse" else
            (lambda d, b, s: TurboQuantProd(TurboQuantProdConfig(d=d, b=b, seed=s, norm_dtype=torch.float16))))
    for h in range(2):
        o = out[h]
        r = torch.tensor(sorted(set(range(128)) - set(o.tolist())))
        qo = make(32, 3, derive_seed(4, "kvcache", 3, "keys", "outlier"))
        qr = make(96, 2, derive_seed(4, "kvcache", 3, "keys", "regular"))
        assert torch.allclose(y[0, h][:, o], qo.dequant(qo.quant(x[0, h][:, o])), atol=1e-6)
        assert torch.allclose(y[0, h][:, r], qr.dequant(qr.quant(x[0, h][:, r])), atol=1e-6)


def test_exact_copy_reproduces_normal_greedy_generation(model, prompt):
    tok, ids = prompt
    exact, first = llm.prefill(model, ids)
    ours = llm.decode(model, llm.copy_cache(exact), first, 24, [tok.eos_token_id])
    ref = model.generate(ids, max_new_tokens=24, do_sample=False)[0, ids.shape[1]:].tolist()
    assert ours == ref[: len(ours)]


def test_prefill_attention_exact_and_cache_quantized(model, prompt):
    _, ids = prompt
    with torch.no_grad():
        ref = model(input_ids=ids).logits
        cache = TurboQuantKVCache.create(SPLIT)
        out = model(input_ids=ids, cache=cache, use_cache=True).logits
    assert torch.equal(out, ref)                                        # prompt attention used exact K/V
    exact, _ = llm.prefill(model, ids)
    for i, (le, lq) in enumerate(zip(exact.layers, cache.layers)):
        assert not torch.equal(le.keys, lq.keys)
        assert torch.equal(lq.keys, cache.quantize(le.keys, i, "keys"))
        assert torch.equal(lq.values, cache.quantize(le.values, i, "values"))


def test_generated_tokens_quantized_on_insertion_and_attended_quantized(model, prompt):
    tok, ids = prompt
    exact, first = llm.prefill(model, ids)
    cache = TurboQuantKVCache.from_exact(exact, SPLIT)
    calls, returned = [], []
    real_q, real_u = cache.quantize, cache.update

    def spy_q(x, layer, kind):
        y = real_q(x, layer, kind)
        calls.append((layer, kind, x.shape[-2], y))
        return y

    def spy_u(k, v, layer, *a, **kw):
        out = real_u(k, v, layer, *a, **kw)
        returned.append((layer, out[0]))
        return out

    cache.quantize, cache.update = spy_q, spy_u
    n = 6
    toks = llm.decode(model, cache, first, n, [-1])
    assert len(toks) == n
    L = len(cache.layers)
    assert len(calls) == (n - 1) * L * 2 and all(c[2] == 1 for c in calls)   # one new token per step
    for layer, keys in returned:
        assert torch.equal(keys, cache.layers[layer].keys[..., : keys.shape[-2], :])  # what attention saw = stored
    assert cache.quantized_tokens[0] == ids.shape[1] + n - 1
    last_k = [c[3] for c in calls if c[0] == 0 and c[1] == "keys"][-1]
    assert torch.equal(cache.layers[0].keys[..., -1:, :], last_k)


def test_quantize_after_exact_prefill_equals_quantized_prefill(model, prompt):
    tok, ids = prompt
    exact, first = llm.prefill(model, ids)
    a = TurboQuantKVCache.from_exact(exact, SPLIT)
    b = TurboQuantKVCache.create(SPLIT)
    with torch.no_grad():
        model(input_ids=ids, cache=b, use_cache=True)
    for x, y in zip(a.layers, b.layers):
        assert torch.equal(x.keys, y.keys) and torch.equal(x.values, y.values)
    assert llm.decode(model, a, first, 10, [tok.eos_token_id]) == llm.decode(model, b, first, 10, [tok.eos_token_id])


@pytest.mark.parametrize("cfg", [KVCacheConfig(KVQuantSpec(2, "mse", 64, 3), KVQuantSpec(3, "mse")),
                                 KVCacheConfig(KVQuantSpec(2, "prod", 32, 3), KVQuantSpec(2, "prod"))])
def test_cached_vector_error_matches_theory(cfg):
    """Σ‖x − x̃‖²/Σ‖x‖² = Σ_parts D_part·‖x_part‖² / Σ‖x‖² (Theorem 1; SPEC D3 for prod), averaged over
    20 independent quantizers (seeds); heavy outlier channels included."""
    g = torch.Generator().manual_seed(2)
    x = torch.randn(1, 2, 600, 128, generator=g)
    x[..., [3, 50, 90, 91]] *= 8
    for kind, spec in (("keys", cfg.keys), ("values", cfg.values)):
        ratios = []
        for s in range(20):
            c = TurboQuantKVCache.create(KVCacheConfig(cfg.keys, cfg.values, seed=s))
            if spec.n_outlier:
                c.outliers[(0, kind)] = select_outlier_channels(x, spec.n_outlier)
            y = c.quantize(x, 0, kind)
            meas = ((x - y) ** 2).sum() / (x ** 2).sum()
            ratios.append(float(meas) / expected_error_ratio(spec, x, c.outliers.get((0, kind))))
        r = np.array(ratios)
        assert abs(r.mean() - 1) < 4.5 * r.std(ddof=1) / math.sqrt(len(r)) + 0.01, (kind, r.mean())


# ---------------------------------------------------------------------------------- Needle-In-A-Haystack
HAY = " ".join(f"Essay sentence {i} is about building things people want." for i in range(300))


@pytest.mark.parametrize("depth", [0, 11, 50, 89, 100])
def test_needle_insertion_follows_fu_et_al(depth):
    tok = ByteTokenizer()
    L = 2000
    ctx = niah.build_context(tok, HAY, L, depth)
    ids = tok.encode(ctx)
    assert len(ids) == L - niah.BUFFER                        # trimmed to the target, needle included
    assert ctx.count(niah.NEEDLE) == 1
    at = ctx.index(niah.NEEDLE)
    if depth == 100:
        assert ctx.endswith(niah.NEEDLE)
    elif depth == 0:
        assert at == 0
    else:
        assert ctx[at - 1] == "."                             # moved back to a sentence end
        target = int((L - niah.BUFFER - len(tok.encode(niah.NEEDLE))) * depth / 100)
        assert 0 <= target - at < 80                          # within one sentence of the requested depth


def test_messages_and_score():
    m = niah.build_messages("CTX")
    assert m[0] == {"role": "system", "content": "You are a helpful AI bot that answers questions for a user. "
                                                 "Keep your response short and direct"}
    assert m[1]["content"] == "CTX" and m[2]["content"].startswith("What is the best thing to do in San Francisco? ")
    assert "100% sure" in m[2]["content"]
    perfect = niah.score("The best thing to do in San Francisco is eat a sandwich and sit in Dolores Park on a sunny day.")
    assert perfect["recall"] == 1.0 and perfect["fmeasure"] == 1.0
    part = niah.score("Eat a sandwich in Dolores Park.")
    assert 0 < part["recall"] < 1 and part["fmeasure"] > part["recall"]
    assert niah.score("I don't know.")["recall"] < 0.1


def test_haystack_download_and_cache(tmp_path):
    src = tmp_path / "essays"; src.mkdir()
    for n, t in (("a", "First essay. "), ("b", "Second essay. ")):
        (src / f"{n}.txt").write_text(t)
    cache = str(tmp_path / "cache")
    h = niah.load_haystack(cache, base_url="file://" + str(src) + "/", names=["b", "a"], log=lambda *a: None)
    assert h["text"] == "Second essay. First essay. " and h["files"] == 2
    assert h["sha256"] == hashlib.sha256(h["text"].encode()).hexdigest()
    again = niah.load_haystack(cache, base_url="http://invalid.invalid/", names=["b", "a"], log=lambda *a: None)
    assert again["text"] == h["text"]                       # cached: no network
    path = [p for p in os.listdir(cache) if p.endswith(".txt")][0]
    (tmp_path / "cache" / path).write_text("tampered")
    with pytest.raises(ValueError, match="checksum"):
        niah.load_haystack(cache, names=["b", "a"], log=lambda *a: None)


# ---------------------------------------------------------------------------------- sync-free path
@pytest.mark.parametrize("variant", ["mse", "prod"])
@pytest.mark.parametrize("d,b", [(32, 3), (64, 2), (96, 2), (128, 1), (128, 4)])
def test_fast_path_is_bit_identical_to_the_quantizer(variant, d, b, device):
    from turboquant.kvcache import _FastQDQ
    for n, chunk in ((1, 1 << 24), (300, 1 << 24), (300, d * 37)):
        Q = TurboQuantMSE if variant == "mse" else TurboQuantProd
        C = TurboQuantMSEConfig if variant == "mse" else TurboQuantProdConfig
        q = Q(C(d=d, b=b, seed=7, norm_dtype=torch.float16, max_chunk_elements=chunk), device=device)
        x = torch.randn(n, d, generator=torch.Generator().manual_seed(n)).to(device) * 4
        if n > 3:
            x[1] = 0                                                       # zero vector (A5)
        bad = torch.zeros((), dtype=torch.bool, device=device)
        assert torch.equal(_FastQDQ(q, torch.float16)(x, bad), q.dequant(q.quant(x)))
        assert not bool(bad)


def test_norm_checks_are_deferred_not_dropped():
    cache = TurboQuantKVCache.create(KVCacheConfig(KVQuantSpec(2, "mse"), None))
    ok = torch.randn(1, 1, 3, 128)
    cache.update(ok, ok, 0)                                                # fine
    cache.verify()
    big = torch.full((1, 1, 1, 128), 1e4)                                  # norm 1.1e5 > fp16 max 65504
    cache.update(big, big, 0)                                              # no error yet (no GPU sync)
    with pytest.raises(ValueError, match="range"):
        cache.verify()
    nan = torch.full((1, 1, 1, 128), float("nan"))
    c2 = TurboQuantKVCache.create(KVCacheConfig(KVQuantSpec(2, "prod"), None))
    c2.update(ok, ok, 0); c2.update(nan, nan, 0)
    with pytest.raises(ValueError):
        c2.verify()


def test_resume_carries_over_earlier_answers_only_if_recomputation_agrees(tmp_path, model):
    import json
    from experiments.niah import run_niah
    tok = ByteTokenizer()
    cfgs = [KVCacheConfig(None, None, name="full"), KVCacheConfig(KVQuantSpec(2, "mse"), KVQuantSpec(2, "mse"), name="2b")]
    path = str(tmp_path / "niah.jsonl")
    quiet = lambda *a: None
    first = run_niah(model, tok, HAY, cfgs, (600,), (0, 50, 100), path, "old-rev1234", 4, log=quiet)
    assert len(first) == 6
    msgs = []
    again = run_niah(model, tok, HAY, cfgs, (600,), (0, 50, 100), path, "new-rev1234", 4, log=msgs.append)
    assert any("identical → carried over" in m for m in msgs), msgs
    assert len(again) == 6 and all(r["version"] == "new-rev1234" for r in again)
    # a changed earlier answer is detected and everything is recomputed
    with open(path) as f:
        rows = [json.loads(l) for l in f]
    for r in rows:
        r["version"] = "older-rev1234"; r["response"] += " (tampered)"
    with open(path, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    msgs = []
    third = run_niah(model, tok, HAY, cfgs, (600,), (0, 50, 100), path, "newer-rev1234", 4, log=msgs.append)
    assert any("DIFFERENT → all recomputed" in m for m in msgs)
    assert len(third) == 6 and not any("tampered" in r["response"] for r in third)
    # another model revision is never carried over
    msgs = []
    run_niah(model, tok, HAY, cfgs, (600,), (0,), path, "x-otherrev", 4, log=msgs.append)
    assert not any("earlier code version" in m for m in msgs)
