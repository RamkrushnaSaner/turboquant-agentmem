"""Stage 8a2 gate — the mean-removal extension (ASSUMPTIONS A28, not part of the paper), the diagnostics, and the
control model's plumbing; offline, with tiny stand-in models.

Checked: the extension is off by default and leaves the paper's path untouched; with it, the cache stores
μ + TurboQuant(x − μ) with μ the prompt's mean per layer and head, fixed after the prompt, with outliers ranked on
x − μ; the error equals Theorem 1 on x − μ, so a shared offset inflates the plain error by Σ‖x‖²/Σ‖x − μ‖² = 1/(1 − ρ)
(SPEC D5) and centring removes exactly that; on a toy attention problem the offset alone makes 4-bit keys lose the
needle and centring restores it; a model with a planted key bias shows the same amplification; the Qwen3 stand-in
(the control's architecture) works with the cache; chat-template options reach the template; the comparison with
Stage 8a's answers; the report's checks and pre-registered predictions.
"""
import json
import math

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")

from experiments import kvdiag, llm, niah                                   # noqa: E402
from experiments.standins import ByteTokenizer, add_key_bias, tiny_qwen2, tiny_qwen3   # noqa: E402
from turboquant import codebook as cb                                        # noqa: E402
from turboquant.kvcache import (KVCacheConfig, KVQuantSpec, TurboQuantKVCache, bits_per_token,  # noqa: E402
                                center_bits, expected_error, expected_error_ratio, select_outlier_channels)
from turboquant.quant_mse import TurboQuantMSE, TurboQuantMSEConfig          # noqa: E402
from turboquant.seeding import derive_seed                                   # noqa: E402

C35 = KVCacheConfig(KVQuantSpec(3, "mse", 64, 4, center=True), KVQuantSpec(3, "mse", 64, 4, center=True), name="3.5c")
D4 = cb.solve_codebook(128, 4).unit_mse


def offset_data(seed=0, offset=8.0, T=400, H=2, d=128):
    """x_t = μ + δ_t with ‖μ‖ = offset per head and ‖δ_t‖ ≈ 1."""
    g = torch.Generator().manual_seed(seed)
    mu = torch.randn(H, d, generator=g)
    mu = offset * mu / mu.norm(dim=-1, keepdim=True)
    return mu[None, :, None, :] + torch.randn(1, H, T, d, generator=g) / math.sqrt(d), mu


def mse_q(d, b, seed):
    return TurboQuantMSE(TurboQuantMSEConfig(d=d, b=b, seed=seed, norm_dtype=torch.float16))


@pytest.fixture(scope="module")
def prompt():
    tok = ByteTokenizer()
    return tok, llm.chat_ids(tok, "You answer briefly.", "Rotations spread outliers. " * 12, "cpu")


@pytest.fixture(scope="module")
def biased():
    return add_key_bias(tiny_qwen2())


# ---------------------------------------------------------------------------------- the extension
def test_extension_is_off_by_default_and_costs_no_per_token_bits():
    s = KVQuantSpec(2, "mse", 64, 3)
    assert s.center is False and "center" not in s.label(128)
    c = KVQuantSpec(2, "mse", 64, 3, center=True)
    assert c.label(128).endswith("+center") and c.avg_bits(128) == 2.5
    plain = KVCacheConfig(s, s)
    cent = KVCacheConfig(c, KVQuantSpec(2, "mse", 64, 3))
    assert bits_per_token(plain, 128) == bits_per_token(cent, 128)     # μ is stored once, not per token
    assert center_bits(cent, 128) == {"keys": 2048, "values": 0} and center_bits(plain, 128) == {"keys": 0, "values": 0}


@pytest.mark.parametrize("split", [False, True])
def test_centred_cache_stores_mean_plus_turboquant_of_the_residual(split):
    x, _ = offset_data(seed=1)
    x[..., [3, 70]] += torch.randn(1, 2, 400, 2) * 3                    # token-varying outlier channels
    spec = KVQuantSpec(3, "mse", 32, 4, center=True) if split else KVQuantSpec(3, "mse", center=True)
    cache = TurboQuantKVCache.create(KVCacheConfig(spec, None, seed=5))
    returned, _ = cache.update(x, x, 0)
    assert torch.equal(returned, x)                                      # prefill attention still exact
    mu = cache.centers[(0, "keys")]
    assert torch.allclose(mu, x.mean(dim=(0, 2)), atol=1e-6)
    r = x - mu[None, :, None, :]
    y = cache.layers[0].keys
    if not split:
        q = mse_q(128, 3, derive_seed(5, "kvcache", 0, "keys", "all"))
        assert torch.allclose(y, mu[None, :, None, :] + q.dequant(q.quant(r.reshape(-1, 128))).reshape(r.shape), atol=1e-5)
        return
    out = cache.outliers[(0, "keys")]
    assert torch.equal(out, select_outlier_channels(r, 32))             # ranked on what is quantized
    assert {3, 70} <= set(out[0].tolist())
    qo = mse_q(32, 4, derive_seed(5, "kvcache", 0, "keys", "outlier"))
    qr = mse_q(96, 3, derive_seed(5, "kvcache", 0, "keys", "regular"))
    for h in range(2):
        o = out[h]
        rest = torch.tensor(sorted(set(range(128)) - set(o.tolist())))
        assert torch.allclose(y[0, h][:, o], mu[h, o] + qo.dequant(qo.quant(r[0, h][:, o])), atol=1e-5)
        assert torch.allclose(y[0, h][:, rest], mu[h, rest] + qr.dequant(qr.quant(r[0, h][:, rest])), atol=1e-5)


def test_mean_is_fixed_by_the_prompt_and_used_for_generated_tokens():
    x, _ = offset_data(seed=2)
    cache = TurboQuantKVCache.create(KVCacheConfig(KVQuantSpec(4, center=True), KVQuantSpec(4, center=True), seed=1))
    cache.update(x, x, 0)
    mu_k, mu_v = cache.centers[(0, "keys")].clone(), cache.centers[(0, "values")].clone()
    new = x[:, :, :1] + 5.0                                              # a very different new token
    k, v = cache.update(new, new, 0)
    assert torch.equal(cache.centers[(0, "keys")], mu_k) and torch.equal(cache.centers[(0, "values")], mu_v)
    q = mse_q(128, 4, derive_seed(1, "kvcache", 0, "keys", "all"))
    ref = mu_k[None, :, None, :] + q.dequant(q.quant((new - mu_k[None, :, None, :]).reshape(-1, 128))).reshape(new.shape)
    assert torch.allclose(k[..., -1:, :], ref, atol=1e-5)               # attention sees the stored, centred token
    assert k.shape[-2] == 401


def test_mean_is_stored_in_the_cache_dtype():
    x, _ = offset_data(seed=3)
    cache = TurboQuantKVCache.create(KVCacheConfig(KVQuantSpec(4, center=True), None))
    cache.update(x.half(), x.half(), 0)
    mu = cache.centers[(0, "keys")]
    assert mu.dtype == torch.float32 and torch.equal(mu, mu.half().float())


def test_error_equals_theory_on_the_residual_and_the_offset_amplifies_the_plain_error():
    """20 independent quantizers: centred error = Theorem 1 on x − μ and plain error = Theorem 1 on x (both with an
    outlier split); without a split, plain / centred error = Σ‖x‖²/Σ‖x − μ‖² = 1/(1 − ρ) (SPEC D5)."""
    x, _ = offset_data(seed=4, offset=6.0)
    split_c, split_p = KVQuantSpec(3, "mse", 64, 4, center=True), KVQuantSpec(3, "mse", 64, 4)
    rc, rp, amp = [], [], []
    for s in range(20):
        cc = TurboQuantKVCache.create(KVCacheConfig(split_c, None, seed=s))
        cp = TurboQuantKVCache.create(KVCacheConfig(split_p, None, seed=s))
        cc.update(x, x, 0); cp.update(x, x, 0)
        ec = float(((x - cc.layers[0].keys) ** 2).sum())
        ep = float(((x - cp.layers[0].keys) ** 2).sum())
        rc.append(ec / expected_error(split_c, x, cc.outliers[(0, "keys")], cc.centers[(0, "keys")]))
        rp.append(ep / expected_error(split_p, x, cp.outliers[(0, "keys")]))
        assert math.isclose(expected_error(split_p, x, cp.outliers[(0, "keys")]),
                            expected_error_ratio(split_p, x, cp.outliers[(0, "keys")]) * float((x ** 2).sum()), rel_tol=1e-5)
        a = TurboQuantKVCache.create(KVCacheConfig(KVQuantSpec(4, center=True), None, seed=s))
        b = TurboQuantKVCache.create(KVCacheConfig(KVQuantSpec(4), None, seed=s))
        a.update(x, x, 0); b.update(x, x, 0)
        amp.append(float(((x - b.layers[0].keys) ** 2).sum()) / float(((x - a.layers[0].keys) ** 2).sum()))
    for r in (np.array(rc), np.array(rp)):
        assert abs(r.mean() - 1) < 4.5 * r.std(ddof=1) / math.sqrt(len(r)) + 0.01, r.mean()
    _, rho = kvdiag.offset_share(x)
    assert rho > 0.95
    assert abs(np.mean(amp) * (1 - rho) - 1) < 0.1, np.mean(amp)        # ≈ 1/(1 − ρ) ≈ 37 here
    with pytest.raises(ValueError):
        expected_error(KVQuantSpec(4, center=True), x)


def test_offset_share_and_relative_error():
    x, mu = offset_data(seed=5, offset=3.0)
    heads, pooled = kvdiag.offset_share(x)
    m = x.mean(dim=(0, 2))
    ref = (400 * (m ** 2).sum(-1)) / (x ** 2).sum(dim=(0, 2, 3))
    assert torch.allclose(heads, ref, atol=1e-6) and 0.85 < pooled < 0.95


def test_planted_key_bias_amplifies_the_error_and_centring_removes_it(biased, prompt):
    _, ids = prompt
    exact, _ = llm.prefill(biased, ids)
    geo = kvdiag.cache_geometry(exact)
    assert all(g["keys"]["rho"] > 0.9 for g in geo)                      # the planted offset dominates
    plain = TurboQuantKVCache.from_exact(exact, KVCacheConfig(KVQuantSpec(4), KVQuantSpec(4)))
    cent = TurboQuantKVCache.from_exact(exact, KVCacheConfig(KVQuantSpec(4, center=True), KVQuantSpec(4)))
    ep, ec = kvdiag.relative_error(exact, plain, "keys"), kvdiag.relative_error(exact, cent, "keys")
    assert abs(ep["vs_total"] / D4 - 1) < 0.15                           # Theorem 1 relative to the whole key
    assert ep["vs_varying"] > 8 * D4                                    # …but ×(1/(1 − ρ)) for the varying part
    assert abs(ec["vs_varying"] / D4 - 1) < 0.15                         # centring: back to D
    assert kvdiag.relative_error(exact, cent, "values") == kvdiag.relative_error(exact, plain, "values")


def needle_attention(seed, center, offset):
    """Toy attention: 2000 keys = offset μ (⟂ query, so exact attention ignores it) + token part; one needle key
    points at the query. Returns the attention weight on the needle with exact and with 4-bit keys."""
    d, T = 128, 2000
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(d, generator=g); q /= q.norm()
    delta = torch.randn(1, 1, T, d, generator=g) / math.sqrt(d)
    mu = torch.randn(d, generator=g); mu -= (mu @ q) * q
    mu = offset * mu / mu.norm()
    n = T // 2
    delta[0, 0, n] = 0.35 * q + 0.3 * delta[0, 0, n]
    K = mu + delta
    cache = TurboQuantKVCache.create(KVCacheConfig(KVQuantSpec(4, center=center), None, seed=seed))
    cache.update(K, K, 0)
    w = lambda KK: float(torch.softmax(30.0 * (KK[0, 0] @ q), 0)[n])
    return w(K), w(cache.layers[0].keys)


def test_mechanism_offset_makes_4bit_keys_lose_the_needle_and_centring_restores_it():
    seeds = range(16)                                                     # offset ‖μ‖ = 12 ≫ ‖δ‖ ≈ 1 (ρ ≈ 0.99)
    ex, plain = np.array([needle_attention(s, False, 12.0) for s in seeds]).T
    _, cent = np.array([needle_attention(s, True, 12.0) for s in seeds]).T
    _, no_off = np.array([needle_attention(s, False, 0.0) for s in seeds]).T
    assert plain.mean() < 0.4 * ex.mean()                                 # same exact attention, needle lost (≈ 0.15×)
    assert cent.mean() > 0.8 * ex.mean()                                  # ≈ 0.95×
    assert no_off.mean() > 0.8 * ex.mean()                                # without the offset plain 4-bit is fine (≈ 0.92×)


def test_centred_quantization_after_prefill_equals_quantized_prefill(biased, prompt):
    tok, ids = prompt
    exact, first = llm.prefill(biased, ids)
    a = TurboQuantKVCache.from_exact(exact, C35)
    b = TurboQuantKVCache.create(C35)
    with torch.no_grad():
        biased(input_ids=ids, cache=b, use_cache=True)
    assert a.centers.keys() == b.centers.keys() and all(torch.equal(a.centers[k], b.centers[k]) for k in a.centers)
    for x, y in zip(a.layers, b.layers):
        assert torch.equal(x.keys, y.keys) and torch.equal(x.values, y.values)
    assert llm.decode(biased, a, first, 8, [tok.eos_token_id]) == llm.decode(biased, b, first, 8, [tok.eos_token_id])


# ---------------------------------------------------------------------------------- the control architecture
def test_qwen3_standin_works_with_the_cache(prompt):
    tok, ids = prompt
    m = tiny_qwen3()
    exact, first = llm.prefill(m, ids)
    ours = llm.decode(m, llm.copy_cache(exact), first, 16, [tok.eos_token_id])
    ref = m.generate(ids, max_new_tokens=16, do_sample=False)[0, ids.shape[1]:].tolist()
    assert ours == ref[: len(ours)]
    with torch.no_grad():
        plain = m(input_ids=ids).logits
        q = TurboQuantKVCache.create(C35)
        assert torch.equal(m(input_ids=ids, cache=q, use_cache=True).logits, plain)   # prefill exact
    assert len(q.layers) == 2 and len(q.centers) == 4
    th = kvdiag.theory_check(exact, KVCacheConfig(KVQuantSpec(3, "mse", 64, 4), KVQuantSpec(3, "mse", 64, 4)))
    assert th["n"] == 4 and 0.8 < th["mean_ratio"] < 1.2


class RecordingTokenizer(ByteTokenizer):
    def __init__(self):
        self.seen = []

    def apply_chat_template(self, messages, add_generation_prompt=True, return_tensors=None, return_dict=False, **kw):
        self.seen.append(kw)
        return super().apply_chat_template(messages, add_generation_prompt, return_tensors, return_dict)


def test_chat_options_reach_the_template(tmp_path, prompt):
    tok = RecordingTokenizer()
    llm.chat_ids(tok, "s", "u", "cpu", enable_thinking=False)
    assert tok.seen[-1] == {"enable_thinking": False}
    cfgs = [KVCacheConfig(None, None, name="full")]
    hay = " ".join(f"Essay sentence {i} is about building things people want." for i in range(300))
    rows = niah.run_niah(tiny_qwen3(), tok, hay, cfgs, (600,), (0,), str(tmp_path / "n.jsonl"), "v", 3,
                         log=lambda *a: None, chat_kwargs={"enable_thinking": False})
    assert len(rows) == 1 and tok.seen[-1] == {"enable_thinking": False}
    niah.run_niah(tiny_qwen3(), tok, hay, cfgs, (600,), (50,), str(tmp_path / "m.jsonl"), "v", 3, log=lambda *a: None)
    assert tok.seen[-1] == {}                                             # Stage 8a's call: unchanged


def test_comparison_with_stage8a_answers(tmp_path):
    p = tmp_path / "niah.jsonl"
    old = [{"version": "h1-aa8e7253", "length": 4000, "depth": 0, "config": "full", "response": "A"},
           {"version": "h1-aa8e7253", "length": 4000, "depth": 0, "config": "4b", "response": "B"},
           {"version": "h2-aa8e7253", "length": 4000, "depth": 0, "config": "4b", "response": "C"},   # last one counts
           {"version": "h1-otherrev", "length": 8000, "depth": 0, "config": "full", "response": "X"},
           {"version": "h1-aa8e7253", "length": 8000, "depth": 11, "config": "full", "response": "Z"}]
    p.write_text("".join(json.dumps(r) + "\n" for r in old) + '{"version": "cut off')
    rows = [{"length": 4000, "depth": 0, "config": "full", "response": "A"},
            {"length": 4000, "depth": 0, "config": "4b", "response": "C"},
            {"length": 8000, "depth": 0, "config": "full", "response": "Y"},      # other revision: not compared
            {"length": 4000, "depth": 0, "config": "4b Kc", "response": "Q"}]     # new configuration
    r = kvdiag.compare_with_previous(rows, str(p), "-aa8e7253")
    assert r == {"available": True, "path": str(p), "shared": 2, "identical": 2, "fraction": 1.0, "configs": ["4b", "full"]}
    rows[1]["response"] = "B"
    assert kvdiag.compare_with_previous(rows, str(p), "-aa8e7253")["identical"] == 1
    assert kvdiag.compare_with_previous(rows, str(p), None)["shared"] == 3
    assert kvdiag.compare_with_previous(rows, str(tmp_path / "none.jsonl"), None)["available"] is False


# ---------------------------------------------------------------------------------- the report's logic
def fake_run(primary, control, rho_k=(0.9, 0.2), rho_v=(0.1, 0.1)):
    from experiments import stage8a2_report as S
    cfgs = S.configs()

    def model(rec, lengths, rk, rv, label):
        rows = [{"length": L, "depth": p, "config": c.name, "recall": rec[c.name], "response": "r"}
                for L in lengths for p in S.DEPTHS for c in cfgs]
        geo = [{"layer": i, "keys": {"rho": rk}, "values": {"rho": rv}} for i in range(4)]
        th = {n: {"n": 8, "mean_ratio": 1.0, "allowed": 0.02, "min": 0.9, "max": 1.1} for n in S.CHECK_CFGS}
        return {"label": label, "lengths": list(lengths), "niah": rows, "geometry": geo, "theory": th,
                "plumbing": {"copy_equals_exact": True, "centered_direct_vs_from_exact_maxdiff": 0.0, "centers_equal": True},
                "prompt": {"thinking_disabled": None}}
    return {"configs": [c.name for c in cfgs], "depths": list(S.DEPTHS),
            "fp16_control": {"top1_agreement": 1.0, "fp16_finite": True, "positions": 10, "max_rel_logit_diff": 0.0},
            "models": {S.PRIMARY: model(primary, (4000, 8000), rho_k[0], rho_v[0], "Qwen2.5-3B"),
                       S.CONTROL: model(control, (4000,), rho_k[1], rho_v[1], "Qwen3-1.7B (control)")},
            "regression": {"available": False, "path": "x"},
            "bits": {c.name: bits_per_token(c, 128) for c in cfgs},
            "center_bits": {c.name: center_bits(c, 128) for c in cfgs}}


def test_report_checks_and_predictions():
    from experiments import stage8a2_report as S
    names = [c.name for c in S.configs()]
    good = {n: 1.0 for n in names}
    hypo = {**good, "4b K mse/V mse": 0.6, "4b K only": 0.55, "3.5b 64/64 Kmse/Vmse": 0.4, "2.5b 64/64 Kmse/Vmse": 0.2}
    R = fake_run(hypo, good)
    checks = S.build_checks(R)
    assert all(c["pass"] for c in checks), [c for c in checks if not c["pass"]]
    assert len(checks) == 1 + 2 * (3 + len(S.CHECK_CFGS)) + 2              # L4; per model; Stage 8a; bits
    assert [p["supported"] for p in S.predictions(R)] == [True, True, True, True]
    # values-caused failure, no offset, no rescue, control failing → every prediction rejected
    bad = {**good, "4b V only": 0.5, "4b KcVc": 0.6, "3.5b 64/64 KcVc": 0.6}
    R2 = fake_run(bad, {**good, "4b K mse/V mse": 0.5}, rho_k=(0.3, 0.4))
    assert [p["supported"] for p in S.predictions(R2)] == [False, False, False, False]
    # an incomplete grid and a wrong bit count fail the gate
    R["models"][S.CONTROL]["niah"].pop()
    R["bits"]["4b Kc"] = bits_per_token(KVCacheConfig(KVQuantSpec(3), KVQuantSpec(3)), 128)
    failed = {c["check"] for c in S.build_checks(R) if not c["pass"]}
    assert failed == {"Qwen3-1.7B: Needle-In-A-Haystack grid complete",
                      "bits per coordinate (index) and one-off mean storage as configured"}
    assert S.EXPECTED_BITS.keys() == set(names)


def test_standin_tokenizer_renders_the_non_thinking_prompt_like_qwen3():
    tok = ByteTokenizer()
    msgs = [{"role": "user", "content": "hi"}]
    plain = tok.decode(tok.apply_chat_template(msgs), skip_special_tokens=False)
    off = tok.decode(tok.apply_chat_template(msgs, enable_thinking=False), skip_special_tokens=False)
    assert plain.endswith("assistant\n") and off == plain + "<think>\n\n</think>\n\n"


def test_report_stops_early_if_the_control_would_think_first(prompt):
    """If the chat template ignored enable_thinking=False, the run stops before spending time on the needle test."""
    from experiments import stage8a2_report as S
    hay = " ".join(f"Essay sentence {i} is about building things people want." for i in range(300))
    with pytest.raises(RuntimeError, match="non-thinking"):
        S.diagnose(S.CONTROL, tiny_qwen3(), RecordingTokenizer(), hay, S.configs()[:1], (600,), (0,), 2,
                   {"enable_thinking": False}, True, log=lambda *a: None)
