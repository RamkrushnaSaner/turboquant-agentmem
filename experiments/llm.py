"""Language-model plumbing for Stage 8: loading, the fp16 sanity check (ASSUMPTIONS L4) and greedy decoding
with an exact prefill followed by a (possibly quantized) cache.

Model (ASSUMPTIONS L1, decided with the user): Qwen/Qwen2.5-3B-Instruct, pinned revision, run in fp16
(the T4 has no native bf16). Same attention geometry as the paper's Llama-3.1-8B (head_dim 128, GQA);
36 layers, 2 KV heads, 32,768-token context.
"""
from __future__ import annotations

import time

import torch

from turboquant.kvcache import KVCacheConfig, TurboQuantKVCache

MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
MODEL_REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
# Stage 8a2 control model (ASSUMPTIONS L5): same family and head_dim, but no bias in the key/value projections
# (Qwen3 replaced it with a per-head RMSNorm of q and k). Apache-2.0, no licence step. Non-thinking mode.
CONTROL_ID = "Qwen/Qwen3-1.7B"
CONTROL_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
CONTROL_CHAT = {"enable_thinking": False}


def load_model(model_id: str = MODEL_ID, revision: str = MODEL_REVISION, dtype=torch.float16, device="cuda"):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    return _from_pretrained(model_id, revision, dtype, device), tok


def _from_pretrained(model_id, revision, dtype, device):
    """Load straight onto the GPU when possible (an fp32 copy of a 3B model would not fit in Colab's CPU RAM)."""
    from transformers import AutoModelForCausalLM

    kw = dict(revision=revision, dtype=dtype, attn_implementation="sdpa")
    try:
        m = AutoModelForCausalLM.from_pretrained(model_id, device_map=str(device), **kw)
    except (ImportError, ValueError):
        m = AutoModelForCausalLM.from_pretrained(model_id, **kw).to(device)
    return m.eval()


def chat_ids(tok, system: str, user: str, device, **chat_kwargs) -> torch.Tensor:
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=False,
                                  **chat_kwargs)
    if isinstance(ids, dict) or hasattr(ids, "input_ids"):
        ids = ids["input_ids"]
    return torch.as_tensor(ids).to(device)


@torch.no_grad()
def prefill(model, input_ids: torch.Tensor, banned_first=()):
    """Exact forward over the prompt. Returns (exact DynamicCache, first generated token (1, 1)). `banned_first`:
    token ids the first token may not be (LongBench's samsum: generate's min_length bans its stop tokens)."""
    from transformers import DynamicCache

    cache = DynamicCache()
    out = model(input_ids=input_ids, cache=cache, use_cache=True, logits_to_keep=1)
    if not bool(torch.isfinite(out.logits).all()):
        raise FloatingPointError("non-finite logits after the prefill (fp16 overflow?)")
    logits = out.logits[:, -1]
    if banned_first:
        logits = logits.clone()
        logits[:, list(banned_first)] = float("-inf")
    return cache, logits.argmax(-1, keepdim=True)


@torch.no_grad()
def decode(model, cache, first_token: torch.Tensor, max_new_tokens: int, eos_ids) -> list:
    """Greedy decoding from `first_token`, appending to `cache` (exact or TurboQuant)."""
    eos = set(int(e) for e in eos_ids)
    tokens = [int(first_token)]
    tok = first_token
    while len(tokens) < max_new_tokens and tokens[-1] not in eos:
        out = model(input_ids=tok, cache=cache, use_cache=True)
        logits = out.logits[:, -1]
        if not bool(torch.isfinite(logits).all()):
            raise FloatingPointError("non-finite logits while decoding (fp16 overflow?)")
        tok = logits.argmax(-1, keepdim=True)
        tokens.append(int(tok))
    if hasattr(cache, "verify"):
        cache.verify()                      # one check of every stored norm of this answer (A4)
    return tokens


GiB = 2 ** 30
BUILD_LAYERS = 10            # building a compressed layer needs ≈ 7.5 × one layer's K+V in temporaries (measured)
RESERVE = GiB // 2           # decoding: logits, the growing cache's copies, allocator slack


def free_memory() -> None:
    import gc

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def gpu_room() -> int | None:
    """Bytes the GPU can still give PyTorch: free on the device + reserved by PyTorch but unused. None without CUDA."""
    if not torch.cuda.is_available():
        return None
    free, _ = torch.cuda.mem_get_info()
    return int(free + torch.cuda.memory_reserved() - torch.cuda.memory_allocated())


class ExactStore:
    """The exact cache of one prompt — the source of every configuration's cache (A25: exact prefill, then each
    configuration decodes from its own cache built from it).

    On a small GPU (a T4) the model plus two caches of a 32k-token prompt do not fit, so the exact cache can be moved
    to CPU RAM after the prefill ("offloaded") and each configuration's cache is built on the GPU one layer at a
    time. The built caches are identical either way (same values, same code; tests): only where the exact copy waits
    differs. `offload="auto"` decides from the GPU memory left; on out-of-memory while building or decoding, the
    store offloads and retries that answer once."""

    def __init__(self, cache, device):
        self.device = torch.device(device)
        self.layers = [(i, l.keys, l.values) for i, l in enumerate(cache.layers)
                       if getattr(l, "keys", None) is not None and l.is_initialized]
        self.offloaded = False
        self.retried = 0

    @classmethod
    def prefill(cls, model, input_ids, banned_first=(), max_new: int = 0, offload="auto"):
        """Exact prefill → (store, first token). offload: "auto", True or False."""
        cache, first = prefill(model, input_ids, banned_first=banned_first)
        store = cls(cache, input_ids.device)
        del cache
        if offload is True or (offload == "auto" and store.needs_offload(max_new, gpu_room())):
            store.offload()
        return store, first

    @property
    def nbytes(self) -> int:
        return sum(k.numel() * k.element_size() + v.numel() * v.element_size() for _, k, v in self.layers)

    @property
    def tokens(self) -> int:
        return int(self.layers[0][1].shape[-2]) if self.layers else 0

    def needs_offload(self, max_new: int, room: int | None) -> bool:
        """True if a second cache (with `max_new` more tokens) and its build temporaries would not fit in `room`."""
        if room is None or self.device.type != "cuda" or not self.layers:
            return False
        per_layer = self.nbytes / len(self.layers)
        need = self.nbytes * (1 + max_new / max(1, self.tokens)) + BUILD_LAYERS * per_layer + RESERVE
        return need > room

    def offload(self) -> None:
        if not self.offloaded:
            self.layers = [(i, k.to("cpu", copy=True), v.to("cpu", copy=True)) for i, k, v in self.layers]
            self.offloaded = True
            free_memory()

    def build(self, cfg: KVCacheConfig):
        """The cache of configuration `cfg` on the device = TurboQuantKVCache.from_exact(exact, cfg)."""
        new = TurboQuantKVCache.create(cfg)
        for i, k, v in self.layers:
            new.update(k.to(self.device), v.to(self.device), i)
        new.verify()
        return new

    def answer(self, model, cfg: KVCacheConfig, first, max_new: int, eos) -> list:
        """Build `cfg`'s cache, decode greedily, free it. If the GPU runs out of memory, offload and retry once."""
        try:
            return self._answer(model, cfg, first, max_new, eos)
        except torch.OutOfMemoryError:
            if self.offloaded:
                raise
        free_memory()                       # outside the except block: the failed attempt's tensors are released
        self.retried += 1
        self.offload()
        return self._answer(model, cfg, first, max_new, eos)

    def _answer(self, model, cfg, first, max_new, eos) -> list:
        cache = None
        try:
            cache = self.build(cfg)
            return decode(model, cache, first, max_new, eos)
        finally:
            del cache


@torch.no_grad()
def fp16_vs_fp32(load, tok, prompts: list, device, chat_kwargs=None, log=print) -> dict:
    """L4 (ASSUMPTIONS): the same short prompts with the model in fp32 and in fp16 (`load(dtype)` returns it);
    next-token agreement over all prompt positions and the largest relative logit difference."""
    res = {}
    for dtype in (torch.float32, torch.float16):
        t = time.time()
        m = load(dtype)
        with torch.no_grad():
            res[str(dtype)] = [m(input_ids=chat_ids(tok, "You are a helpful assistant.", p, device,
                                                    **(chat_kwargs or {}))).logits[0].float().cpu() for p in prompts]
        del m
        free_memory()
        log(f"  {dtype}: {time.time() - t:.0f} s")
    a, b = res["torch.float32"], res["torch.float16"]
    agree = sum(int((x.argmax(-1) == y.argmax(-1)).sum()) for x, y in zip(a, b))
    total = sum(x.shape[0] for x in a)
    return {"positions": total, "top1_agreement": agree / total,
            "fp16_finite": all(bool(torch.isfinite(y).all()) for y in b),
            "max_rel_logit_diff": max(float((x - y).abs().max() / x.abs().max()) for x, y in zip(a, b))}


def copy_cache(exact):
    """Independent copy of an exact cache (decoding appends to it)."""
    return TurboQuantKVCache.from_exact(exact, KVCacheConfig(keys=None, values=None, name="full"))


@torch.no_grad()
def fp16_sanity(model_id: str, revision: str, prompts: list, device="cuda", log=print, chat_kwargs=None) -> dict:
    """L4: run the same short prompts in fp32 and fp16; compare next-token predictions and logits."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    res = {}
    for dtype in (torch.float32, torch.float16):
        t = time.time()
        m = _from_pretrained(model_id, revision, dtype, device)
        logits = []
        for p in prompts:
            ids = chat_ids(tok, "You are a helpful assistant.", p, device, **(chat_kwargs or {}))
            logits.append(m(input_ids=ids).logits[0].float().cpu())
        res[str(dtype)] = logits
        del m
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        log(f"  {dtype}: {time.time() - t:.0f} s")
    a, b = res["torch.float32"], res["torch.float16"]
    agree = sum(int((x.argmax(-1) == y.argmax(-1)).sum()) for x, y in zip(a, b))
    total = sum(x.shape[0] for x in a)
    finite = all(bool(torch.isfinite(y).all()) for y in b)
    rel = max(float((x - y).abs().max() / x.abs().max()) for x, y in zip(a, b))
    return {"positions": total, "top1_agreement": agree / total, "fp16_finite": finite, "max_rel_logit_diff": rel}
