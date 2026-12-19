"""Offline stand-ins for Stage 8 tests and the local pipeline check (no model download):
a byte-level tokenizer with a Qwen-style chat template, and tiny randomly initialised Qwen2 / Qwen3 / Llama /
SmolLM3 models with the real head dimension (128) so the paper's 32 / 96 channel split applies unchanged. Never used
for results.
"""
from __future__ import annotations

import torch

IM_START, IM_END = 256, 257


class ByteTokenizer:
    """UTF-8 bytes as tokens 0–255, plus <|im_start|> = 256 and <|im_end|> = 257 (= EOS)."""
    eos_token_id = IM_END
    vocab_size = 258

    def encode(self, text: str, add_special_tokens: bool = False) -> list:
        return list(text.encode("utf-8"))

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        ids = ids.tolist() if hasattr(ids, "tolist") else ids
        return bytes(i for i in ids if i < 256).decode("utf-8", errors="ignore")

    def __call__(self, text: str, truncation: bool = False, return_tensors=None, add_special_tokens: bool = True):
        """HF-style call (Stage 8b's LongBench prompts): .input_ids, no special tokens added."""
        from types import SimpleNamespace
        ids = self.encode(text)
        return SimpleNamespace(input_ids=torch.tensor([ids]) if return_tensors == "pt" else ids)

    def apply_chat_template(self, messages, add_generation_prompt=True, return_tensors=None, return_dict=False, **kw):
        ids = []
        for m in messages:
            ids += [IM_START] + self.encode(f"{m['role']}\n{m['content']}") + [IM_END] + self.encode("\n")
        if add_generation_prompt:
            ids += [IM_START] + self.encode("assistant\n")
            if kw.get("enable_thinking") is False:             # as Qwen3's template: an empty thinking block
                ids += self.encode("<think>\n\n</think>\n\n")
        return torch.tensor([ids]) if return_tensors == "pt" else ids


def tiny_qwen2(seed: int = 0, layers: int = 2, dtype=torch.float32):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=ByteTokenizer.vocab_size, hidden_size=256, intermediate_size=512,
                      num_hidden_layers=layers, num_attention_heads=2, num_key_value_heads=1,
                      max_position_embeddings=4096, eos_token_id=IM_END, bos_token_id=IM_START,
                      tie_word_embeddings=True)
    return Qwen2ForCausalLM(cfg).to(dtype).eval()


def tiny_qwen3(seed: int = 0, layers: int = 2, dtype=torch.float32):
    """Tiny random Qwen3 (no q/k/v bias; per-head RMSNorm of q and k) — stand-in for the Stage 8a2 control."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=ByteTokenizer.vocab_size, hidden_size=256, intermediate_size=512,
                      num_hidden_layers=layers, num_attention_heads=2, num_key_value_heads=1, head_dim=128,
                      max_position_embeddings=4096, eos_token_id=IM_END, bos_token_id=IM_START,
                      tie_word_embeddings=True)
    return Qwen3ForCausalLM(cfg).to(dtype).eval()


@torch.no_grad()
def add_key_bias(model, scale: float = 20.0, seed: int = 0, channels=range(48, 64)):
    """Give a Qwen2 stand-in a large key-projection bias, as Qwen2.5 has: a random vector on the slowest-rotating
    RoPE channels (each half's last ones, here 48–63 and 112–127), so it survives RoPE as an offset shared by
    every cached key. Returns the model (modified in place)."""
    g = torch.Generator().manual_seed(seed)
    for layer in model.model.layers:
        kp = layer.self_attn.k_proj
        b = torch.zeros(kp.out_features)
        hd = 128
        for h in range(kp.out_features // hd):
            idx = torch.tensor([h * hd + c for c in channels] + [h * hd + 64 + c for c in channels])
            b[idx] = torch.randn(len(idx), generator=g)
        kp.bias.copy_((scale * b / b.norm()).to(kp.bias.dtype))
    return model


def tiny_llama(seed: int = 0, layers: int = 2, dtype=torch.float32):
    """Tiny random Llama (no q/k/v bias) — stand-in for Stage 8b's Llama-3.2-3B-Instruct."""
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(seed)
    cfg = LlamaConfig(vocab_size=ByteTokenizer.vocab_size, hidden_size=256, intermediate_size=512,
                      num_hidden_layers=layers, num_attention_heads=2, num_key_value_heads=1,
                      max_position_embeddings=4096, eos_token_id=IM_END, bos_token_id=IM_START, tie_word_embeddings=True)
    return LlamaForCausalLM(cfg).to(dtype).eval()


def tiny_smollm3(seed: int = 0, layers: int = 4, dtype=torch.float32):
    """Tiny random SmolLM3 (every fourth layer without RoPE) — stand-in for Stage 8b's SmolLM3-3B."""
    from transformers import SmolLM3Config, SmolLM3ForCausalLM

    torch.manual_seed(seed)
    cfg = SmolLM3Config(vocab_size=ByteTokenizer.vocab_size, hidden_size=256, intermediate_size=512,
                        num_hidden_layers=layers, num_attention_heads=2, num_key_value_heads=1,
                        max_position_embeddings=4096, eos_token_id=IM_END, bos_token_id=IM_START, pad_token_id=None,
                        tie_word_embeddings=True)
    return SmolLM3ForCausalLM(cfg).to(dtype).eval()
