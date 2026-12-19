"""Tiny stand-ins for the two embedding models, built offline (random weights, small byte-level tokenizers).

They have the real architectures (Qwen3: decoder, left padding, last-token pooling, end-of-text token appended;
ModernBERT: encoder, right padding, [CLS] … [SEP]) so the whole A3 pipeline — tokenizing, padding, pooling,
batching, shards, checks — can be tested without a download or a GPU. Their vectors mean nothing.
"""
from __future__ import annotations

import os

from .agentmem_embed import ModelSpec, MODELS


def _tokenizer(texts, kind: str):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
    from transformers import PreTrainedTokenizerFast

    specials = ["<|endoftext|>"] if kind == "qwen" else ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    tk = Tokenizer(models.BPE(unk_token=None if kind == "qwen" else "[UNK]"))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    tk.train_from_iterator(list(texts) or ["a"], trainers.BpeTrainer(
        vocab_size=400, special_tokens=specials, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
    if kind == "qwen":
        eos = tk.token_to_id("<|endoftext|>")
        tk.post_processor = processors.TemplateProcessing(single="$A <|endoftext|>", special_tokens=[("<|endoftext|>", eos)])
        return PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|endoftext|>", pad_token="<|endoftext|>",
                                       model_input_names=["input_ids", "attention_mask"])
    cls, sep = tk.token_to_id("[CLS]"), tk.token_to_id("[SEP]")
    tk.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]", special_tokens=[("[CLS]", cls), ("[SEP]", sep)])
    return PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="[PAD]", unk_token="[UNK]", cls_token="[CLS]",
                                   sep_token="[SEP]", mask_token="[MASK]", model_input_names=["input_ids", "attention_mask"])


def build(out_dir: str, texts, seed: int = 0, max_tokens: int = 64) -> dict:
    """Save both tiny models under out_dir; return {key: ModelSpec} pointing at them (same pooling, padding and
    prefixes as the real models, a short input limit so truncation is exercised)."""
    import torch
    from transformers import ModernBertConfig, ModernBertModel, Qwen3Config, Qwen3Model

    specs = {}
    for key, kind in (("qwen3-0.6b", "qwen"), ("gte-modernbert", "bert")):
        d = os.path.join(out_dir, key)
        real = MODELS[key]
        if not os.path.exists(os.path.join(d, "config.json")):
            tok = _tokenizer(texts, kind)
            torch.manual_seed(seed)
            if kind == "qwen":
                cfg = Qwen3Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                  num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=512,
                                  pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
                model = Qwen3Model(cfg)
            else:
                cfg = ModernBertConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                       num_attention_heads=4, max_position_embeddings=512, pad_token_id=tok.pad_token_id,
                                       cls_token_id=tok.cls_token_id, sep_token_id=tok.sep_token_id,
                                       bos_token_id=tok.cls_token_id, eos_token_id=tok.sep_token_id,
                                       global_attn_every_n_layers=2, local_attention=16)
                model = ModernBertModel(cfg)
            os.makedirs(d, exist_ok=True)
            tok.save_pretrained(d)
            model.save_pretrained(d)
        specs[key] = ModelSpec(key, d, None, real.pooling, real.padding_side, 32, real.query_prefix, real.doc_prefix,
                               max_tokens)
    return specs
