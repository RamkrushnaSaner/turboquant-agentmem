"""Storing per-vector floats (||x||, γ) without silent failures (ASSUMPTIONS A4)."""
import torch


def store_norm(norm: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Cast a norm tensor to its storage dtype, refusing inputs that would silently break.

    * non-finite norms (from inf/NaN inputs) raise instead of propagating NaN codes;
    * float16/bfloat16 overflow (norm > dtype max, 65504 for float16) raises instead of storing inf.
    Values below the dtype's smallest subnormal (≈6e-8 for float16) flush to 0, so such vectors
    decode to zero; this is documented in ASSUMPTIONS A4 and avoided by keeping float32 (the default).
    """
    if not bool(torch.isfinite(norm).all()):
        raise ValueError("input contains inf or NaN values")
    if dtype in (torch.float16, torch.bfloat16) and bool((norm > torch.finfo(dtype).max).any()):
        raise ValueError(f"a vector norm exceeds the {dtype} range ({torch.finfo(dtype).max}); "
                         "use norm_dtype=torch.float32")
    return norm.to(dtype)
