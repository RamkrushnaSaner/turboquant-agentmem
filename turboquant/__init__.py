"""TurboQuant — paper-faithful implementation of arXiv:2504.19874 (ICLR 2026).

See docs/SPEC.md (paper specification), docs/ASSUMPTIONS.md (every decision the paper leaves
open) and docs/ROADMAP.md (stages and verification gates).
"""
from . import codebook, distributions, index, kvcache, packing, qjl, quant_mse, quant_prod, rotation, seeding, storage
from .codebook import ScalarCodebook, solve_codebook
from .index import TurboQuantIndex
from .kvcache import KVCacheConfig, KVQuantSpec, TurboQuantKVCache
from .qjl import QJL, QJLCode, QJLConfig
from .quant_mse import MSECode, TurboQuantMSE, TurboQuantMSEConfig
from .quant_prod import ProdCode, TurboQuantProd, TurboQuantProdConfig
from .storage import (PackedMSECode, PackedProdCode, compression_ratio, pack_mse_code, pack_prod_code,
                      storage_bits_per_vector, unpack_mse_code, unpack_prod_code)
from .rotation import random_rotation, rotate, unrotate
from .seeding import derive_seed

__version__ = "0.9.0"

__all__ = [
    "codebook",
    "distributions",
    "quant_mse",
    "qjl",
    "quant_prod",
    "packing",
    "storage",
    "index",
    "TurboQuantIndex",
    "kvcache",
    "KVCacheConfig",
    "KVQuantSpec",
    "TurboQuantKVCache",
    "PackedMSECode",
    "PackedProdCode",
    "pack_mse_code",
    "unpack_mse_code",
    "pack_prod_code",
    "unpack_prod_code",
    "storage_bits_per_vector",
    "compression_ratio",
    "TurboQuantProd",
    "TurboQuantProdConfig",
    "ProdCode",
    "QJL",
    "QJLConfig",
    "QJLCode",
    "TurboQuantMSE",
    "TurboQuantMSEConfig",
    "MSECode",
    "rotation",
    "seeding",
    "ScalarCodebook",
    "solve_codebook",
    "random_rotation",
    "rotate",
    "unrotate",
    "derive_seed",
    "default_device",
    "environment_report",
]


def default_device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def environment_report() -> dict:
    """Versions and GPU facts, recorded with every result file."""
    import platform

    import numpy
    import scipy
    import torch

    info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "cuda_available": torch.cuda.is_available(),
        "turboquant": __version__,
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
    }
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update(gpu=p.name, gpu_memory_gb=round(p.total_memory / 1e9, 2),
                    compute_capability=f"{p.major}.{p.minor}")
    return info
