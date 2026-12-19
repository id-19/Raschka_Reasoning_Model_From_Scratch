"""Fast KDA ops. The three modules here are unchanged copies of SA_JEPA/layers/SSMs/reference/
(kda_ops.py, metal_kernels.py, gated_delta_rule.py)."""

from .kda_ops import chunk_kda, recurrent_kda

__all__ = ["chunk_kda", "recurrent_kda"]
