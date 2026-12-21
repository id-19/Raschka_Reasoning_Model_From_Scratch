"""Fast KDA ops. kda_ops.py, metal_kernels.py and gated_delta_rule.py are unchanged copies of
SA_JEPA/layers/SSMs/reference/. kda_impls.py is new: the run-time choice between plain, split and fla."""

from .kda_impls import IMPLS, get_kda_impl, set_kda_impl
from .kda_ops import chunk_kda, recurrent_kda

__all__ = ["chunk_kda", "recurrent_kda", "set_kda_impl", "get_kda_impl", "IMPLS"]
