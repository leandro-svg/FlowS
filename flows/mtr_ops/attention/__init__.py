"""
Mostly copy-paste from https://github.com/dvlab-research/DeepVision3D/blob/master/EQNet/eqnet/ops/attention

Set MTR_ATTN_PURE_PYTHON=1 to use the PyTorch version (needed on H100/H200).
"""

import os

if os.environ.get('MTR_ATTN_PURE_PYTHON', '0') == '1':
    from . import attention_utils_pure as _pure
    __all__ = {
        'v1': _pure.v1,
        'v2': _pure.v2,
    }
else:
    from . import attention_utils
    from . import attention_utils_v2
    __all__ = {
        'v1': attention_utils,
        'v2': attention_utils_v2,
    }