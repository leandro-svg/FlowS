# Copyright (c) 2025-present, Leandro Di Bella.
# Copyright (c) 2025-present, Qi Yan.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from collections import namedtuple


ModelPrediction = namedtuple('ModelPrediction', ['pred_vel', 'pred_data', 'x_cls'])


def pad_t_like_x(t, x):
    if isinstance(t, (float, int)): 
        return t
    return t.reshape(-1, *([1] * (x.dim() - 1)))


