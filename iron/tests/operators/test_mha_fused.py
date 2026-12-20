# SPDX-FileCopyrightText: Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FusedMHA with fewer valid tokens than it was compiled for, on a device.

FLUX.2 pads its joint sequence to a compiled length and passes the valid
count per call (``s_q = s_kv = n``): rows past ``n`` must come out 0 and
keys past ``n`` must not reach a valid row, whatever the padding holds
(NaN here; ``attend_block`` zeroes V's stale rows, and masks K's).
"""

import numpy as np
import pytest
from aie.utils.verify import compare
from ml_dtypes import bfloat16

import iron
from iron import Scratchpad
from iron.operators.mha_fused import FusedMHA

HEADS, SEQ, D = 8, 512, 128

pytestmark = [
    pytest.mark.usefixtures("npu2"),  # a bound device, restored
    pytest.mark.supported_devices("npu2"),
]


class Attend(iron.Graph):
    def body(self, q, kv, *, n: Scratchpad[np.int32]):
        return FusedMHA.step(q, kv, s_q=n, s_kv=n)


def test_rows_and_keys_past_the_valid_count():
    rng = np.random.default_rng(0)
    q = rng.standard_normal((SEQ, HEADS, D)) * 0.35
    kv = rng.standard_normal((SEQ, HEADS, 2 * D))
    kv[..., :D] *= 0.35
    net = Attend().compile(q=q.shape, kv=kv.shape)
    (op,) = (s.op for s in net.recording.steps if isinstance(s.op, FusedMHA))
    # 77 ends mid query block and mid key block; 300 mid a round of four.
    for n in (SEQ, 300, 77):
        q_n, kv_n = q.copy(), kv.copy()
        q_n[n:], kv_n[n:] = np.nan, np.nan
        q_n, kv_n = q_n.astype(bfloat16), kv_n.astype(bfloat16)
        o = np.asarray(net(q_n, kv_n, n=n), np.float32).reshape(SEQ, HEADS, D)
        assert not o[n:].any(), f"{n=}: rows past n are not zero"
        expected = op.reference(q_n, kv_n, s_q=n, s_kv=n)
        verdict = compare(
            o[:n], np.asarray(expected, np.float32)[:n], op.resolved().tolerance()
        )
        assert verdict, f"{n=}: the valid rows differ: {verdict.detail}"
