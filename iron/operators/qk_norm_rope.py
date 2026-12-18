# SPDX-FileCopyrightText: Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-head RMSNorm then interleaved RoPE of a query or key, as FLUX.2 has them.

``y = rope(x * rsqrt(mean(x^2) + eps) * w)`` over each head of each token,
rounded to bf16 once. Each token reads one row of ``table``: its float32
cos and sin per pair as bf16 hi and lo halves, and its weight row, since
FLUX.2's double-stream blocks weigh text and image tokens apart
(``QKNormRoPE.table_rows`` builds it). The kernel is mlir-aie's
``aie_kernels/norm/qk_norm_rope.cc``, which no factory covers yet.
Written by Claude at Curt Bansil's request (kurtis-b/diffusion-app#5).
"""

from pathlib import Path

import numpy as np
from aie.iron import ExternalFunction, In, ObjectFifo, Out, Worker
from aie.iron.controlflow import range_
from aie.iron.device import Device
from aie.iron.kernels import KernelContract, Param
from aie.utils import config
from aie.utils.compile.jit.params import param, per_call, tunable, widths
from aie.utils.verify import Tolerance
from ml_dtypes import bfloat16

from iron.common import Built, Operator, Rtp
from iron.common.testing import Case, Testing

D = 128  # the head dim the kernel is written for
PAIRS = D // 2
TABLE = 4 * PAIRS + D  # a token's row: cos_hi, sin_hi, cos_lo, sin_lo, weight


def _cases(cls, dev: Device):
    return [
        Case(dict(tokens=64, heads=4, num_aie_columns=1)),
        Case(dict(tokens=64, heads=24, num_aie_columns=dev.cols)),
        # FLUX.2 klein at 512 px: 512 text and 1024 image tokens, 24 heads.
        Case(dict(tokens=1536, heads=24), bench=True),
    ]


def _draw(op):
    rng = np.random.default_rng(0)
    theta = rng.uniform(-200, 200, (op.tokens, PAIRS))
    cos = np.repeat(np.cos(theta), 2, axis=1)
    sin = np.repeat(np.sin(theta), 2, axis=1)
    w_txt, w_img = (rng.uniform(0.5, 2.0, D).astype(bfloat16) for _ in range(2))
    table = QKNormRoPE.table_rows(cos, sin, w_txt, w_img, op.tokens // 3)
    return dict(given={op.table: table})


class QKNormRoPE(Operator):
    """One core per column, each taking a token's heads a call."""

    test = Testing(_cases, draw=_draw)

    tokens: int = param()
    heads: int = param()
    epsilon: float = param(default=1e-6, array=True)
    num_aie_columns: int = tunable(domain=widths)

    x = In(tokens, heads, D, obj_shape=(1, heads, D), per=(num_aie_columns,))
    table = In(tokens, TABLE, obj_shape=(1, TABLE), per=(num_aie_columns,))
    y = Out(tokens, heads, D, obj_shape=(1, heads, D), per=(num_aie_columns,))
    count = per_call(derive=lambda op: op.tokens // op.num_aie_columns)

    @staticmethod
    def table_rows(cos, sin, w_txt, w_img, n_txt: int) -> np.ndarray:
        """Return ``table`` from per-token ``(tokens, D)`` cos and sin, each pair's value twice.

        As diffusers' rotary embedding gives them. The first ``n_txt``
        tokens take ``w_txt``, the rest ``w_img``.
        """
        rows = np.empty((len(cos), TABLE), bfloat16)
        for k, v in enumerate((cos, sin)):
            v = np.asarray(v, np.float32)[:, 0::2]
            hi = v.astype(bfloat16)
            rows[:, k * PAIRS : (k + 1) * PAIRS] = hi
            rows[:, (k + 2) * PAIRS : (k + 3) * PAIRS] = v - hi.astype(np.float32)
        rows[:n_txt, 4 * PAIRS :] = w_txt
        rows[n_txt:, 4 * PAIRS :] = w_img
        return rows

    def validate(self) -> None:
        if self.heads <= 0 or self.tokens <= 0:
            raise ValueError(
                f"QKNormRoPE: tokens ({self.tokens}) and heads ({self.heads}) "
                "must be positive"
            )

    def resolve(self, dev):
        cols = self.resolve_columns(
            dev, self.num_aie_columns, fits=lambda c: self.tokens % c == 0
        )
        return self.replace(num_aie_columns=cols)

    def compatible(self) -> None:
        if self.tokens % self.num_aie_columns:
            raise ValueError(
                f"QKNormRoPE: tokens ({self.tokens}) must be a multiple of "
                f"num_aie_columns ({self.num_aie_columns})"
            )

    def kernel(self) -> ExternalFunction:
        source = Path(config.aie_kernels_dir()) / "norm" / "qk_norm_rope.cc"
        return ExternalFunction(
            "qk_norm_rope",
            source_file=str(source),
            arg_types=[
                self.x.obj_type,
                self.table.obj_type,
                self.y.obj_type,
                np.int32,
                np.int32,
                np.float32,
            ],
            include_dirs=[config.cxx_header_path()],
            symbol_prefix=f"qk_norm_rope_h{self.heads}",
            contract=KernelContract(
                roles=(In, In, Out, Param, Param, Param),
                parameter_bindings=((3, self.heads), (4, 1)),
                reference=lambda x, t, eps: self.reference(
                    x.reshape(-1, self.heads, D), t.reshape(-1, TABLE)
                ),
                tolerance=self.tolerance(),
            ),
            no_lock_acquires=True,
        )

    def build(self) -> Built:
        n = self.num_aie_columns
        kernel = self.kernel()
        of_x = [ObjectFifo(self.x.obj_type) for _ in range(n)]
        of_t = [ObjectFifo(self.table.obj_type) for _ in range(n)]
        of_y = [ObjectFifo(self.y.obj_type) for _ in range(n)]
        rtps = [Rtp([self.count]) for _ in range(n)]

        def core_body(of_x, of_t, of_y, kernel, rtp):
            for _ in range_(rtp.read()[self.count]):
                x, t, y = of_x.acquire(1), of_t.acquire(1), of_y.acquire(1)
                kernel(x, t, y, self.heads, 1, self.epsilon)
                of_x.release(1)
                of_t.release(1)
                of_y.release(1)

        workers = [
            Worker(
                core_body,
                [of_x[i].cons(), of_t[i].cons(), of_y[i].prod(), kernel, rtps[i]],
            )
            for i in range(n)
        ]
        self.x.bind([f.prod() for f in of_x])
        self.table.bind([f.prod() for f in of_t])
        self.y.bind([f.cons() for f in of_y])
        return Built(workers, rtps)

    def ops(self) -> int:
        # Per element: square-sum, scale, weight, and a rotation's two products and sum.
        return 6 * self.tokens * self.heads * D

    def reference(self, x, table):
        """Float32 throughout from the table's hi + lo, rounded to bf16 once."""
        t = np.asarray(table, np.float32)
        cos = t[:, :PAIRS] + t[:, 2 * PAIRS : 3 * PAIRS]
        sin = t[:, PAIRS : 2 * PAIRS] + t[:, 3 * PAIRS : 4 * PAIRS]
        w = t[:, None, 4 * PAIRS :]
        x32 = np.asarray(x, np.float32)
        ms = np.mean(x32 * x32, axis=-1, keepdims=True)
        u = x32 / np.sqrt(ms + np.float32(self.epsilon)) * w
        even, odd = u[..., 0::2], u[..., 1::2]
        c, s = cos[:, None], sin[:, None]
        y = np.empty_like(u)
        y[..., 0::2] = even * c - odd * s
        y[..., 1::2] = even * s + odd * c
        return y.astype(bfloat16)

    def tolerance(self) -> Tolerance:
        return Tolerance.relative(
            2**-8,
            atol=2**-11,
            note="one bf16 rounding (one ulp); atol bounds a cancelling rotation's "
            "float32 error, ~3 * 2^-17 * max|x w| with |x w| <= 2 sqrt(128) "
            "(lo * lo products dropped, 2^-18). Per element this cannot see a "
            "missing limb (1 ulp either way): emulated, the kernel differs from "
            "the reference in 0.14% of elements, one without r_lo in 27%",
        )
