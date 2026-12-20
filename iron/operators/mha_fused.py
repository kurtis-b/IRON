# SPDX-FileCopyrightText: Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bidirectional multi-head attention, each core a whole flash-attention pipeline.

mlir-aie's ``attend_block`` (``mha(fused=True)``) on every core: ``Q K^T``
in float32, the online softmax and ``O += P V`` of one key block, so no
scores or weights cross a memtile. Each column takes ``num_heads /
num_aie_columns`` heads; its four cores take a head's query blocks in turn,
every core of the column reading the same key blocks (one broadcast stream).
K and V arrive in one stream, ``KV``: each token's heads, each head its K
row then its V row (``(seq, heads, 2 d)``), as ``attend_block`` reads them.

Written by Claude at Curt Bansil's request (kurtis-b/diffusion-app#5).
"""

import hashlib

import numpy as np
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import (
    Buffer,
    ExternalFunction,
    In,
    ObjectFifo,
    Out,
    TaskGroup,
    Worker,
    kernels,
)
from aie.iron.controlflow import range_
from aie.iron.device import Device
from aie.iron.kernels.linalg import mm_stream_dims
from aie.utils.compile.jit.params import param, per_call, tunable, widths
from aie.utils.verify import Tolerance
from ml_dtypes import bfloat16

from iron.common import Built, Operator, Rtp, Unresolvable
from iron.common.testing import Case, Testing

ROWS = 4  # cores per column, each a pipeline


def _cases(cls, dev: Device):
    return [
        Case(dict(num_heads=dev.cols, seq_len=256, d=128)),
        # FLUX.2 klein at 512 px: 512 text and 1024 image tokens, 24 heads.
        Case(dict(num_heads=24, seq_len=1536, d=128), bench=True),
    ]


def _draw(op):
    # Q and K at about FLUX.2's post-norm spread: scores of a few units, so
    # the softmax is neither flat nor one-hot.
    rng = np.random.default_rng(0)
    q = rng.standard_normal((op.seq_len, op.num_heads, op.d)) * 0.35
    kv = rng.standard_normal((op.seq_len, op.num_heads, 2 * op.d))
    kv[..., : op.d] *= 0.35
    return dict(given={op.Q: q.astype(bfloat16), op.KV: kv.astype(bfloat16)})


class FusedMHA(Operator):
    """``num_aie_columns`` columns of four single-core attention pipelines."""

    test = Testing(_cases, draw=_draw)

    num_heads: int = param()
    seq_len: int = param()
    d: int = param(default=128)
    scale: float = param(default=lambda op: float(1 / np.sqrt(op.d)), array=True)
    # log2 of the largest weight a held running max allows (``kernel()``).
    lazy_rescale: float = param(default=8.0, array=True)
    # A core's L1 holds 16 x 32 (or 32 x 16) blocks with K and V double
    # buffered; at 1536 tokens 16 x 32 runs in 14.4 ms, 32 x 16 in 15.9.
    B_q: int = tunable(default=16, domain=(16, 32))
    B_kv: int = tunable(default=32, domain=(16, 32))
    num_aie_columns: int = tunable(domain=widths)
    q_rows: int = tunable(repr=False, init=False)  # a column's round: ROWS * B_q
    kv_width: int = param(derive=lambda op: 2 * op.d, repr=False)

    Q = In(seq_len, num_heads, d, obj_shape=(q_rows, d), per=(num_aie_columns,))
    KV = In(
        seq_len, num_heads, kv_width, obj_shape=(B_kv, kv_width), per=(num_aie_columns,)
    )
    O = Out(  # noqa: E741 -- attention's Q, K, V, O
        seq_len, num_heads, d, obj_shape=(q_rows, d), per=(num_aie_columns,)
    )
    # Rows from s_q on come out zero; keys from s_kv on are masked.
    s_q = per_call(derive=lambda op: op.seq_len)
    s_kv = per_call(derive=lambda op: op.seq_len)
    heads = per_call(derive=lambda op: op.num_heads // op.num_aie_columns)
    rounds = per_call(derive=lambda op: op.seq_len // (ROWS * op.B_q))
    kv_blocks = per_call(derive=lambda op: op.seq_len // op.B_kv)

    def validate(self) -> None:
        if self.num_heads <= 0 or self.seq_len <= 0:
            raise ValueError(
                f"FusedMHA: num_heads ({self.num_heads}) and seq_len "
                f"({self.seq_len}) must be positive"
            )
        if self.d % 16:
            raise ValueError(f"FusedMHA: d ({self.d}) must be a multiple of 16")

    def resolve(self, dev):
        if dev is None and self.num_aie_columns is None:
            raise Unresolvable("FusedMHA: the column count follows the device")
        cols = self.num_aie_columns
        if cols is None:
            cols = next(
                (c for c in range(dev.cols, 0, -1) if self.num_heads % c == 0), 1
            )
        return self.replace(num_aie_columns=cols, q_rows=ROWS * self.B_q)

    def compatible(self) -> None:
        if self.num_heads % self.num_aie_columns:
            raise ValueError(
                f"FusedMHA: num_heads ({self.num_heads}) must be a multiple of "
                f"num_aie_columns ({self.num_aie_columns})"
            )
        unit = ROWS * self.B_q
        if self.seq_len % unit or self.seq_len % self.B_kv:
            raise ValueError(
                f"FusedMHA: seq_len ({self.seq_len}) must be whole rounds of "
                f"{unit} query rows and whole {self.B_kv}-key blocks"
            )

    @property
    def inv_scale(self) -> float:
        """The scale in the log2 domain, as ``attend_block`` takes it (exp2)."""
        return float(bfloat16(self.scale * np.log2(np.e)))

    def kernel(self) -> ExternalFunction:
        """``mha(fused=True)``'s ``attend_block``, rebuilt with ``-DMHA_LAZY_RESCALE``.

        A row's running max holds until a key block beats it by
        ``lazy_rescale`` in the exponent, so O is rescaled rarely and the
        weights stay below 2^lazy_rescale; 17.6 ms became 15.9 at 1536
        tokens. No factory parameter takes the flag yet.
        """
        base = kernels.linalg.mha(
            self.B_q,
            self.d,
            self.B_kv,
            b_col_maj=True,
            fused=True,
            f32_scores=True,
            accurate_exp2=True,
            causal=False,
        )
        tau = self.lazy_rescale / self.inv_scale  # in scores
        flags = [*base.compile_flags, f"-DMHA_LAZY_RESCALE={tau!r}f"]
        digest = hashlib.sha256(repr(flags).encode()).hexdigest()[:8]
        return ExternalFunction(
            "attend_block",
            source_file=base.source_file,
            arg_types=base.arg_types(),
            include_dirs=base.include_dirs,
            compile_flags=flags,
            symbol_prefix=f"fused_mha_{digest}",
        )

    def build(self) -> Built:
        B_q, B_kv, d, cols = self.B_q, self.B_kv, self.d, self.num_aie_columns
        # attend_block takes exp2, so the scale is in the log2 domain.
        inv_scale = self.inv_scale
        attend = self.kernel()
        obj = attend.object_file
        q_ty, kv_ty, acc_ty, s_ty, p_ty, state_ty, idx_ty = attend.arg_types()[:7]
        o_ty = q_ty
        init = obj.bind(
            "init_scale_buffer", [state_ty, np.int32], no_lock_acquires=True
        )
        rescale = obj.bind(
            "rescale_O",
            [acc_ty, o_ty, state_ty, np.int32, idx_ty],
            no_lock_acquires=True,
        )

        mha = kernels.linalg.mha
        mac_dims = mha.mac_dims  # pyright: ignore[reportFunctionMemberAccess]
        qk_mac, pv_mac = mac_dims(), mac_dims(pv=True)
        q_stream = mm_stream_dims(B_q, d, B_kv, qk_mac, b_col_maj=True).A
        o_stream = mm_stream_dims(B_q, B_kv, d, pv_mac).C
        # Each key's K row then its V row, in QK^T's B tiling.
        kv_stream = TensorAccessPattern.full((B_kv, 2 * d)).tile((qk_mac[2], qk_mac[1]))

        def core(
            of_q, of_kv, of_o, attend, init, rescale, row, rtp, idx, acc, s, p, state
        ):
            words = rtp.read()
            heads, rounds, kv_blocks = (
                words[self.heads],
                words[self.rounds],
                words[self.kv_blocks],
            )
            s_q, s_kv = words[self.s_q], words[self.s_kv]
            idx[2] = 0
            for _ in range_(heads):
                idx[1] = row
                for _ in range_(rounds):
                    init(state, B_q)
                    q = of_q.acquire(1)
                    idx[0] = 0
                    for _ in range_(kv_blocks):
                        kv = of_kv.acquire(1)
                        attend(q, kv, acc, s, p, state, idx, inv_scale, s_q, s_kv)
                        of_kv.release(1)
                        idx[0] += 1
                    o = of_o.acquire(1)
                    rescale(acc, o, state, B_q, idx)
                    of_o.release(1)
                    of_q.release(1)
                    idx[1] += ROWS

        workers, rtps, q_ends, kv_ends, o_ends = [], [], [], [], []
        for c in range(cols):
            in_q = ObjectFifo(self.Q.obj_type)
            q_ends.append(in_q.prod())
            mem_q = in_q.cons().split(
                offsets=[B_q * d * r for r in range(ROWS)],
                obj_types=[q_ty] * ROWS,
                to_stream=[q_stream] * ROWS,
                depths=[1] * ROWS,
            )
            in_kv = ObjectFifo(self.KV.obj_type, depth=2)
            kv_ends.append(in_kv.prod())
            mem_kv = in_kv.cons().forward(obj_type=kv_ty, to_stream=kv_stream, depth=2)
            mem_o = ObjectFifo(self.O.obj_type, to_stream=o_stream)
            o_ends.append(mem_o.cons())
            sub_o = mem_o.prod().join(
                offsets=[B_q * d * r for r in range(ROWS)],
                obj_types=[o_ty] * ROWS,
                depths=[1] * ROWS,
            )
            for r in range(ROWS):
                rtp = Rtp(
                    [self.heads, self.rounds, self.kv_blocks, self.s_q, self.s_kv]
                )
                rtps.append(rtp)
                workers.append(
                    Worker(
                        core,
                        fn_args=[
                            mem_q[r].cons(),
                            mem_kv.cons(),
                            sub_o[r].prod(),
                            attend,
                            init,
                            rescale,
                            r,
                            rtp,
                            Buffer(initial_value=np.zeros(3, np.int32)),
                            Buffer(acc_ty),
                            Buffer(s_ty),
                            Buffer(p_ty),
                            Buffer(state_ty),
                        ],
                    )
                )
        self.Q.bind(q_ends)
        self.KV.bind(kv_ends)
        self.O.bind(o_ends)
        return Built(workers, rtps)

    def sequence(self, rt):
        """Per head slot, each column's head: Q and O once, K and V once a round."""
        cols, B_kv = self.num_aie_columns, self.B_kv
        dev = self.dev
        if dev is None:
            raise Unresolvable("FusedMHA: sequence() needs a bound device")
        iterations = 1 << dev.get_dma_bd_iter_bits(0, 0)
        rounds = self.seq_len // (ROWS * self.B_q)

        def head(buffer, h):
            tap = TensorAccessPattern.full(buffer.shape).permute((1, 0, 2))
            return tap[h]

        for j in range(self.num_heads // cols):
            tg = TaskGroup()
            for c in range(cols):
                self.Q.fill(head(self.Q, j * cols + c), lane=c, group=tg)
            # O drains before KV fills: past the queue's depth a fill waits
            # for a slot, which the cores free only while O drains.
            for c in range(cols):
                self.O.drain(head(self.O, j * cols + c), lane=c, group=tg, wait=True)
            for c in range(cols):
                blocks = head(self.KV, j * cols + c).split(0, B_kv)
                for first in range(0, rounds, iterations):
                    count = min(iterations, rounds - first)
                    self.KV.fill(blocks.repeat(count), lane=c, group=tg)
            tg.finish()

    def ops(self) -> int:
        return 4 * self.num_heads * self.d * self.seq_len * self.seq_len

    def reference(self, Q, KV, s_q=None, s_kv=None):
        """Float32 attention per head, rounded to bf16 once; rows from ``s_q`` on zero."""
        s_q = self.seq_len if s_q is None else int(s_q)
        s_kv = self.seq_len if s_kv is None else int(s_kv)
        q = np.asarray(Q, np.float32)[:s_q].transpose(1, 0, 2)
        kv = np.asarray(KV, np.float32)[:s_kv].transpose(1, 0, 2)
        k, v = kv[..., : self.d], kv[..., self.d :]
        s = q @ k.transpose(0, 2, 1) * np.float32(self.scale)
        e = np.exp(s - s.max(axis=-1, keepdims=True))
        o = (e / e.sum(axis=-1, keepdims=True)) @ v
        out = np.zeros(np.shape(Q), bfloat16)
        out[:s_q] = o.transpose(1, 0, 2).astype(bfloat16)
        return out

    def tolerance(self) -> Tolerance:
        return Tolerance(
            rtol=2**-6,
            atol=2**-7,
            max_mismatch_frac=0.001,
            note="scores in float32; P rounds to bf16 (2^-9 a weight) before P V, "
            "and the exp2 polynomial is a few bf16 ulps: about 2^-8 of an output "
            "near |v| 1; atol 2^-7 and the 0.1% mismatch set by hand",
        )
