"""Check sparse verification against a dense reference using the real vocabulary order.

Only IDs and their order come from weights. Logits are seeded test vectors.
"""

import json
from collections import Counter
from pathlib import Path

import mlx.core as mx
import numpy as np
from fetch import locate
from long_tasks import token_hash
from runtime_mlx.inkling.generate import verify_spec_sample_gpu
from safetensors import safe_open
from shortlist_cases import lock, real_table


def check(work=Path("work")):
    layout = real_table(work)
    if layout != lock()["table"]:
        raise ValueError("vocabulary drift")
    with safe_open(locate(work, "base") / "head_packed.safetensors", framework="numpy") as s:
        order = s.get_tensor("order")
    with safe_open(locate(work, "dspark") / "mtp_4bit.safetensors", framework="numpy") as s:
        ids = s.get_tensor("shortlist_ids")
    rows = np.flatnonzero(np.isin(order, ids)).astype(np.int32)
    if token_hash(order[rows]) != layout["arms"]["empirical"]["vocab_sha256"]:
        raise ValueError("rows")
    row_ids = mx.array(rows)
    vocab = mx.array(order)
    counts = Counter()
    outside = 0
    rng = np.random.default_rng(75031)
    for i in range(64):
        width = 3
        # One sample belongs to each draft position. Rotate between accepting
        # all proposals and rejecting at each of the three possible positions.
        cols = rng.integers(0, len(rows), size=width, dtype=np.int32)
        target_cols = rows[cols]
        logits = rng.normal(size=(width + 1, len(order))).astype("f")
        q = rng.uniform(size=(width, len(rows))).astype("f")
        q /= q.sum(axis=1, keepdims=True)
        q *= 0.4
        q[np.arange(width), cols] += 0.6
        for j in range(width):
            logits[j, target_cols[j]] = 18 if j < i % 4 else -22
        dense = np.zeros((width, len(order)), dtype="f")
        dense[:, rows] = q
        p = mx.array(logits)

        def run(c, prob, mapping):
            mx.random.seed(100 + i)
            a, t = verify_spec_sample_gpu(
                p, vocab, mx.array(c), mx.array(prob), q_to_target=mapping, cap=None, temp=0.6
            )
            mx.eval(a, t)
            return int(a), int(t)

        mapped = run(cols, q, row_ids)
        full = run(target_cols, dense, None)
        if mapped != full:
            raise ValueError((i, mapped, full))
        counts[mapped[0]] += 1
        outside += int(mapped[1] not in ids)
    if len(counts) != 4 or not outside:
        raise ValueError("insufficient rejection coverage")
    return dict(
        trials=64,
        disagreements=0,
        prefix_lengths=dict(counts),
        final_tokens_outside_shortlist=outside,
        layout=layout,
    )


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
