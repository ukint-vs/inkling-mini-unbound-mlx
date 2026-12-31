"""Single-prompt route intervention for resident Inkling. Run outside timing trials."""

import mlx.core as mx
import numpy as np
from runtime_mlx.automaton_common import mlx_router_assignments

ORDER = list(range(6)) + 3 * list(range(6, 18)) + list(range(18, 24))
STAGES = (("entry", 0, 6), ("pass_1", 6, 18), ("pass_2", 18, 30), ("pass_3", 30, 42), ("exit", 42, 48))


class Select:
    """Mask one expert adapter after routing without disabling the base experts."""

    def __init__(self, adapter, mask):
        self.adapter = adapter
        self.mask = mask
        self.calls = 0
        self.done = 0

    def gate_up(self, x, ids):
        if self.calls != self.done or self.calls >= 3:
            raise RuntimeError("unexpected gate/up call order")
        active = self.mask[self.calls] == "1"
        self.calls += 1
        if active:
            return self.adapter.gate_up(x, ids)
        return mx.zeros((ids.size, 2304), dtype=mx.float32)

    def down(self, x, ids, weights):
        if self.calls != self.done + 1:
            raise RuntimeError("unexpected down call order")
        self.done += 1
        if self.mask[self.done - 1] == "1":
            return self.adapter.down(x, ids, weights)
        return mx.zeros((ids.size // 8, 2304), dtype=mx.float32)


def visit(model, ids, mask=None, taps=False):
    inner = model.inner
    cfg = inner.cfg
    if (cfg.num_hidden_layers, cfg.loop_start, cfg.loop_end, cfg.loop_passes, cfg.num_experts_per_tok) != (
        24,
        6,
        18,
        3,
        8,
    ):
        raise ValueError("not the tested Inkling architecture")
    if mask is not None and (len(mask) != 3 or not set(mask) <= set("01")):
        raise ValueError(mask)
    blocks = [layer.moe for layer in model.layers]
    if len(set(blocks)) != 24:
        raise ValueError("physical layers")
    routes = {b: [] for b in blocks}
    saved = {b: b.expert_loras for b in blocks}
    ctx = mlx_router_assignments.set(routes)
    try:
        if mask is not None:
            for b in blocks[6:18]:
                if len(saved[b]) != 1:
                    raise ValueError("expected exactly one expert adapter")
                b.expert_loras = (Select(saved[b][0], mask),)
        if taps:
            out, _, states = inner.forward(list(map(int, ids)), cache=None, tap_visits=(17, 29, 41))
        else:
            out, _ = inner.forward(list(map(int, ids)), cache=None)
        observed = [len(routes[b]) for b in blocks]
        if observed != [1] * 6 + [3] * 12 + [1] * 6:
            raise RuntimeError(observed)
        if mask is not None and any(b.expert_loras[0].done != 3 for b in blocks[6:18]):
            raise RuntimeError("did not see 3 complete adapter executions")
        offsets = [0] * 24
        rr = []
        for i in ORDER:
            rr.append(routes[blocks[i]][offsets[i]].reshape(-1, 8))
            offsets[i] += 1
        rr = mx.stack(rr)
        mx.eval(out, rr)
        a = np.array(out.astype(mx.float32)).reshape(-1)[:200058]
        b = np.array(rr)
        if a.size != 200058 or not np.isfinite(a).all():
            raise ValueError("bad logits")
        if (
            b.shape != (48, len(ids), 8)
            or b.min() < 0
            or b.max() > 127
            or (np.diff(np.sort(b.astype(int)), axis=2) == 0).any()
        ):
            raise ValueError("bad expert ids")
        if taps:
            z = np.asarray(states.astype(mx.float32)).reshape(len(ids), 3, 2304)
            if not np.isfinite(z).all():
                raise ValueError("nonfinite layer state")
            return a, b.astype(np.uint8), z.copy()
        return a, b.astype(np.uint8)
    finally:
        for block, w in saved.items():
            block.expert_loras = w
        mlx_router_assignments.reset(ctx)


def overlap(a, b):
    if a.shape != b.shape:
        raise ValueError("different prompt lengths")
    hits = (a[..., None] == b[..., None, :]).any(-1)
    return {stage: float(hits[start:end].mean()) for stage, start, end in STAGES}


def probs(logits):
    x = logits.astype(np.float64)
    a = np.exp(x - x.max())
    return a / a.sum()


def compare(ref, other):
    p, q = probs(ref), probs(other)
    return dict(
        kl_nats=float(np.sum(p * np.log(p / q))),
        total_variation=float(abs(p - q).sum() / 2),
        max_logit_difference=float(abs(ref - other).max()),
        same_top=bool(p.argmax() == q.argmax()),
    )
