"""Three-pass precision interventions. Keep all base experts and all attention updates active."""

import argparse
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from metrics import compare, summarize
from native import Native, tokenize
from precision import attach_mixed
from tasks import check
from visits import visit


class Switch:
    def __init__(self, low, high, mask):
        self.low = low
        self.high = high
        self.mask = mask
        self.index = 0
        self.active = None

    def gate_up(self, x, ids):
        if self.active is not None or self.index >= 3:
            raise RuntimeError("unexpected gate order")
        self.active = self.high if self.mask[self.index] == "1" else self.low
        return self.active.gate_up(x, ids)

    def down(self, x, ids, w):
        if self.active is None:
            raise RuntimeError("unexpected down order")
        obj = self.active
        self.active = None
        self.index += 1
        return obj.down(x, ids, w)


@contextmanager
def activate(model, high, mask):
    if len(mask) != 3 or not set(mask) <= set("01"):
        raise ValueError("bad mask")
    restore = []
    switches = []
    try:
        for i, adapter in high.items():
            if i not in range(6, 18):
                raise ValueError("outer layer")
            block = model.layers[i].moe
            restore.append((block, block.expert_loras))
            (low,) = block.expert_loras
            route = Switch(low, adapter, mask)
            switches.append(route)
            block.expert_loras = (route,)
        yield
        if any(x.index != 3 or x.active is not None for x in switches):
            raise RuntimeError("missing invocation")
    finally:
        for b, w in restore:
            b.expert_loras = w


def trace(eng, ids):
    y, r, h = visit(eng.model, ids, taps=True)
    return dict(ids=np.asarray(ids), routes=r, logits=y, states=h)


def sweep(folder, mixed):
    folder.mkdir(exist_ok=False, parents=True)
    eng = Native()
    tasks = check("pilot") + check("voice")
    ids = {c["id"]: tokenize(eng.t, c["prompt"], "none") for c in tasks}

    def save(name, k, x):
        np.savez_compressed(folder / (name + "-" + k + ".npz"), **x)

    def load(name, k):
        with np.load(folder / (name + "-" + k + ".npz"), allow_pickle=False) as f:
            return dict(f)

    for name in ["fp32", "halfattn", "mixed"]:
        if name == "mixed":
            info = attach_mixed(eng.model, mixed, eng.work)
            high = {i: eng.model.layers[i].moe.expert_loras[0] for i in info["fp16_layers"]}
        else:
            eng.set(name)
        for k, seq in ids.items():
            save(name, k, trace(eng, seq))
    eng.set("compact")
    rows = {mask: [] for mask in ("000", "100", "010", "001", "111", "halfattn")}
    for k, seq in ids.items():
        ref = load("fp32", k)
        original = trace(eng, seq)
        for mask, items in rows.items():
            if mask == "halfattn":
                v = load("halfattn", k)
            else:
                with activate(eng.model, high, mask):
                    v = trace(eng, seq)
                if mask in ("000", "111"):
                    audit = original if mask == "000" else load("mixed", k)
                    if not np.array_equal(audit["routes"], v["routes"]) or not np.allclose(
                        audit["logits"], v["logits"], atol=1e-5, rtol=0
                    ):
                        raise ValueError("failed precision control " + mask)
                save(mask, k, v)
            items.append(dict(id=k, **compare(ref, v)))
        print("traced", k, flush=True)
    meta = dict(
        config=eng.describe(),
        mixed=info,
        ref="fp32",
        tap_indices=[17, 29, 41],
        summary={m: summarize(v) for m, v in rows.items()},
        rows=rows,
    )
    (folder / "report.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta["summary"], indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("results/local/loop"))
    p.add_argument("--mixed", type=Path, default=Path("work/mixed"))
    a = p.parse_args()
    sweep(a.out, a.mixed)
