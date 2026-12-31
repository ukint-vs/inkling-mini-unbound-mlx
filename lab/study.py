"""Paired Metal controls, synthetic speed trials and loop-pass interventions."""

import argparse
from pathlib import Path

import mlx.core as mx
import numpy as np
from native import VARIANTS, Native, tokenize, write_line
from tasks import check
from visits import STAGES, compare, overlap, visit

ROOT = Path(__file__).resolve().parents[1]


def differences(a, b):
    if not np.array_equal(a["ids"], b["ids"]):
        raise ValueError("cannot compare different token sequences")
    old, new = a["routes"], b["routes"]
    changed = ~(old[..., None] == new[..., None, :]).any(-1)
    return dict(
        compare(a["logits"], b["logits"]),
        overlap=overlap(old, new),
        missing_by_stage={s: int(changed[i:j].sum()) for s, i, j in STAGES},
        missing_by_visit=[int(x) for x in changed.sum(axis=(1, 2))],
        slots=int(old.size),
    )


def snap(engine, ids, mask=None):
    y, r = visit(engine.model, ids, mask)
    return dict(logits=y, routes=r, ids=np.asarray(ids))


def stepped(engine, ids):
    first, cache = engine.model.inner.forward(list(ids), cache=None)
    try:
        second, _ = engine.model.inner.forward([23], cache=cache)
        n = engine.model.cfg.unpadded_vocab_size
        arr = mx.concatenate([first[..., :n].reshape(-1), second[..., :n].reshape(-1)]).astype(mx.float32)
        mx.eval(arr)
        x = np.array(arr)
        if not np.isfinite(x).all():
            raise ValueError("nonfinite logits")
        return x
    finally:
        if hasattr(cache, "close"):
            cache.close()


def parity(engine, ids, f):
    probes = [[5], [5, 19, 42, 128, 301, 92, 237, 4], ids]
    initial = None
    for mode in ["stock", "zero", "q8", "compact", "stock"]:
        engine.set(mode)
        seq = [stepped(engine, p) for p in probes]
        here = snap(engine, ids)
        if initial is None:
            initial, orig = seq, here
        elif mode == "q8":
            if np.array_equal(initial[-1], seq[-1]):
                raise ValueError("adapter inactive")
            raw, ref = seq, here
        else:
            expect, prior = (raw, ref) if mode == "compact" else (initial, orig)
            err = [float(abs(a - b).max()) for a, b in zip(seq, expect, strict=True)]
            metric = differences(prior, here)
            routes_equal = bool(np.array_equal(prior["routes"], here["routes"]))
            write_line(
                f, dict(mode=mode, max_abs_prefill_and_step=err, ordered_routes_equal=routes_equal, **metric)
            )
            if not routes_equal or max(err + [metric["max_logit_difference"]]) > 1e-5:
                raise ValueError("numerical parity failed, retain traces and investigate before publication")


def profile(engine, args, f):
    # No router hooks or logging inside the timed section.
    for j in range(args.reps + 1):
        for n in args.lengths:
            row = engine.bench(n, args.steps)
            write_line(f, dict(trial=j, warmup=j == 0, **row))
            print(n, j, row["decode_tok_s"], row["peak_gb"], flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["parity", "speed"])
    p.add_argument("--mode", choices=(*VARIANTS, "mixed"), default="compact")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--candidate", type=Path)
    p.add_argument("--mix-dir", type=Path, default=Path("work/mixed"))
    p.add_argument("--lengths", type=int, nargs="+", default=[128, 2048, 8192])
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--reps", type=int, default=3)
    a = p.parse_args()
    if min(a.steps, a.reps, *a.lengths) <= 0:
        raise ValueError("positive values only")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x") as f:
        eng = Native(candidate=a.candidate)
        extra = {}
        if a.action == "speed" and a.mode == "mixed":
            from precision import attach_mixed

            extra = attach_mixed(eng.model, a.mix_dir, eng.work)
            eng.variant = "mixed"
        else:
            eng.set(a.mode if a.action == "speed" else "compact")
        write_line(f, dict(config=eng.describe() | extra, action=a.action))
        if a.action == "speed":
            profile(eng, a, f)
        else:
            ids = tokenize(eng.t, check("pilot")[0]["prompt"], "none")
            if len(ids) != 35:
                raise RuntimeError("template drift")
            parity(eng, ids, f)
        write_line(f, {"complete": True})


if __name__ == "__main__":
    main()
