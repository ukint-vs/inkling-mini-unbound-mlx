"""Untouched upstream comparison. No import of the patch-specific companion modules."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
from fetch import locate, verify
from runtime_mlx.inkling import model
from runtime_mlx.inkling.generate import stream_serial
from transformers import AutoTokenizer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    print("imported", model.__file__)
    if not mx.metal.is_available():
        raise RuntimeError("Metal required")
    base = locate("work", "base")
    verify(base, "base")
    t = AutoTokenizer.from_pretrained(str(base), local_files_only=True, trust_remote_code=False)
    m = model.Inkling2MLXModel(model.Inkling2LoopPackedMLX(base))
    basis = t.encode(
        "On Tuesday the ferry left port carrying six crates of apples and three crates of pears.\n",
        add_special_tokens=False,
    )
    a.out.parent.mkdir(exist_ok=True, parents=True)
    with a.out.open("x") as f:

        def write(row):
            print(json.dumps(row), file=f, flush=True)

        write(dict(action="speed", config=dict(mode=a.out.stem)))
        for j in range(4):
            for n in (128, 2048, 8192):
                ids = (basis * (n // len(basis) + 1))[:n]
                mx.synchronize()
                mx.reset_peak_memory()
                stats = {}
                length = sum(
                    len(x)
                    for x in stream_serial(
                        m, ids, max_tokens=65, eos_ids=set(), temp=0.0, stats_out=stats, prompt_cache=None
                    )
                )
                mx.synchronize()
                if length != 65 or stats["prompt_cached_tokens"]:
                    raise ValueError(stats)
                write(
                    dict(
                        stats,
                        trial=j,
                        warmup=j == 0,
                        peak_mlx_bytes=mx.get_peak_memory(),
                        prefill_tps=n / max(1e-9, stats["prompt_s"]),
                    )
                )
        write({"complete": True})


if __name__ == "__main__":
    main()
