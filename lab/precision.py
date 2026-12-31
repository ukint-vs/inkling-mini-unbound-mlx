"""Actual mixed precision export. Rank middle layers by an analytical weight-only proxy, with no test prompts."""

import argparse
import gc
import json
import shutil
import tempfile
from pathlib import Path

import compact
import mlx.core as mx
import numpy as np
from fetch import LOCK, locate, sha, verify
from safetensors import safe_open
from safetensors.numpy import save_file

WEIGHT = "inkling-mixed.safetensors"
FILES = (compact.ALLOWED - {compact.WEIGHT}) | {WEIGHT}


def raw(f, i, side):
    def v(k):
        return f.get_tensor(f"language_model.layers.{i}.mlp.experts.{k}.weight")

    if side == "gu":
        return np.concatenate([v("w1.lora_B"), v("w3.lora_B")], axis=1)
    return np.ascontiguousarray(v("w2.lora_A").transpose(0, 2, 1))


def unpack(q, s, b):
    # MLX affine storage puts four consecutive unsigned codes into each uint32.
    c = q.astype("<u4", copy=False).view(np.uint8).astype(np.float32)
    return (c * s.astype(np.float32) + b.astype(np.float32)) / 1024.0


def energy(x, factor):
    # ||X A||_F^2 = tr(X^T X A A^T), without constructing 128 full projection matrices.
    t = x.reshape(-1, 32).astype(np.float32, copy=False)
    a = factor.astype(np.float64)
    return float(((t.T @ t).astype(np.float64) * (a @ a.T)).sum())


def measure(q8, prime):
    rows = []
    with safe_open(str(prime), framework="numpy") as fp, safe_open(str(q8), framework="numpy") as q:
        for i in range(24):
            e = [0.0, 0.0, 0.0]
            for side, common in [("gu", "gu_a"), ("dn", "dn_bt")]:
                x = raw(fp, i, side)
                key = f"l{i:02d}."
                shared = q.get_tensor(key + common)
                v = unpack(*(q.get_tensor(key + side + "." + k) for k in "qsz"))
                e[0] += energy(x, shared)
                e[1] += energy(x - v, shared)
                e[2] += energy(x - x.astype(np.float16).astype(np.float32), shared)
                del x, v
            rows.append(dict(layer=i, signal=e[0], q8_error=e[1], fp16_error=e[2], gain=e[1] - e[2]))
    return rows


def choose(rows, n):
    if not 1 <= n <= 10:
        raise ValueError("1 to 10 promoted middle layers")
    return sorted(
        r["layer"]
        for r in sorted((r for r in rows if 6 <= r["layer"] < 18), key=lambda x: (-x["gain"], x["layer"]))[:n]
    )


def residual(rows, selected):
    def visits(i):
        return 3 if 6 <= i < 18 else 1

    signal = sum(visits(r["layer"]) * r["signal"] for r in rows)
    err = sum(visits(r["layer"]) * r["fp16_error" if r["layer"] in selected else "q8_error"] for r in rows)
    return float(np.sqrt(err / signal))


def schema(layers):
    return compact.recipe() | dict(
        format="inkling-mixed-research-v1",
        private_bits="8 or 16",
        fp16_layers=layers,
        selector="top-middle-private-projection-error-reduction-v1",
    )


def audit(path, base):
    path = Path(path)
    if {p.name for p in path.iterdir()} != FILES or any(
        p.is_symlink() or not p.is_file() for p in path.iterdir()
    ):
        raise ValueError("unexpected files")
    m = json.loads((path / "manifest.json").read_text())
    if m != {
        k: dict(bytes=(path / k).stat().st_size, sha256=sha(path / k)) for k in FILES - {"manifest.json"}
    }:
        raise ValueError("manifest mismatch")
    cfg = json.loads((path / "recipe.json").read_text())
    ls = cfg["fp16_layers"]
    if (
        not 1 <= len(ls) <= 10
        or ls != sorted(set(ls))
        or not set(ls) <= set(range(6, 18))
        or cfg != schema(ls)
    ):
        raise ValueError("invalid recipe")
    total = sum(p.stat().st_size for p in path.iterdir()) + LOCK["base"]["total"]
    if total >= compact.LIMIT:
        raise ValueError("over budget")
    t = mx.load(str(path / WEIGHT))
    compact.validate(t, compact.shapes(base), ls)
    return t, dict(
        fp16_layers=ls,
        combined_bytes=total,
        headroom=compact.LIMIT - total,
        tensors=len(t),
        mixed_sha256=m[WEIGHT]["sha256"],
    )


def attach_mixed(model, path, work):
    ts, info = audit(path, locate(work, "base"))
    compact.install(model, ts, info["fp16_layers"])
    return info


def build(work, source, out, n):
    if out.exists():
        raise FileExistsError("choose a fresh mixed output folder")
    base, raw_dir = locate(work, "base"), locate(work, "source")
    verify(base, "base")
    verify(raw_dir, "source")
    compact.audit(source)
    prime = compact.raw_paths(raw_dir)[1] / "adapter_model.safetensors"
    q8 = source / compact.WEIGHT
    rows = measure(q8, prime)
    layers = choose(rows, n)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        path = Path(tmp) / "candidate"
        path.mkdir()
        with safe_open(str(prime), framework="numpy") as fp, safe_open(str(q8), framework="numpy") as q:
            tensors = {
                k: q.get_tensor(k)
                for k in q.keys()
                if not (int(k[1:3]) in layers and k.split(".")[1] in ("gu", "dn"))
            }
            for i in layers:
                for side in ["gu", "dn"]:
                    tensors[f"l{i:02d}.{side}.fp16"] = raw(fp, i, side).astype(np.float16)
            save_file(tensors, str(path / WEIGHT))
            del tensors
        gc.collect()
        (path / "recipe.json").write_text(json.dumps(schema(layers), indent=2, sort_keys=True) + "\n")
        for f in ("LICENSE", "NOTICE"):
            shutil.copyfile(source / f, path / f)
        with (path / "NOTICE").open("a") as f:
            f.write(
                "\nMixed research variant. Selected private factors are rounded from the original FP32 sources to FP16. See recipe.json.\n"
            )
        (path / "README.md").write_text(
            "# Experimental mixed Inkling adapter\n\nTen or fewer middle layers use FP16 private expert factors. Other layers use Q8. See the exact map and revisions in recipe.json. Use the research loader in lab/precision.py with the separate packed base. This candidate is for local measurement. No quality or throughput claim has been established.\n"
        )
        meta = {
            k: dict(bytes=(path / k).stat().st_size, sha256=sha(path / k)) for k in FILES - {"manifest.json"}
        }
        (path / "manifest.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
        _, info = audit(path, base)
        path.rename(out)
    return info | dict(
        q8_relative_rmse=residual(rows, []), mixed_relative_rmse=residual(rows, layers), layer_scores=rows
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--work", type=Path, default=Path("work"))
    p.add_argument("--source", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--count", type=int, default=10)
    a = p.parse_args()
    print(
        json.dumps(
            build(a.work, a.source or a.work / "candidate", a.out or a.work / "mixed", a.count), indent=2
        )
    )
