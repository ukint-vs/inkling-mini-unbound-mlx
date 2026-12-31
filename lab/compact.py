"""Compact resident Inkling adapter v1. No pickle, remote code or merge of base weights."""

import argparse
import gc
import json
import shutil
import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np
from fetch import LOCK, locate, sha, verify
from runtime_mlx import lora_io
from runtime_mlx.inkling.expert_lora import ExpertLoRA, prepare
from runtime_mlx.inkling.model import _ATTN_PROJECTIONS, Inkling2Config
from safetensors.numpy import save_file

ROOT = Path(__file__).resolve().parents[1]
FORMAT = "inkling-shared-expert-v1"
LIMIT = 6_000_000_000
WEIGHT = "inkling-expert-q8.safetensors"
ALLOWED = {WEIGHT, "recipe.json", "LICENSE", "NOTICE", "README.md", "manifest.json"}
RUNTIME = "6d20b8939557bb0fba8fbeffd49f2e03d78d960b"


def raw_paths(root):
    return [Path(root) / "lora_v2.1/peft-r64", Path(root) / "lora-v3.1"]


def recipe():
    return dict(
        format=FORMAT,
        base=LOCK["base"]["repo"],
        base_revision=LOCK["base"]["revision"],
        source=LOCK["source"]["repo"],
        source_revision=LOCK["source"]["revision"],
        source_files=LOCK["source"]["files"],
        upstream_revision=RUNTIME,
        attention_ranks=[64, 32],
        private_bits=8,
        scale=1024,
        group_size=32,
        layers=24,
        visits=48,
        base_bytes=LOCK["base"]["total"],
        vision=False,
        scale_per_adapter=[1.0, 1.0],
    )


def shapes(base):
    indexes = {}
    for i in range(24):
        meta = json.loads((Path(base) / f"layer_{i:02d}_meta.json").read_text())["linears"]
        for k in _ATTN_PROJECTIONS.values():
            indexes[f"layers.{i}." + k] = (meta[k]["m"], meta[k]["n"])
    return indexes


def expected(dims):
    fields = {}
    for i in range(24):
        tag = f"l{i:02d}."
        for attr, k in _ATTN_PROJECTIONS.items():
            m, n = dims[f"layers.{i}." + k]
            for r in [32] if attr == "rel_lin" else [64, 32]:
                fields[tag + f"{attr}.{r}.a"] = ((r, n), mx.float16)
                fields[tag + f"{attr}.{r}.b"] = ((m, r), mx.float16)
        for field in ["gu_a", "dn_bt"]:
            fields[tag + field] = ((32, 2304), mx.float16)
        for k, m in [("gu", 2304), ("dn", 1152)]:
            fields[tag + k + ".q"] = ((128, m, 8), mx.uint32)
            for f in "sz":
                fields[tag + k + "." + f] = ((128, m, 1), mx.float16)
    if len(fields) != 720:
        raise ValueError("unexpected number of tensors")
    return fields


def validate(tensors, dims, promoted=(), private_bits=8):
    if private_bits not in (6, 8):
        raise ValueError("unsupported private bits")
    spec = expected(dims)
    for k in list(spec):
        if k.endswith(".q"):
            shape, dt = spec[k]
            spec[k] = (shape[:-1] + (private_bits,), dt)
    for i in promoted:
        for side, width in (("gu", 2304), ("dn", 1152)):
            k = f"l{i:02d}.{side}."
            for suffix in "qsz":
                del spec[k + suffix]
            spec[k + "fp16"] = ((128, width, 32), mx.float16)
    if set(tensors) != set(spec):
        raise ValueError("missing or extra tensors")
    valid = []
    for key, (shape, dt) in spec.items():
        t = tensors[key]
        if t.shape != shape or t.dtype != dt:
            raise ValueError(f"bad shape or dtype for {key}")
        if dt == mx.float16:
            valid.append(mx.isfinite(t).all())
    if not mx.stack(valid).all().item():
        raise ValueError("nonfinite factors")


def encode(base, source, out):
    verify(base, "base")
    verify(source, "source")
    dims = shapes(base)
    cfg = Inkling2Config.from_json(base / "config.json")
    adapters = lora_io.load_adapters(raw_paths(source), inkling_experts=True)
    groups, by_layer, stats = prepare(adapters, dims, cfg, False, True)
    if stats != dict(adapters=2, matched_matrices=336, expert_matrices=72, unmatched_matrices=0):
        raise ValueError(stats)
    packed = {}
    for i in range(24):
        tag = f"l{i:02d}."
        for attr, k in _ATTN_PROJECTIONS.items():
            for a, b, s in groups[f"layers.{i}." + k]:
                if s != 1:
                    raise ValueError("non-unit scale")
                for suffix, m in [("a", a), ("b", b)]:
                    name = tag + f"{attr}.{a.shape[0]}.{suffix}"
                    if name in packed:
                        raise ValueError(name)
                    packed[name] = mx.array(m, dtype=mx.float16)
        (w,) = by_layer[i]
        if w.up is not None or w.dn_scale != 1 or not isinstance(w.gu_scale, float) or w.gu_scale != 1:
            raise ValueError("release v1 only supports tied unit-scale factors")
        packed[tag + "gu_a"] = w.a
        packed[tag + "dn_bt"] = w.bt
        for k, triple in [("gu", w.gu), ("dn", w.dn)]:
            for suffix, t in zip("qsz", triple, strict=True):
                packed[tag + k + "." + suffix] = t
    validate(packed, dims)
    del adapters, groups, by_layer
    gc.collect()
    mx.clear_cache()
    np_tensors = {name: np.ascontiguousarray(t) for name, t in packed.items()}
    save_file(np_tensors, str(out / WEIGHT))
    (out / "recipe.json").write_text(json.dumps(recipe(), indent=2, sort_keys=True) + "\n")
    for name in ["LICENSE", "NOTICE", "README.md"]:
        shutil.copyfile(ROOT / "model" / name, out / name)
    payload = {
        name: {"bytes": (out / name).stat().st_size, "sha256": sha(out / name)}
        for name in ALLOWED - {"manifest.json"}
    }
    (out / "manifest.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    z = read(out, base)
    if not all(np.array_equal(np.asarray(z[k]), v) for k, v in np_tensors.items()):
        raise ValueError("serialization mismatch")
    return stats


def audit(folder):
    folder = Path(folder)
    if {p.name for p in folder.iterdir()} != ALLOWED or any(
        p.is_symlink() or not p.is_file() for p in folder.iterdir()
    ):
        raise ValueError("staging must contain exactly the six regular release files")
    meta = json.loads((folder / "manifest.json").read_text())
    if set(meta) != ALLOWED - {"manifest.json"}:
        raise ValueError("unexpected manifest")
    if json.loads((folder / "recipe.json").read_text()) != recipe():
        raise ValueError("wrong base or format")
    total = sum(p.stat().st_size for p in folder.iterdir())
    for k in meta:
        if meta[k] != {"bytes": (folder / k).stat().st_size, "sha256": sha(folder / k)}:
            raise ValueError("checksum: " + k)
    n = LOCK["base"]["total"] + total
    if n >= LIMIT:
        raise ValueError("above decimal budget")
    return dict(
        base=LOCK["base"]["total"],
        adapter_and_docs=total,
        combined_bytes=n,
        headroom=LIMIT - n,
        tensors=720,
        sha256=meta[WEIGHT]["sha256"],
    )


def read(folder, base):
    audit(folder)
    data = mx.load(str(Path(folder) / WEIGHT))
    validate(data, shapes(base))
    return data


def attach(model, folder):
    inner = model.inner
    if inner.split is not None or inner.cfg.moe_k_max != 8 or inner.cfg.moe_ratio_thr > 0:
        raise ValueError("resident model with fixed top eight required")
    return install(model, read(folder, inner.packed_dir))


def install(model, t, promoted=(), expert_class=ExpertLoRA):
    inner = model.inner
    if inner.split is not None or inner.cfg.moe_k_max != 8 or inner.cfg.moe_ratio_thr > 0:
        raise ValueError("resident model with fixed top eight required")
    prepared = {}
    experts = {}
    for i in range(24):
        tag = f"l{i:02d}."
        for attr, k in _ATTN_PROJECTIONS.items():
            entries = []
            for r in [32] if attr == "rel_lin" else [64, 32]:
                prefix = tag + f"{attr}.{r}."
                entries.append((t[prefix + "a"].T, t[prefix + "b"].T, 1.0))
            prepared[f"layers.{i}." + k] = entries
        w = object.__new__(expert_class)
        w.k = 8
        w.a, w.bt = t[tag + "gu_a"], t[tag + "dn_bt"]
        if i in promoted:
            w.gu, w.dn = t[tag + "gu.fp16"], t[tag + "dn.fp16"]
        else:
            w.gu = tuple(t[tag + "gu." + s] for s in "qsz")
            w.dn = tuple(t[tag + "dn." + s] for s in "qsz")
        w.gu_scale = w.dn_scale = 1.0
        w.up = None
        experts[i] = [w]
    if sum(map(len, prepared.values())) != 264 or len(experts) != 24:
        raise ValueError("incomplete adapter")
    inner._install_lora_stack(prepared, experts)
    return dict(adapters=2, matched_matrices=336, expert_matrices=72, unmatched_matrices=0)


def build(base, source, target):
    if target.exists():
        raise FileExistsError("Choose a fresh staging directory")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as d:
        out = Path(d) / "candidate"
        out.mkdir()
        print(encode(base, source, out))
        result = audit(out)
        out.rename(target)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["build", "verify"])
    p.add_argument("--work", type=Path, default=Path("work"))
    p.add_argument("--out", type=Path, default=Path("work/candidate"))
    a = p.parse_args()
    base = locate(a.work, "base")
    if a.action == "build":
        report = build(base, locate(a.work, "source"), a.out)
    else:
        verify(base, "base")
        read(a.out, base)
        report = audit(a.out)
    print(json.dumps(report, indent=2))
