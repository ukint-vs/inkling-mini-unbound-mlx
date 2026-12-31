"""Research-only static 6-bit expert adapter. Source matrices come from the original FP32 file."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import compact
import mlx.core as mx
import numpy as np
from fetch import LOCK, locate, sha, verify
from precision import raw
from safetensors import safe_open
from safetensors.numpy import save_file

WEIGHT = "inkling-expert-q6.safetensors"
FILES = (compact.ALLOWED - {compact.WEIGHT}) | {WEIGHT}


def pack(x):
    if not np.isfinite(x).all() or np.max(np.abs(x)) > 65504 / 1024:
        raise ValueError("unsafe Q6 scale range")
    q, s, b = mx.quantize(mx.array(x * 1024.0), bits=6, group_size=32)
    return q, s.astype(mx.float16), b.astype(mx.float16)


def route(x, ids, parts, transpose, k):
    idx = ids.reshape(-1).astype(mx.uint32)
    left = mx.arange(idx.size, dtype=mx.uint32) // k
    y = mx.gather_qmm(
        x[:, None, :].astype(mx.float16),
        *parts,
        lhs_indices=left,
        rhs_indices=idx,
        transpose=transpose,
        group_size=32,
        bits=6,
    )
    return y[:, 0, :].astype(mx.float32) / 1024.0


class SixBit:
    # The compact loader validated 24 layers, shared gate/up inputs and unit scales.
    def gate_up(self, x, ids):
        x = x.reshape(-1, self.a.shape[1]).astype(self.a.dtype)
        return route(x @ self.a.T, ids, self.gu, True, self.k)

    def down(self, act, ids, weights):
        z = route(act.reshape(ids.size, -1), ids, self.dn, False, 1)
        w = weights.reshape(-1, self.k, 1).astype(mx.float32)
        return (z.reshape(-1, self.k, z.shape[-1]) * w).sum(axis=1) @ self.bt.astype(mx.float32)


def selftest():
    # Exercise the actual projection dimensions and both transpose paths, independently of the model.
    rng = np.random.default_rng(603)
    idx = np.array([3, 1, 7, 5, 6, 2, 0, 4, 0, 3, 6, 4, 1, 7, 2, 5], dtype=np.int32)
    checks = []
    for width, transpose, k in [(2304, True, 8), (1152, False, 1)]:
        a = rng.normal(0, 0.002, (8, width, 32)).astype("f")
        x = rng.normal(0, 0.2, (len(idx) // k, 32 if transpose else width)).astype("e")
        parts = pack(a)
        ref = (
            np.asarray(
                mx.dequantize(parts[0], *(v.astype(mx.float32) for v in parts[1:]), bits=6, group_size=32)
            )
            / 1024
        )
        wanted = np.stack(
            [x[i // k].astype("f") @ (ref[j].T if transpose else ref[j]) for i, j in enumerate(idx)]
        )
        got = np.asarray(route(mx.array(x), mx.array(idx), parts, transpose, k))
        if not np.isfinite(got).all():
            raise ValueError("nonfinite Q6 projection")
        rel = float(np.linalg.norm(wanted - got) / np.linalg.norm(wanted))
        if rel > 0.01:
            raise ValueError(("Q6 gather versus dequantized FP32", rel))
        checks.append(rel)
    return checks


def recipe():
    return compact.recipe() | dict(private_bits=6, format="inkling-shared-expert-q6-research-v1")


def read(path, base):
    if {p.name for p in path.iterdir()} != FILES or any(
        p.is_symlink() or not p.is_file() for p in path.iterdir()
    ):
        raise ValueError("unexpected Q6 payload")
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest != {
        f: dict(bytes=(path / f).stat().st_size, sha256=sha(path / f)) for f in FILES - {"manifest.json"}
    }:
        raise ValueError("Q6 manifest mismatch")
    if json.loads((path / "recipe.json").read_text()) != recipe():
        raise ValueError("Q6 layout mismatch")
    total = sum(p.stat().st_size for p in path.iterdir())
    a = mx.load(str(path / WEIGHT))
    compact.validate(a, compact.shapes(base), private_bits=6)
    info = dict(
        adapter_bytes=total,
        weight_sha256=manifest[WEIGHT]["sha256"],
        base_plus_adapter=LOCK["base"]["total"] + total,
        with_dspark=LOCK["base"]["total"] + total + LOCK["dspark"]["total"],
    )
    if info["with_dspark"] >= compact.LIMIT:
        raise ValueError("over 6 GB including drafter")
    return a, info


def build(work):
    dest = work / "q6"
    base = locate(work, "base")
    verify(base, "base")
    if dest.exists():
        return read(dest, base)[1]
    source = locate(work, "source")
    verify(source, "source")
    old = work / "candidate"
    compact.audit(old)
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        p = Path(tmp) / "q6"
        p.mkdir()
        with (
            safe_open(
                str(compact.raw_paths(source)[1] / "adapter_model.safetensors"), framework="numpy"
            ) as prime,
            safe_open(str(old / compact.WEIGHT), framework="numpy") as q,
        ):
            t = {k: q.get_tensor(k) for k in q.keys() if k.split(".")[1] not in ("gu", "dn")}
            for i in range(24):
                for side in ["gu", "dn"]:
                    for sub, v in zip("qsz", pack(raw(prime, i, side)), strict=True):
                        t[f"l{i:02d}.{side}.{sub}"] = np.array(v)
                mx.clear_cache()
            save_file(t, str(p / WEIGHT))
            with safe_open(str(p / WEIGHT), framework="numpy") as stored:
                if set(stored.keys()) != set(t) or not all(
                    np.array_equal(t[k], stored.get_tensor(k)) for k in t
                ):
                    raise ValueError("Q6 serialization mismatch")
        del t
        for name in ["LICENSE", "NOTICE"]:
            shutil.copyfile(old / name, p / name)
        with (p / "NOTICE").open("a") as f:
            f.write(
                "\nResearch variant. Expert private updates quantized from FP32 to 6 bits with MLX. See recipe.json.\n"
            )
        (p / "README.md").write_text(
            "# Experimental Q6 adapter\n\nApply with lab/q6.py to the exact separate base in recipe.json. Shared and attention factors use FP16. Private expert factors use MLX affine six-bit groups of 32 along rank with a scale multiplier of 1024. Research only. The adapter, base, and optional drafter are independent inputs. No quality or performance guarantee.\n"
        )
        (p / "recipe.json").write_text(json.dumps(recipe(), sort_keys=True, indent=2) + "\n")
        meta = {f: dict(bytes=(p / f).stat().st_size, sha256=sha(p / f)) for f in FILES - {"manifest.json"}}
        (p / "manifest.json").write_text(json.dumps(meta, sort_keys=True, indent=2) + "\n")
        _, info = read(p, base)
        p.rename(dest)
        return info


def attach(model, work):
    ts, info = read(work / "q6", locate(work, "base"))
    compact.install(model, ts, expert_class=SixBit)
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", default=Path("work"), type=Path)
    args = parser.parse_args()
    print(json.dumps(dict(errors=selftest(), payload=build(args.work)), indent=2))
