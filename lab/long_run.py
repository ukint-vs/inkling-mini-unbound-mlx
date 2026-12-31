"""Build a local evidence ledger. One model and length per fresh subprocess."""

import argparse
import fcntl
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from collections import Counter

from fetch import LOCK, locate, sha, verify
from long_runtime import LLAMA, LLAMA_REV, WORK, Metal, Official, package_info, request
from long_tasks import (
    CONTROLS,
    LENGTHS,
    LIMIT,
    MODES,
    PRIMARY,
    PROFILES,
    Inputs,
    chosen,
    inventory,
    locked_plan,
    plan,
    prepared,
    row_seed,
    select,
)
from tasks import ROOT, digest, grade, reason

OUTPUT = ROOT / "results/local/long-v3"
FROZEN = WORK / "long-environment.json"


def dumps(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True)


def emit(path, x):
    with path.open("a") as f:
        f.write(dumps(x) + "\n")
        f.flush()
        os.fsync(f.fileno())


def bank(seed):
    return OUTPUT / f"seed-{seed}"


def journal(root, n, mode):
    return root / str(n) / (mode + ".jsonl")


def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        str(locate(WORK, "base")), local_files_only=True, trust_remote_code=False
    )


def codehash():
    files = sorted(
        p
        for p in (ROOT / "lab").glob("*")
        if p.is_file()
        and p.suffix in (".json", ".py", ".html")
        and p.name not in {"chat.py", "get_release.py", "evidence.py"}
    )
    files += [
        ROOT / "requirements.txt",
        ROOT / "open-source/inkling-expert-lora-v2.patch",
        ROOT / "fixtures/long-lock.json",
    ]
    return digest({str(p.relative_to(ROOT)): sha(p) for p in files})


def hardware():
    from importlib.metadata import version

    import mlx.core as mx
    import native

    if (
        platform.system() != "Darwin"
        or platform.machine() != "arm64"
        or not mx.metal.is_available()
    ):
        raise RuntimeError("requires Apple Silicon Metal")
    dev = native.env()
    chip = subprocess.check_output(
        ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
    ).strip()
    mem = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"]))
    if "M4 Max" not in chip or abs(mem / (1024**3) - 36) > 0.2:
        raise RuntimeError(f"expected M4 Max 36 GB, found {chip} {mem} bytes")
    gpu = json.loads(
        subprocess.check_output(["system_profiler", "SPDisplaysDataType", "-json"])
    )["SPDisplaysDataType"]
    gpucores = [
        str(d.get("sppci_cores", "unreported"))
        for d in gpu
        if "M4 Max" in str(d.get("sppci_model", ""))
    ]
    return dict(
        dev,
        chip=chip,
        ram_bytes=mem,
        gpu_cores=gpucores,
        packages={
            k: version(k)
            for k in [
                "mlx-metal",
                "mlx-lm",
                "transformers",
                "tokenizers",
                "numpy",
                "safetensors",
                "psutil",
            ]
        },
    )


def gitinfo(name, wanted, dirty):
    p = WORK / name

    def git(*args):
        return subprocess.check_output(["git", "-C", str(p), *args], text=True)

    rev = git("rev-parse", "HEAD").strip()
    if rev != wanted:
        raise ValueError(name + " revision")
    mods = git("diff", "HEAD", "--binary")
    if bool(mods) != dirty:
        raise ValueError(name + " tracked files unexpected")
    sources = (
        sorted(x for x in (p / "runtime_mlx").rglob("*.py") if x.is_file())
        if dirty
        else []
    )
    return dict(
        rev=rev,
        diff=digest(mods),
        runtime=digest({str(x.relative_to(p)): sha(x) for x in sources}),
    )


def freeze():
    import compact

    return dict(
        machine=hardware(),
        code=codehash(),
        llama=gitinfo("llama.cpp", LLAMA_REV, False),
        lamq=gitinfo("lookatmyquant", compact.RUNTIME, True),
        revisions={
            k: LOCK[k]["revision"] for k in ["source", "official", "dspark", "base"]
        },
        params=dict(
            reasoning="low",
            temperature=0.6,
            top_p=1,
            top_k=0,
            limit=LIMIT,
            cache=False,
            kv="f16",
            shared_loop_kv=False,
            dspark_mode="dspark_adaptive_sample",
            llama_fit=False,
            chunk=2048,
            ubatch_llama=512,
        ),
    )


def preflight():
    environment = freeze()
    for k in environment["revisions"]:
        verify(locate(WORK, k), k)
    if not LLAMA.is_file():
        raise ValueError("missing server")
    if locked_plan(tokenizer()) != plan():
        raise ValueError("long input lock differs")
    packages = {m: package_info(m) for m in MODES}
    p = dict(environment, packages=packages)
    if FROZEN.exists() and json.loads(FROZEN.read_text()) != p:
        raise ValueError(
            "changed installation. Keep the original handoff and begin in a fresh directory"
        )
    FROZEN.write_text(dumps(p) + "\n")
    print(
        "Verified all",
        len(plan()["items"]) * 2,
        "inputs. Deployment bytes including drafter where used",
    )
    for k, v in packages.items():
        print(k, v["total_bytes"])


def header(frozen, mode, n, seed):
    return dict(protocol=3, mode=mode, n=n, seed=seed, environment=frozen)


def validate(t, r, h, lock):
    n = h["n"]
    mode = h["mode"]
    draft = mode in (*PRIMARY[1:], "stock")
    cap = LIMIT[t["section"]]
    if (
        r["section"] != t["section"]
        or r["prompt_tokens"] != n
        or r["input_sha256"] != lock["items"][t["id"]][str(n)]["sha256"]
        or r["request_seed"] != row_seed(h["seed"], t["id"])
        or r["cap"] != cap
        or r["cache_tokens"] != 0
        or not 0 < r["generated_tokens"] <= cap
    ):
        raise ValueError("input, cache or budget mismatch")
    if (mode in CONTROLS and t["section"] != "speed") or (
        mode == "stock" and t["section"] not in ("behavior", "speed")
    ):
        raise ValueError("control should be speed only")
    expected = (
        "llama.cpp"
        if mode == "official"
        else ("dspark_adaptive_sample" if draft else "serial")
    )
    if (
        r["engine"] != expected
        or (draft and r["generated_tokens"] > 1 and r["draft_checks"] <= 0)
        or (not draft and r["draft_checks"])
    ):
        raise ValueError("inconsistent draft metadata")
    if type(r["finished"]) is not bool or r["hit_budget"] is not (
        r["generated_tokens"] == cap and not r["finished"]
    ):
        raise ValueError("finish flags")
    if r["ok"] is not grade(t, r["answer"], r["finished"]) or r["status"] != reason(
        t, r["answer"], r["finished"]
    ):
        raise ValueError("grade drift")
    for k in ["elapsed_s", "prefill_s", "prefill_tps", "peak_rss_bytes", "samples"]:
        if not r[k] or not math.isfinite(r[k]) or r[k] <= 0:
            raise ValueError("invalid measurement " + k)
    if not math.isclose(
        r["prefill_s"], r["model_prefill_s"] + r["draft_prefill_s"]
    ) or not math.isclose(r["prefill_tps"], n / r["prefill_s"]):
        raise ValueError("prefill arithmetic")
    if r["generated_tokens"] > 1 and (
        not r["decode_tps"]
        or r["decode_s"] <= 0
        or not math.isclose(
            r["decode_tps"], (r["generated_tokens"] - 1) / r["decode_s"]
        )
    ):
        raise ValueError("decode timing")
    if (
        not isinstance(r["answer"], str)
        or r["samples"] < 2
        or (r["peak_footprint_bytes"] is not None and r["peak_footprint_bytes"] <= 0)
    ):
        raise ValueError("invalid model or sampler result")
    if (mode == "official") != (r["peak_mlx_bytes"] is None):
        raise ValueError("wrong memory counter")
    if r["row_sha256"] != digest({k: v for k, v in r.items() if k != "row_sha256"}):
        raise ValueError("damaged journal")


def load(path, h, tasks, lock):
    if not path.exists():
        return {}
    lines = path.read_text().splitlines()
    if not lines or json.loads(lines[0]) != h:
        raise ValueError(f"journal header mismatch {path}")
    rows = {}
    for line in lines[1:]:
        r = json.loads(line)
        key = r["id"]
        if key not in tasks or key in rows:
            raise ValueError("unknown or duplicate question")
        validate(tasks[key], r, h, lock)
        rows[key] = r
    return rows


def add(result, t, h, lock):
    key = t["id"]
    ans = result["answer"]
    done = result["finished"]
    row = dict(
        result,
        id=key,
        section=t["section"],
        input_sha256=lock["items"][key][str(h["n"])]["sha256"],
        request_seed=row_seed(h["seed"], key),
        cap=LIMIT[t["section"]],
        ok=grade(t, ans, done),
        status=reason(t, ans, done),
        time_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    row["row_sha256"] = digest(row)
    validate(t, row, h, lock)
    return row


def cell(profile, mode, n, seed):
    from native import tokenize

    env = json.loads(FROZEN.read_text())
    if (
        freeze() != {k: v for k, v in env.items() if k != "packages"}
        or package_info(mode) != env["packages"][mode]
    ):
        raise ValueError("environment changed since setup")
    lock = plan()
    h = header(env, mode, n, seed)
    path = journal(bank(seed), n, mode)
    if digest(inventory()) != lock["tasks"] or lock["profiles"][profile] != [
        t["id"] for t in select(profile)
    ]:
        raise ValueError("unexpected task selection")
    path.parent.mkdir(exist_ok=True, parents=True)
    todo = chosen(profile, mode)
    tasks = {t["id"]: t for t in inventory()}
    rows = load(path, h, tasks, lock)
    pending = [t for t in todo if t["id"] not in rows]
    print(mode, n, profile, "pending", len(pending), "of", len(todo), flush=True)
    if not pending:
        return
    tok = tokenizer()
    assembler = Inputs(tok)
    engine = Official(n, tok) if mode == "official" else Metal(mode)
    try:
        warm = tokenize(tok, "What is two plus three? Respond with one integer.", "low")
        pilot = request(engine, tok, warm, 192, 220)
        print(
            "Warmup",
            mode,
            getattr(engine, "offload", "MLX Metal"),
            pilot["engine"],
            pilot["generated_tokens"],
            pilot["finished"],
            flush=True,
        )
        warm_log = path.parent / (mode + ".warmups.jsonl")
        emit(
            warm_log,
            dict(
                offload=getattr(engine, "offload", "MLX Metal"),
                warmup=pilot,
                mode=mode,
                length=n,
                profile=profile,
                seed=seed,
                time_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            ),
        )
        if not path.exists():
            emit(path, h)
        for i, t in enumerate(pending, 1):
            ids = prepared(assembler, t, n, lock)
            r = add(
                request(engine, tok, ids, LIMIT[t["section"]], row_seed(seed, t["id"])),
                t,
                h,
                lock,
            )
            emit(path, r)
            print(
                mode,
                n,
                f"{i}/{len(pending)}",
                t["id"],
                round(r["elapsed_s"], 2),
                "s",
                r["generated_tokens"],
                "generated",
                flush=True,
            )
    finally:
        engine.close()


def grid(profile, seed):
    modes = list(MODES)
    random.Random(seed).shuffle(modes)
    failures = []
    for n, order in zip(LENGTHS, [modes, modes[::-1]], strict=True):
        for mode in order:
            cmd = [sys.executable, __file__, "cell", profile, str(seed), mode, str(n)]
            ret = subprocess.run(cmd).returncode
            if ret:
                failures.append((mode, n, ret))
                print("failed cell", failures[-1], flush=True)
    if failures:
        raise SystemExit(f"INCOMPLETE. No substitutions. Failed cells {failures}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("op", choices=["preflight", "counts", "grid", "cell"])
    p.add_argument("profile", nargs="?", default="screen", choices=PROFILES)
    p.add_argument("seed", nargs="?", default=41, type=int)
    p.add_argument("mode", nargs="?", choices=MODES)
    p.add_argument("length", nargs="?", type=int, choices=LENGTHS)
    a = p.parse_args()
    if not 0 <= a.seed < 2147483646:
        p.error("seed range")
    if a.op == "preflight":
        return preflight()
    if a.op == "counts":
        for profile in PROFILES:
            print(
                profile,
                dict(Counter(t["section"] for t in select(profile))),
                "requests",
                2 * sum(len(chosen(profile, m)) for m in MODES),
            )
        return
    if a.op == "cell":
        if a.mode is None or a.length is None:
            p.error("cell requires profile, seed, mode and length")
        return cell(a.profile, a.mode, a.length, a.seed)
    WORK.mkdir(exist_ok=True)
    with (WORK / "long-grid.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        grid(a.profile, a.seed)


if __name__ == "__main__":
    main()
