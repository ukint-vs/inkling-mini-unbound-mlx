"""Isolated, paired Apple Silicon runs. Only project-owned MLX processes are used."""

import argparse
import fcntl
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
from fetch import LOCK, locate, sha, verify
from long_run import add, codehash, emit, gitinfo, hardware, load, tokenizer
from long_runtime import WORK, Metal, package_info, request
from long_tasks import LENGTHS, LIMIT, Inputs, prepared, row_seed, token_hash
from shortlist_cases import ARMS, LOCKFILE, MODELS, SEEDS, cases, lock, locked, table
from tasks import ROOT, digest

RESULT = ROOT / "results/local/shortlist"
RUNTIME = "dspark-runtime"
PATCH = ROOT / "open-source/inkling-dspark-shortlist.patch"
READY = WORK / "shortlist-environment.json"
STAGES = ("probe", "bench", "audit")


def schedule(stage):
    """One seed per rotation, one fresh process per arm and length."""
    arms = ARMS if stage != "audit" else ARMS[:2]
    for i, seed in enumerate(SEEDS if stage == "bench" else SEEDS[:1]):
        run = arms[i:] + arms[:i]
        for n in LENGTHS if i % 2 == 0 else LENGTHS[::-1]:
            for arm in run if n == 32768 else run[::-1]:
                yield n, seed, arm


def protocol():
    return dict(
        version=1,
        code=codehash(),
        lock=sha(LOCKFILE),
        patch=sha(PATCH),
        tree="linear",
        adaptive=True,
        temperature=0.6,
        top_k=0,
        top_p=1.0,
        kv="fp16",
        prefill_chunk=2048,
        ngram=False,
        limits=LIMIT,
        source={k: LOCK[k]["revision"] for k in ("base", "source", "dspark")},
        draft_sha256=LOCK["dspark"]["files"]["mtp_4bit.safetensors"]["sha256"],
    )


def environment():
    import inspect

    import compact
    from runtime_mlx.inkling import generate

    if Path(generate.__file__).resolve() != (WORK / RUNTIME / "runtime_mlx/inkling/generate.py").resolve():
        raise RuntimeError("wrong checkout on PYTHONPATH")
    if "sampling_shortlist" not in inspect.signature(generate.stream_dspark).parameters:
        raise RuntimeError("requires the DSpark sampling patch")
    return dict(protocol=protocol(), machine=hardware(), runtime=gitinfo(RUNTIME, compact.RUNTIME, True))


def prepare():
    current = environment()
    for k in ["base", "source", "dspark"]:
        verify(locate(WORK, k), k)
    if locked(tokenizer()) != json.loads(LOCKFILE.read_text()):
        raise ValueError("input lock drift")
    current["packages"] = {k: package_info(k) for k in MODELS}
    if READY.exists() and json.loads(READY.read_text()) != current:
        raise ValueError("environment changed, use a clean copy")
    READY.write_text(json.dumps(current, indent=2) + "\n")
    print("Verified full codec, exact prompt IDs, model builds and draft layout", lock()["table"])


def read_env():
    env = json.loads(READY.read_text())
    if env["protocol"] != protocol():
        raise ValueError("settings changed, use a fresh handoff directory")
    return env


def header(stage, model, n, seed, arm, env, layout):
    return dict(
        mode=model,
        stage=stage,
        n=n,
        seed=seed,
        arm=arm,
        plan=layout["arms"][arm],
        protocol=1,
        environment=digest(env),
    )


def path_for(root, h):
    return root / h["mode"] / h["stage"] / str(h["n"]) / (str(h["seed"]) + "-" + h["arm"] + ".jsonl")


def check_arm(row, h):
    opt = "default" if h["arm"] == "default" else "empirical"
    if row["sampling_shortlist"] != opt or row["head_sha256"] != h["plan"]["vocab_sha256"]:
        raise ValueError("wrong effective draft vocabulary")
    if row["sampling_rows"] != (h["plan"]["width"] if row["draft_checks"] else 0):
        raise ValueError("observed proposal shape differs from locked vocabulary")
    if (
        row["serial_steps"] < 0
        or row["draft_checks"] < 0
        or row["serial_steps"] + row["draft_checks"] > row["generated_tokens"] - 1
    ):
        raise ValueError("inconsistent verifier counters")
    if row["draft_checks"] and not (row["tokens_per_check"] and 1 <= row["tokens_per_check"] <= 8):
        raise ValueError("invalid tokens per check")


def loaded(root, h, questions, lk):
    rows = load(path_for(root, h), h, {q["id"]: q for q in questions}, lk)
    for r in rows.values():
        check_arm(r, h)
    return rows


class Arm(Metal):
    def __init__(self, mode, arm, layout):
        super().__init__(mode)
        self.head = self.eng.model.inner.lm_head
        if not self.head._fast or self.head.codec != "full":
            raise RuntimeError("expected full Metal output head")
        actual = table(self.head.order_np, self.drafter.shortlist_ids, self.head.stage.slices[4][1])
        if actual != layout:
            raise ValueError("wrong weights, vocabulary, or codec")
        self.plan = layout["arms"][arm]
        self.sampling_shortlist = "default" if arm == "default" else "empirical"
        if arm == "prefix":
            # Hold the projection width and sampler implementation fixed. Replace IDs in memory only.
            self.drafter.shortlist_ids = self.head.order_np[: self.plan["width"]].copy()

    def confirm_head(self):
        # Inspect the head actually cached by the warmup, outside the timed interval.
        cached = list(self.head._draft_cache.values())
        if len(cached) != 1:
            raise ValueError("wanted exactly one cached proposal head")
        ids = np.asarray(cached[0][3], dtype=np.int32)
        if len(ids) != self.plan["width"] or token_hash(ids) != self.plan["vocab_sha256"]:
            raise ValueError("wrong cached proposal head")
        return token_hash(ids)


def cell(stage, mode, n, seed, arm):
    from native import tokenize

    if (n, seed, arm) not in set(schedule(stage)):
        raise ValueError("outside registered trial matrix")
    env = read_env()
    if (
        environment() != {k: v for k, v in env.items() if k != "packages"}
        or package_info(mode) != env["packages"][mode]
    ):
        raise ValueError("runtime or model changed")
    lk = lock()
    h = header(stage, mode, n, seed, arm, env, lk["table"])
    path = path_for(RESULT, h)
    path.parent.mkdir(exist_ok=True, parents=True)
    qs = cases(stage)
    saved = loaded(RESULT, h, qs, lk)
    random.Random(seed + n).shuffle(qs)
    pending = [q for q in qs if q["id"] not in saved]
    if not pending:
        return
    tok = tokenizer()
    b = Inputs(tok)
    engine = Arm(mode, arm, lk["table"])
    try:
        warm = request(
            engine, tok, tokenize(tok, "What is two plus three? Respond with one integer.", "low"), 128, 220
        )
        actual = engine.confirm_head()
        if not warm["draft_checks"]:
            raise ValueError("warmup never drafted")
        check_arm(dict(warm, head_sha256=actual), h)
        emit(path.with_suffix(".warmups.jsonl"), dict(header=h, observed=actual, warmup=warm))
        if not path.exists():
            emit(path, h)
        for t in pending:
            ids = prepared(b, t, n, lk)
            metrics = request(engine, tok, ids, LIMIT[t["section"]], row_seed(seed, t["id"]))
            r = add(dict(metrics, head_sha256=actual), t, h, lk)
            check_arm(r, h)
            emit(path, r)
            print(
                stage,
                mode,
                n,
                seed,
                arm,
                t["id"],
                r["sampling_rows"],
                "rows",
                round(r["elapsed_s"], 2),
                "s",
                r["generated_tokens"],
                "tokens",
                flush=True,
            )
    finally:
        engine.close()


def grid(stage, mode):
    with (WORK / "shortlist.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fails = []
        for n, seed, arm in schedule(stage):
            rc = subprocess.run(
                [sys.executable, __file__, "cell", stage, mode, str(n), str(seed), arm]
            ).returncode
            if rc:
                fails.append((n, seed, arm, rc))
        if fails:
            raise SystemExit(f"Incomplete grid. Failed cells {fails}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["prepare", "grid", "cell"])
    p.add_argument("stage", choices=STAGES, nargs="?")
    p.add_argument("model", choices=MODELS, nargs="?")
    p.add_argument("length", choices=LENGTHS, type=int, nargs="?")
    p.add_argument("seed", choices=SEEDS, type=int, nargs="?")
    p.add_argument("arm", choices=ARMS, nargs="?")
    a = p.parse_args()
    if a.action == "prepare":
        return prepare()
    if not a.model:
        p.error("expected stage and model")
    if a.action == "grid":
        return grid(a.stage, a.model)
    cell(a.stage, a.model, a.length, a.seed, a.arm)


if __name__ == "__main__":
    main()
