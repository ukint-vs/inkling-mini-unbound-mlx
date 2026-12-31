"""Produce a resumable, final-answer-only journal from local Apple MLX or loopback servers."""

import argparse
import http.client
import json
import os
import platform
import time
from pathlib import Path

from fetch import LOCK, sha
from tasks import CAPS, ROOT, SUITES, check, digest, grade, reason

LLAMA = ("official", "glimmer-unbound")
REMOTE = ("glimmer-off", "glimmer-on", *LLAMA)
NATIVE = ("compact", "fp32", "stock", "v21", "halfattn", "q8", "mixed")
MODES = NATIVE + REMOTE


def server_call(mode, port, name, route, body=None):
    if mode not in REMOTE or not 1 <= port <= 65535:
        raise ValueError("invalid loopback configuration")
    headers = {"Content-Type": "application/json"}
    var = "LLAMA_API_KEY" if mode in LLAMA else "OMLX_API_KEY"
    if os.environ.get(var):
        headers["Authorization"] = "Bearer " + os.environ[var]
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    try:
        conn.request("POST" if body else "GET", "/v1/" + route, json.dumps(body) if body else None, headers)
        r = conn.getresponse()
        if r.status != 200:
            raise RuntimeError(
                f"Local {mode} HTTP {r.status}. Confirm ID, port, model support and sampling options."
            )
        return json.loads(r.read())
    finally:
        conn.close()


def request(mode, port, name, q, cap, seed):
    # “low” is model-specific, never an equal FLOP budget. Verify effective settings in server logs.
    kwargs = {"reasoning_effort": 0.2 if mode == "official" else "low"}
    body = dict(
        model=name,
        messages=[{"role": "user", "content": q}],
        stream=False,
        temperature=0.6,
        top_p=1.0,
        top_k=0,
        seed=seed,
        max_tokens=cap,
        chat_template_kwargs=kwargs,
    )
    if mode in LLAMA:
        body.update(cache_prompt=False)
    tick = time.perf_counter()
    data = server_call(mode, port, name, "chat/completions", body)
    elapsed = time.perf_counter() - tick
    choice = data["choices"][0]
    text = (choice["message"].get("content") or "").strip()
    if not isinstance(text, str) or any(
        s in text.lower()
        for s in ["<think>", "</think>", "<|content_thinking|>", "<|channel|>analysis", "<analysis>"]
    ):
        raise ValueError("Server exposes reasoning in the final field. Enable a reasoning parser first.")
    usage = data.get("usage") or {}
    if data.get("model") not in (None, name):
        raise ValueError("server returned a different model ID")
    return dict(
        answer=text,
        elapsed_s=elapsed,
        finished=choice.get("finish_reason") == "stop" and bool(text),
        hit_budget=choice.get("finish_reason") == "length",
        finish_reason=choice.get("finish_reason"),
        prompt_tokens=usage.get("prompt_tokens"),
        generated_tokens=usage.get("completion_tokens"),
        cache_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
    )


def engine(a, effort, cap):
    if a.mode in REMOTE:
        if not a.model or not a.settings:
            raise ValueError(
                "Specify --model from /v1/models and --settings with observed runtime, draft, KV cache and model revision."
            )
        listed = server_call(a.mode, a.port, a.model, "models")
        if a.model not in {s["id"] for s in listed["data"]}:
            raise ValueError("Wrong model ID for the local server")
        snap = LOCK[{"official": "official", "glimmer-unbound": "unbound"}.get(a.mode, "glimq")]
        sysmeta = dict(
            mode=a.mode,
            system=platform.mac_ver()[0],
            model_id=a.model,
            settings=a.settings,
            expected_repo=snap["repo"],
            expected_revision=snap["revision"],
            expected_assistant=LOCK["draft"]["revision"] if a.mode == "glimmer-on" else None,
            backend="loopback",
            activation_verified_by="operator only",
        )

        def respond(q, s):
            return request(a.mode, a.port, a.model, q, cap, s)
    else:
        from native import Native

        eng = Native(candidate=a.candidate)
        if a.mode == "mixed":
            if not a.mix_dir:
                raise ValueError("Supply --mix-dir pointing at the staged mixed adapter")
            from precision import attach_mixed

            extra = attach_mixed(eng.model, a.mix_dir, eng.work)
            eng.variant = "mixed"
        else:
            eng.set(a.mode)
            extra = {}
        sysmeta = eng.describe() | dict(backend="native", settings=a.settings, **extra)

        def respond(q, s):
            return eng.respond(q, effort, cap, s)

    return sysmeta, respond


def protocol(split, rows, seed):
    direct = split in ("pilot", "voice")
    return dict(
        name="five-questions-1",
        split=split,
        count=len(rows),
        suite_sha256=digest(rows),
        temperature=0.0 if direct else 0.6,
        top_p=1.0,
        effort="none" if direct else "low",
        token_cap=CAPS[split],
        seed=seed,
        sampling="greedy" if direct else "paired requests",
    )


def runner_hash():
    return digest({p.name: sha(p) for p in (ROOT / "lab").glob("*.py")})


def run(a):
    rows = check(a.suite, a.data)
    cfg = protocol(a.suite, rows, a.seed)
    if a.mode in REMOTE and cfg["effort"] == "none":
        raise ValueError("The forced-text pilots are Inkling diagnostics only.")
    if a.out.exists() and not a.resume:
        raise FileExistsError("Choose a fresh journal or use --resume")
    sysmeta, respond = engine(a, cfg["effort"], cfg["token_cap"])
    head = dict(protocol=cfg, system=sysmeta, code=runner_hash())
    a.out.parent.mkdir(exist_ok=True, parents=True)
    done = 0
    if a.out.exists():
        lines = [json.loads(x) for x in a.out.read_text().splitlines()]
        if not lines or lines[0] != head:
            raise ValueError("Cannot resume after a code, environment, model or protocol change.")
        from score import validate

        validate(head, lines[1:], rows, partial=True)
        done = len(lines) - 1
        if done == len(rows):
            print("Already complete", a.out)
            return
    with a.out.open("a" if a.resume else "x") as f:

        def write(d):
            print(json.dumps(d, ensure_ascii=False, allow_nan=False), file=f, flush=True)

        if not a.out.stat().st_size:
            write(head)
        respond("What integer follows 8? One integer only.", a.seed + 100000)
        for ix, c in enumerate(rows[done:], start=done):
            seed = a.seed + ix
            out = respond(c["prompt"], seed)
            v = grade(c, out["answer"], out["finished"])
            write(
                dict(
                    id=c["id"],
                    request_seed=seed,
                    ok=v,
                    status=reason(c, out["answer"], out["finished"]),
                    **out,
                )
            )
            print(f"{ix + 1}/{len(rows)}", a.mode, c["id"], v, round(out["elapsed_s"], 2), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=MODES)
    p.add_argument("suite", choices=SUITES)
    p.add_argument("--out", type=Path)
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--port", type=int)
    p.add_argument("--model")
    p.add_argument("--settings", default="")
    p.add_argument("--candidate", type=Path)
    p.add_argument("--mix-dir", type=Path)
    p.add_argument("--data", type=Path)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if not a.out:
        a.out = ROOT / f"results/local/seed-{a.seed}/{a.suite}/{a.mode}.jsonl"
    if not a.port:
        a.port = 8080 if a.mode in LLAMA else 8000
    run(a)


if __name__ == "__main__":
    main()
