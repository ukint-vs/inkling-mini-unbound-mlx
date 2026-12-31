"""Compact Inkling Q6 consumer. No source adapter, cloud inference or remote model code."""

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

import mlx.core as mx
import q6
from fetch import locate, sha, verify
from native import ENDS, Native, tokenize, visible
from runtime_mlx.inkling.drafter import DSparkDrafterMLX
from runtime_mlx.inkling.generate import stream_dspark, stream_serial

WORK = Path("work")


def digest(value, length):
    if not re.fullmatch("[a-f0-9]{" + str(length) + "}", value):
        raise ValueError(f"expected {length} lowercase hex characters")
    return value


def preflight(dst, weights, manifest):
    digest(weights, 64)
    if manifest is not None:
        digest(manifest, 64)
    if dst.exists() or dst.is_symlink():
        raise FileExistsError(f"keep existing {dst} or choose a clean copy")


def install(src, dst, base, weights, manifest=None, hub=False):
    """Only verified plain files enter the installation. HF cached snapshots use symlinks."""
    src, dst = Path(src), Path(dst)
    preflight(dst, weights, manifest)
    if not hub and (
        {p.name for p in src.iterdir()} != q6.FILES
        or any(p.is_symlink() for p in src.iterdir())
    ):
        raise ValueError("expected only the six regular adapter files")
    dst.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        stage = Path(tmp) / "q6"
        stage.mkdir()
        for name in sorted(q6.FILES):
            p = src / name
            limit = 500_000_000 if name == q6.WEIGHT else 1_000_000
            if not p.is_file() or not 0 < p.stat().st_size <= limit:
                raise ValueError("missing or wrong size " + name)
            shutil.copyfile(p, stage / name)
        if manifest is not None and sha(stage / "manifest.json") != manifest:
            raise ValueError("manifest digest mismatch")
        if sha(stage / q6.WEIGHT) != weights:
            raise ValueError("unexpected Q6 weights")
        _, info = q6.read(stage, base)
        stage.rename(dst)
    return dict(info, manifest_sha256=sha(dst / "manifest.json"))


def fetch(args, base):
    from huggingface_hub import HfApi, snapshot_download
    from huggingface_hub.utils import validate_repo_id

    validate_repo_id(args.repo)
    if args.repo.count("/") != 1:
        raise ValueError("supply a model namespace and repo")
    preflight(WORK / "q6", args.weights, args.manifest)
    auth = bool(args.private)
    rev = digest(args.revision or HfApi(token=auth).model_info(args.repo).sha, 40)
    src = snapshot_download(
        args.repo, revision=rev, allow_patterns=sorted(q6.FILES), token=auth
    )
    info = install(src, WORK / "q6", base, args.weights, args.manifest, hub=True)
    return dict(info, repo=args.repo, revision=rev)


def generate(model, tok, drafter, question, budget, seed, head):
    ids = tokenize(tok, question, "low")
    stats = {}
    params = dict(
        max_tokens=budget,
        temp=0.6,
        top_p=1.0,
        top_k=0,
        seed=seed,
        eos_ids=ENDS,
        max_thinking_tokens=None,
        prefill_chunk=2048,
        prompt_cache=None,
        stats_out=stats,
    )
    if head == "serial":
        stream = stream_serial(model, ids, **params)
    else:
        if drafter is None:
            raise ValueError("missing drafter")
        drafter.reset()
        stream = stream_dspark(
            model,
            drafter,
            ids,
            tree="linear",
            adaptive=True,
            ngram=False,
            sampling_shortlist=head,
            **params,
        )
    out = [int(x) for part in stream for x in part]
    mx.synchronize()
    if (
        stats["prompt_tokens"] != len(ids)
        or stats["prompt_cached_tokens"] != 0
        or not 0 < len(out) == stats["generated_tokens"] <= budget
    ):
        raise ValueError("generation counts differ")
    if head != "serial" and (
        stats["sampling_shortlist"] != head
        or (len(out) > 1 and not stats["rounds"])
        or stats["mode"] != "dspark_adaptive_sample"
    ):
        raise ValueError("stochastic decoding did not run as requested")
    if head == "serial" and stats["mode"] != "serial":
        raise ValueError("expected serial decoding")
    # A later text segment must not replace a completed first reply.
    start = next((i + 1 for i, token in enumerate(out)
                  if i and token == 200004 and out[i - 1] == 200001), len(out))
    answer, done = visible(tok, out[start:], True)
    fields = (
        "mode",
        "sampling_shortlist",
        "sampling_shortlist_rows",
        "rounds",
        "prompt_tokens",
        "generated_tokens",
        "prompt_s",
        "drafter_prompt_s",
        "decode_tok_s",
        "peak_gb",
    )
    return answer, dict({k: stats[k] for k in fields if k in stats}, finished=done)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("repo")
    f.add_argument(
        "--weights", required=True, help="expected SHA-256 for the Q6 safetensors file"
    )
    f.add_argument("--revision")
    f.add_argument("--manifest", help="expected manifest SHA-256 from release notes")
    f.add_argument(
        "--private",
        action="store_true",
        help="use your existing Hub login for a private test",
    )
    c = sub.add_parser("install")
    c.add_argument("folder", type=Path)
    c.add_argument("--manifest", required=True)
    c.add_argument("--weights", required=True)
    sub.add_parser("check")
    a = sub.add_parser("ask")
    a.add_argument("question", nargs="?", help="omit to read standard input")
    a.add_argument(
        "--head", choices=["default", "empirical", "serial"], default="default"
    )
    a.add_argument("--budget", default=1024, type=int)
    a.add_argument("--seed", default=41, type=int)
    args = p.parse_args()
    if args.cmd == "ask":
        if not 1 <= args.budget <= 8192:
            p.error("provide a generation budget of 1 to 8192")
        prompt = args.question if args.question is not None else sys.stdin.read()
        if not prompt.strip():
            p.error("provide nonempty text")
    elif args.cmd in ("fetch", "install"):
        preflight(WORK / "q6", args.weights, args.manifest)
        if args.cmd == "fetch" and args.revision is not None:
            digest(args.revision, 40)
    base = locate(WORK, "base")
    if args.cmd != "ask":
        verify(base, "base")
        if args.cmd == "fetch":
            info = fetch(args, base)
        elif args.cmd == "install":
            folder = Path(os.environ.get("INKLING_CALLER", ".")) / args.folder
            info = install(folder, WORK / "q6", base, args.weights, args.manifest)
        else:
            verify(locate(WORK, "dspark"), "dspark")
            info = q6.read(WORK / "q6", base)[1]
            info.update(
                errors=q6.selftest(), manifest_sha256=sha(WORK / "q6/manifest.json")
            )
        print(json.dumps(info, indent=2))
        return
    engine = Native()
    info = q6.attach(engine.model, WORK)
    drafter = None
    if args.head != "serial":
        source = locate(WORK, "dspark")
        verify(source, "dspark")
        drafter = DSparkDrafterMLX(
            source / "mtp_4bit.safetensors", base / "config.json", bits=4, group_size=64
        )
    answer, metrics = generate(
        engine.model, engine.t, drafter, prompt, args.budget, args.seed, args.head
    )
    print(
        json.dumps(dict(metrics, weight_sha256=info["weight_sha256"])), file=sys.stderr
    )
    print(answer)
    if not metrics["finished"] or not answer:
        raise SystemExit(
            "No completed visible answer. Check the budget and chat template."
        )


if __name__ == "__main__":
    main()
