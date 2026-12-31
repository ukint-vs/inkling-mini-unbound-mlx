"""Re-grade, pair, and bootstrap whole items. Fail closed on changed or incomplete journals."""

import argparse
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from run import MODES, protocol
from tasks import check, grade, reason


def validate(head, rows, tasks, partial=False):
    cfg = head["protocol"]
    if head["system"]["mode"] not in MODES:
        raise ValueError("unknown mode")
    if cfg != protocol(cfg["split"], tasks, cfg["seed"]):
        raise ValueError("protocol or task order mismatch")
    if len(rows) > len(tasks) or (not partial and len(rows) != len(tasks)):
        raise ValueError("incomplete or duplicate run")
    for ix, (c, r) in enumerate(zip(tasks, rows)):
        if r["id"] != c["id"] or r["request_seed"] != cfg["seed"] + ix:
            raise ValueError("sample order / seed mismatch")
        if not (math.isfinite(r["elapsed_s"]) and r["elapsed_s"] > 0):
            raise ValueError("elapsed seconds must be positive")
        if type(r["finished"]) is not bool or type(r["hit_budget"]) is not bool:
            raise ValueError("non-boolean status")
        if r["ok"] is not grade(c, r["answer"], r["finished"]) or r["status"] != reason(
            c, r["answer"], r["finished"]
        ):
            raise ValueError("altered grade")


def read(path, folder=None):
    head, *rows = [json.loads(x) for x in Path(path).read_text().splitlines()]
    tasks = check(head["protocol"]["split"], folder)
    validate(head, rows, tasks)
    return head, rows, tasks


def aligned(files, folder=None):
    if not files:
        raise ValueError("No runs")
    loaded = [read(f, folder) for f in files]
    first = loaded[0][0]
    if any(h["protocol"] != first["protocol"] or h["code"] != first["code"] for h, _, _ in loaded):
        raise ValueError("different tasks, seed, settings or code")
    if len(set(h["system"]["mode"] for h, _, _ in loaded)) != len(files):
        raise ValueError("duplicate model label")
    return (
        first["protocol"],
        loaded[0][2],
        {h["system"]["mode"]: r for h, r, _ in loaded},
        {h["system"]["mode"]: h["system"] for h, _, _ in loaded},
    )


def paired_bounds(tasks, base, other, draws=5000):
    # Resample entire paired items within domains. Both languages use one common draw per passage.
    strata = defaultdict(lambda: defaultdict(list))
    for i, c in enumerate(tasks):
        domain = "reading" if c["group"].startswith("reading-") else c["group"]
        strata[domain][c["cluster"]].append(i)
    rng = np.random.default_rng(50143)
    a = np.asarray(base, dtype=int)
    b = np.asarray(other, dtype=int)
    diffs = np.zeros(draws)
    for clusters in strata.values():
        ds = np.array([(b[j] - a[j]).sum() for j in clusters.values()])
        idx = rng.integers(len(ds), size=(draws, len(ds)))
        diffs += ds[idx].sum(axis=1)
    return [round(float(x), 2) for x in np.percentile(100 * diffs / len(tasks), [2.5, 97.5])]


def summarize(tasks, rows, base):
    if any(r["ok"] is None for r in rows):
        raise ValueError("Human review required. Use blind.py.")
    ref = [x["ok"] for x in base]
    cand = [x["ok"] for x in rows]
    wins = [c["id"] for c, r, s in zip(tasks, ref, cand) if s and not r]
    losses = [c["id"] for c, r, s in zip(tasks, ref, cand) if r and not s]
    total = sum(x["elapsed_s"] for x in rows)
    n = len(rows)
    k = sum(cand)
    times = [x["elapsed_s"] for x in rows]
    domains = {}
    for g in sorted({c["group"] for c in tasks}):
        idx = [i for i, c in enumerate(tasks) if c["group"] == g]
        domains[g] = dict(
            n=len(idx), correct=sum(cand[i] for i in idx), delta=sum(int(cand[i]) - int(ref[i]) for i in idx)
        )
    return dict(
        n=n,
        correct=k,
        accuracy_pct=round(100 * k / n, 2),
        net_pp=round(100 * (k - sum(ref)) / n, 2),
        retained=k - len(wins),
        reference_correct=sum(ref),
        retained_pct=round(100 * (k - len(wins)) / sum(ref), 2) if sum(ref) else None,
        delta_pp_ci95=paired_bounds(tasks, ref, cand),
        lost=losses,
        lost_outcomes=dict(Counter(r["status"] for r in rows if r["id"] in losses)),
        gained_from=dict(Counter(r["status"] for r in base if r["id"] in wins)),
        both_complete=sum(r["finished"] and q["finished"] for r, q in zip(rows, base)),
        both_wrong=sum(not left and not right for left, right in zip(ref, cand)),
        exact_visible_agreement=sum(
            r["answer"] == q["answer"] and r["finished"] and q["finished"] for r, q in zip(rows, base)
        ),
        gained=wins,
        domains=domains,
        statuses=dict(Counter(x["status"] for x in rows)),
        cap_hits=sum(x["hit_budget"] for x in rows),
        requests_with_reported_cache_hits=sum(bool(x.get("cache_tokens")) for x in rows),
        median_s=round(statistics.median(times), 3),
        p95_s=round(float(np.percentile(times, 95)), 3),
        total_s=total,
        correct_per_minute=round(60 * k / total, 3),
    )


def combined(files, folder=None):
    cfg, tasks, samples, systems = aligned(files, folder)
    ref = next(iter(samples))
    return dict(
        protocol=cfg,
        reference=ref,
        systems=systems,
        score={m: summarize(tasks, r, samples[ref]) for m, r in samples.items()},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--data", type=Path)
    a = p.parse_args()
    print(json.dumps(combined(a.files, a.data), indent=2))
