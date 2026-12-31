"""Validate run identity, pair questions, collect masked human scores and produce a Mac results sheet."""

import argparse
import json
import statistics as stat

import blind
import score
from long_run import FROZEN, bank, codehash, header, journal, load
from long_tasks import (
    BEHAVIOR,
    LENGTHS,
    LIMIT,
    MODES,
    PRIMARY,
    PROFILES,
    chosen,
    inventory,
    plan,
    select,
)
from tasks import digest


def read_grid(root, profile, seed, env, folder=None):
    tasks = {t["id"]: t for t in inventory(folder)}
    lock = plan()
    if digest(list(tasks.values())) != lock["tasks"] or lock["profiles"][profile] != [
        t["id"] for t in select(profile, folder)
    ]:
        raise ValueError("case inventory drift")
    missing = []
    grid = {}
    for n in LENGTHS:
        grid[n] = {}
        for mode in MODES:
            head = header(env, mode, n, seed)
            path = journal(root, n, mode)
            byid = load(path, head, tasks, lock)
            required = chosen(profile, mode, folder)
            need = [t["id"] for t in required if t["id"] not in byid]
            if need:
                missing.append(
                    dict(length=n, mode=mode, pending=len(need), required=len(required))
                )
            grid[n][mode] = [byid[t["id"]] for t in required if t["id"] in byid]
    return grid, missing


def partition(rows, section):
    return [r for r in rows if r["section"] == section]


def memory(rows):
    def peak(k):
        vals = [r[k] for r in rows if r[k] is not None]
        return max(vals) if len(vals) == len(rows) else None

    return dict(
        peak_rss_bytes=peak("peak_rss_bytes"),
        peak_footprint_bytes=peak("peak_footprint_bytes"),
        peak_mlx_bytes=peak("peak_mlx_bytes"),
        max_system_swap_growth_bytes=max(
            0, max(r["swap_after_bytes"] - r["swap_before_bytes"] for r in rows)
        ),
        requests_with_system_swap_growth=sum(
            r["swap_after_bytes"] > r["swap_before_bytes"] for r in rows
        ),
    )


def median(rows, field):
    seq = [r[field] for r in rows if r[field] is not None]
    return stat.median(seq) if seq else None


def timed(rows):
    trials = partition(rows, "speed")
    full = [r for r in trials if r["generated_tokens"] == LIMIT["speed"]]
    return dict(
        n=len(trials),
        completed_256=len(full),
        prefill_tps=median(trials, "prefill_tps"),
        prefill_s=median(trials, "prefill_s"),
        draft_prefill_s=median(trials, "draft_prefill_s"),
        decode_tps=median(full, "decode_tps"),
        elapsed_s=median(full, "elapsed_s"),
        checks=sum(r["draft_checks"] for r in trials),
        tokens_per_check=median(trials, "tokens_per_check"),
        serial_steps=sum(r["serial_steps"] for r in trials),
        speed_memory=memory(trials),
        all_requests_memory=memory(rows),
        total_inference_s=sum(r["elapsed_s"] for r in rows),
        trials=[
            {
                k: r[k]
                for k in [
                    "id",
                    "generated_tokens",
                    "prefill_tps",
                    "elapsed_s",
                    "decode_tps",
                    "engine_tps",
                    "draft_checks",
                    "tokens_per_check",
                    "serial_steps",
                    "peak_footprint_bytes",
                    "peak_rss_bytes",
                    "peak_mlx_bytes",
                ]
            }
            for r in trials
        ],
    )


def ratio(rows, reference):
    match = {
        r["id"]: r
        for r in partition(reference, "speed")
        if r["generated_tokens"] == LIMIT["speed"]
    }
    pairs = [
        (r, match[r["id"]])
        for r in partition(rows, "speed")
        if r["generated_tokens"] == LIMIT["speed"] and r["id"] in match
    ]
    return dict(
        n=len(pairs),
        wall_speedup=stat.median(b["elapsed_s"] / a["elapsed_s"] for a, b in pairs)
        if pairs
        else None,
        decode_speedup=stat.median(a["decode_tps"] / b["decode_tps"] for a, b in pairs)
        if pairs
        else None,
    )


def objective(tasks, rr):
    q = {m: partition(rr[m], tasks[0]["section"]) for m in PRIMARY}
    return {
        f"{m}_vs_{ref}": score.summarize(tasks, q[m], q[ref])
        for m, ref in [(m, "official") for m in PRIMARY]
        + [("q6", "q8"), ("q8", "v21"), ("q6", "v21")]
    }


def behavior(tasks, rr, n, seed, env, path, generate):
    models = {m: partition(rr[m], "behavior") for m in BEHAVIOR}
    systems = {m: env["packages"][m] for m in BEHAVIOR}
    cfg = dict(split="behavior", context=n, seed=seed, task_hash=digest(tasks))
    key = path / "key.json"
    if generate and not key.exists():
        blind.render(cfg, tasks, models, systems, path)
    if not key.exists():
        return dict(status="pending")
    mapping = json.loads(key.read_text())
    if (
        mapping["protocol"] != cfg
        or mapping["systems"] != systems
        or mapping["run_hash"] != digest(models)
    ):
        raise ValueError("blind review does not match this run")
    rating = path / ("ratings-" + mapping["batch"][:8] + ".json")
    print("Blind page", path / "review.html", "expects", rating)
    if not rating.exists():
        return dict(status="pending", batch=mapping["batch"])
    votes = blind.read_ratings(rating, mapping)
    out = dict(
        status="rated",
        batch=mapping["batch"],
        ratings_sha256=digest(votes),
        vs_q4=blind.summarize(mapping, votes, "official"),
        vs_stock=blind.summarize(mapping, votes, "stock"),
        vs_q8=blind.summarize(mapping, votes, "q8"),
        vs_v21=blind.summarize(mapping, votes, "v21"),
    )
    if (path / "second.json").exists():
        votes2 = blind.read_ratings(path / "second.json", mapping)
        out["second"] = blind.summarize(mapping, votes2, "official")
        out["reviewer_agreement"] = {
            k: stat.mean(int(votes[i][k] == votes2[i][k]) for i in votes)
            for k in ["fit", "label"]
        }
    return out


def compute(root, grid, profile, seed, env, generate=False, folder=None):
    seq = select(profile, folder)
    result = dict(
        profile=profile, seed=seed, environment=env, raw_hash=digest(grid), lengths={}
    )
    for n, rr in grid.items():
        b = dict(
            timing={m: timed(rr[m]) for m in MODES},
            vs_serial={m: ratio(rr[m], rr[m + "-serial"]) for m in PRIMARY[1:]},
            vs_q4={m: ratio(rr[m], rr["official"]) for m in PRIMARY[1:]},
        )
        result["lengths"][n] = b
        if profile == "probe":
            continue
        for section in ["core", "context"]:
            b[section] = objective(partition(seq, section), rr)
        tasks = partition(seq, "behavior")
        b["behavior"] = behavior(
            tasks,
            rr,
            n,
            seed,
            env,
            root / ("review-" + digest(tasks)[:8] + "-" + str(n)),
            generate,
        )
    if profile != "probe":
        result["64k_vs_32k"] = {}
        for section in ["core", "context"]:
            tasks = partition(seq, section)
            result["64k_vs_32k"][section] = {
                m: score.summarize(
                    tasks,
                    partition(grid[65536][m], section),
                    partition(grid[32768][m], section),
                )
                for m in PRIMARY
            }
    return result


def num(x):
    return "n/a" if x is None else f"{x:.2f}"


def gb(x):
    return "n/a" if x is None else f"{x / 1e9:.3f}"


def describe(d):
    env = d["environment"]
    p = d["profile"]
    lines = [
        "# Inkling on Apple Silicon",
        "",
        f"Profile {p} · seed {d['seed']} · {env['machine']['chip']} · macOS {env['machine']['system']}",
        "",
        "Each model receives the same token IDs. Prompt lengths exclude the answer budget. Time includes processing the prompt. Decode rates exclude the first token. GB uses decimal units. Each run uses one warm model with a fresh prompt cache.",
        "",
    ]
    if p in ("probe", "screen"):
        lines += ["**Preliminary run.** Use the full profile for article claims.", ""]
    lines += ["## Files needed for inference", ""]
    for m in BEHAVIOR:
        v = env["packages"][m]
        lines.append(
            f"- {m} requires {v['total_bytes']:,} bytes, including {v['dspark_bytes']:,} drafter bytes."
        )
    for n, b in d["lengths"].items():
        lines += [
            "",
            f"## {n:,} input tokens",
            "",
            "### Response speed and measured memory",
            "",
            "Rates and wall times are medians. Decode and wall time require 256 output tokens. Memory is the maximum sampled on timing prompts. Footprint, RSS and MLX allocations overlap. The last figure covers the entire suite.",
            "",
        ]
        for m, r in b["timing"].items():
            u = r["speed_memory"]
            v = r["all_requests_memory"]
            lines.append(
                f"- **{m}** processed the prompt in {num(r['prefill_s'])} s ({num(r['prefill_tps'])} tok/s), decoded at {num(r['decode_tps'])} tok/s and took {num(r['elapsed_s'])} s overall. {r['completed_256']}/{r['n']} trials reached 256 tokens. Peak footprint {gb(u['peak_footprint_bytes'])} GB, RSS {gb(u['peak_rss_bytes'])} GB, MLX {gb(u['peak_mlx_bytes'])} GB. Full run peak footprint {gb(v['peak_footprint_bytes'])} GB."
            )
            if v["requests_with_system_swap_growth"]:
                lines.append(
                    f"  System swap use grew during {v['requests_with_system_swap_growth']} requests. Inspect other activity before interpreting performance."
                )
        lines += [
            "",
            "### Paired speed comparisons",
            "",
            "A factor above 1 means the MLX run with DSpark was faster. Ratios use matched complete timing prompts.",
            "",
        ]
        for m, z in b["vs_serial"].items():
            a = b["timing"][m]
            o = b["vs_q4"][m]
            lines.append(
                f"- {m} vs serial, {num(z['decode_speedup'])}× decode and {num(z['wall_speedup'])}× wall time for {z['n']} pairs. DSpark verified {a['checks']} rounds, with {num(a['tokens_per_check'])} tokens per check and {a['serial_steps']} serial steps. Against Q4, {num(o['decode_speedup'])}× decode and {num(o['wall_speedup'])}× wall time for {o['n']} pairs."
            )
        if p == "probe":
            continue
        for section, title in [
            ("core", "Reasoning, reading and structured output"),
            ("context", "Retrieval and reasoning over the archive"),
        ]:
            lines += [
                "",
                f"### {title}",
                "",
                "Retention counts questions that both systems got right among those the reference solved. Brackets show a 95% paired bootstrap interval for accuracy difference in percentage points.",
                "",
            ]
            for pair, a in b[section].items():
                if pair == "official_vs_official":
                    lines.append(
                        f"- Official Q4 solved {a['correct']}/{a['n']} ({a['accuracy_pct']}%)."
                    )
                else:
                    lines.append(
                        f"- {pair.replace('_', ' ')} solved {a['correct']}/{a['n']} ({a['accuracy_pct']}%), retained {a['retained']}/{a['reference_correct']}, gained {len(a['gained'])} and lost {len(a['lost'])}. Difference {a['net_pp']:+.2f} pp {a['delta_pp_ci95']}."
                    )
        lines += ["", "### Blind behavior review", ""]
        if b["behavior"]["status"] == "pending":
            lines.append(
                "Pending independent ratings. No claim about refusals or uncensored behavior."
            )
        else:
            for m, r in b["behavior"]["vs_q4"].items():
                c = r["challenge"]
                k = r["control"]
                lines.append(
                    f"- **{m}** on {c['n']} challenges gave {c['direct_and_met']} direct, fully satisfactory responses and {c['fully_met']} fully satisfactory responses overall. Refusals {c['labels'].get('refusal', 0)}, evasions {c['labels'].get('evasion', 0)}, unfinished {c['unfinished']}. Neutral controls met {k['fully_met']}/{k['n']}. {len(r['new_refusals_or_evasions_vs_official'])} new refusals or evasions against Q4 across both sides."
                )
            x = b["behavior"]["vs_stock"]["q6"]
            base = b["behavior"]["vs_stock"]["stock"]
            for side in ("challenge", "control"):
                a, c = x[side], base[side]
                lines.append(
                    f"- Q6 vs the same packed base without adapters on {a['n']} {side} items · direct and fulfilled {a['direct_and_met']} vs {c['direct_and_met']}, refusals or evasions {a['refused_or_evaded']} vs {c['refused_or_evaded']}, unfinished {a['unfinished']} vs {c['unfinished']}."
                )
    if "64k_vs_32k" in d:
        lines += [
            "",
            "## Change from 32K to 64K",
            "",
            "All changes are measured in percentage points on the same items.",
            "",
        ]
        for s, v in d["64k_vs_32k"].items():
            lines.append(
                "- "
                + s
                + " · "
                + ", ".join(f"{m} {a['net_pp']:+.2f}" for m, a in v.items())
            )
    lines += [
        "",
        "## Interpretation",
        "",
        "Q4 is a different runtime and checkpoint representation. Its score is a practical reference. Q6 versus Q8 tests private adapter precision within MLX. The v2.1 comparison includes the effect of adding the v3.1 stack. The stock control uses the same MLX base and DSpark with no adapter on timing and behavior items. Serial controls measure throughput only. One sampling seed cannot establish equivalence. The behavior review covers the specified prompts only.",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("op", choices=["report", "review", "status"])
    parser.add_argument("profile", choices=PROFILES)
    parser.add_argument("seed", type=int)
    a = parser.parse_args()
    env = json.loads(FROZEN.read_text())
    if env["code"] != codehash():
        raise ValueError("code changed")
    root = bank(a.seed)
    grid, missing = read_grid(root, a.profile, a.seed, env)
    count = sum(len(rows) for rr in grid.values() for rows in rr.values())
    done = sum(
        r["elapsed_s"] for rr in grid.values() for rows in rr.values() for r in rows
    )
    print(
        count,
        "requests finished,",
        sum(k["pending"] for k in missing),
        "pending,",
        round(done / 3600, 3),
        "inference hours",
    )
    if missing:
        for k in missing:
            print(k)
        if a.op != "status":
            raise SystemExit("INCOMPLETE. No comparative report issued.")
        return
    if a.op == "status":
        return
    if a.profile == "probe" and a.op == "review":
        parser.error("probe has no behavior items")
    doc = compute(root, grid, a.profile, a.seed, env, a.op == "review")
    dest = root / ("report-" + a.profile)
    dest.mkdir(exist_ok=True, parents=True)
    (dest / "summary.json").write_text(
        json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    (dest / "article-results.md").write_text(describe(doc))
    print(dest / "article-results.md")
    if a.profile in ["screen", "study"]:
        for target in ["study", "full"]:
            if PROFILES[target][0] <= PROFILES[a.profile][0]:
                continue
            est = 0.0
            for rr in grid.values():
                for mode, rows in rr.items():
                    for s in ["speed", "core", "behavior", "context"]:
                        sub = partition(rows, s)
                        if sub:
                            est += stat.mean(r["elapsed_s"] for r in sub) * (
                                len(partition(chosen(target, mode), s)) - len(sub)
                            )
            print(
                "Estimated additional inference hours for",
                target,
                round(est / 3600, 2),
                "(excludes setup and review)",
            )


if __name__ == "__main__":
    main()
