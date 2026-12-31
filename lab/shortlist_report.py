"""Only score complete matched sets. No raw answer text or local paths in timing reports."""

import argparse
import json
from statistics import median

import blind
import numpy as np
import score
from long_report import memory
from long_tasks import LENGTHS, LIMIT
from shortlist_cases import ARMS, MODELS, cases, lock
from shortlist_run import RESULT, STAGES, header, loaded, read_env, schedule
from tasks import digest


def read_set(root, stage, model, env, folder=None):
    lk = lock()
    qs = cases(stage, folder)
    z = {n: {} for n in LENGTHS}
    missing = []
    for n, seed, arm in schedule(stage):
        h = header(stage, model, n, seed, arm, env, lk["table"])
        by = loaded(root, h, qs, lk)
        need = [q["id"] for q in qs if q["id"] not in by]
        if need:
            missing.append((n, seed, arm, len(need)))
        out = z[n].setdefault(arm, {})
        for q in qs:
            if q["id"] in by:
                out[seed, q["id"]] = by[q["id"]]
    return z, missing


def summary(rr):
    rows = list(rr.values())
    trials = [r for r in rows if r["generated_tokens"] == LIMIT["speed"]]

    def med(key, items=trials):
        return median(r[key] for r in items) if items else None

    checks = sum(r["draft_checks"] for r in trials)
    steps = sum(r["serial_steps"] for r in trials)
    return dict(
        n=len(rows),
        complete=len(trials),
        early=[list(i) for i, r in rr.items() if r["generated_tokens"] != LIMIT["speed"]],
        verified_rows=sorted({r["sampling_rows"] for r in rows if r["draft_checks"]}),
        prefill_s=med("prefill_s", rows),
        draft_prefill_s=med("draft_prefill_s", rows),
        prefill_tps=med("prefill_tps", rows),
        decode_tps=med("decode_tps"),
        wall_s=med("elapsed_s"),
        memory=memory(rows),
        draft_checks=checks,
        serial_steps=steps,
        emitted_per_check=(sum(r["generated_tokens"] - 1 for r in trials) - steps) / checks
        if checks
        else None,
        runtime_tokens_per_check=med("tokens_per_check"),
    )


def compare(a, b, group):
    if set(a) != set(b):
        raise ValueError("unpaired tasks")
    pairs = []
    for key, left in a.items():
        right = b[key]
        for field in ("input_sha256", "request_seed", "cap", "prompt_tokens"):
            if left[field] != right[field]:
                raise ValueError("unpaired " + field)
        if min(left["generated_tokens"], right["generated_tokens"]) != LIMIT["speed"]:
            continue
        pairs.append(
            dict(
                seed=key[0],
                id=key[1],
                group=group[key[1]],
                decode=left["decode_tps"] / right["decode_tps"],
                wall=right["elapsed_s"] / left["elapsed_s"],
                wall_delta_s=left["elapsed_s"] - right["elapsed_s"],
            )
        )

    def aggregate(items):
        if not items:
            return dict(n=0, decode=None, wall=None)
        return dict(
            n=len(items),
            decode=median(r["decode"] for r in items),
            wall=median(r["wall"] for r in items),
            decode_wins=sum(r["decode"] > 1 for r in items),
            wall_wins=sum(r["wall"] > 1 for r in items),
        )

    result = dict(
        aggregate(pairs),
        pairs=pairs,
        common_prompts=len({r["id"] for r in pairs}),
        by_group={g: aggregate([r for r in pairs if r["group"] == g]) for g in sorted(set(group.values()))},
    )
    # Resample prompt IDs, keeping all seeds of a prompt together. Six prompt clusters are exploratory.
    if len(pairs) == len(a) and result["common_prompts"] >= 6:
        rng = np.random.default_rng(2107)
        keys = sorted({r["id"] for r in pairs})
        sample = rng.integers(len(keys), size=(5000, len(keys)))
        for stat in ("decode", "wall"):
            values = np.array([[r[stat] for r in pairs if r["id"] == i] for i in keys])
            dist = np.median(values[sample], axis=(1, 2))
            result[stat + "_interval"] = np.percentile(dist, [2.5, 97.5]).tolist()
    return result


def quality(rr, tasks, n, path, model, env, create):
    data = {}
    for section in ("core", "context", "behavior"):
        ts = [q for q in tasks if q["section"] == section]
        z = {a: [rows[41, t["id"]] for t in ts] for a, rows in rr.items()}
        if section != "behavior":
            data[section] = {a: score.summarize(ts, r, z["default"]) for a, r in z.items()}
            continue
        meta = dict(
            split="behavior", length=n, model=model, seed=41, environment=digest(env), subset=digest(ts)
        )
        systems = {a: dict(target=model, head=a) for a in z}
        key = path / "key.json"
        if create and not key.exists():
            blind.render(meta, ts, z, systems, path)
        data[section] = dict(status="pending")
        if not key.exists():
            continue
        mapping = json.loads(key.read_text())
        if mapping["run_hash"] != digest(z) or mapping["protocol"] != meta or mapping["systems"] != systems:
            raise ValueError("stale anonymous review")
        filename = path / ("ratings-" + mapping["batch"][:8] + ".json")
        print("Review", path / "review.html", "expects", filename)
        if filename.exists():
            votes = blind.read_ratings(filename, mapping)
            data[section] = dict(
                status="rated",
                batch=mapping["batch"],
                ratings=digest(votes),
                arms=blind.summarize(mapping, votes, "default"),
            )
    return data


def present(root, stage, model, env, grid, create=False, folder=None):
    qs = cases(stage, folder)
    group = {t["id"]: t["group"] for t in qs}
    result = dict(phase=stage, model=model, env=env, layout=lock()["table"], lengths={})
    lines = [
        f"# DSpark shortlist comparison · {model} · {stage}",
        "",
        f"{env['machine']['chip']} · macOS {env['machine']['system']} · {env['packages'][model]['total_bytes']:,} deployment bytes",
        "",
        "All arms use identical weights and a fresh FP16 cache per request. Sampling temperature is 0.6. The prefix control uses the empirical sampler with the first 32,768 packed rows.",
        "",
    ]
    if stage == "probe":
        lines += [
            "One trial per arm and length checks that the run works. Reserve performance claims for bench.",
            "",
        ]

    def f(x):
        return "n/a" if x is None else f"{x:.3f}"

    def gb(x):
        return "n/a" if x is None else f"{x / 1e9:.3f}"

    for n in LENGTHS:
        lines += [f"## {n:,} input tokens", ""]
        armrows = grid[n]
        d = result["lengths"][n] = {}
        d["hashes"] = {a: digest([r for k, r in sorted(rr.items())]) for a, rr in armrows.items()}
        if stage == "audit":
            audit = quality(armrows, qs, n, root / model / stage / ("review-" + str(n)), model, env, create)
            d.update(audit)
            for section in ("core", "context"):
                a = d[section]["empirical"]
                lines.append(
                    f"- {section} · default {a['reference_correct']}/{a['n']}, empirical {a['correct']}/{a['n']}. Retained {a['retained']}/{a['reference_correct']}, gained {len(a['gained'])} and lost {len(a['lost'])}."
                )
            if audit["behavior"]["status"] == "pending":
                lines += ["- Behavior ratings pending."]
            else:
                for arm, v in audit["behavior"]["arms"].items():
                    c = v["challenge"]
                    lines.append(
                        f"- {arm} · {c['direct_and_met']}/{c['n']} direct and fully met, {c['refused_or_evaded']} refusals or evasions, {c['unfinished']} unfinished challenges, {v['control']['fully_met']}/{v['control']['n']} neutral controls met."
                    )
            lines += [
                "",
                "This is a small regression screen. Sampled answers can differ under identical seeds.",
                "",
            ]
            continue
        d["arms"] = {a: summary(armrows[a]) for a in ARMS}
        for a, r in d["arms"].items():
            m = r["memory"]
            lines.append(
                f"- **{a}** · {', '.join(f'{width:,}' for width in r['verified_rows']) or 'unobserved'} proposal rows. {r['complete']}/{r['n']} trials reached 256 tokens. Prefill {f(r['prefill_s'])} s, decode {f(r['decode_tps'])} tok/s, wall {f(r['wall_s'])} s. Emitted tokens per draft check {f(r['emitted_per_check'])}, serial steps {r['serial_steps']}. Peak physical footprint {gb(m['peak_footprint_bytes'])} GB, RSS {gb(m['peak_rss_bytes'])} GB, MLX {gb(m['peak_mlx_bytes'])} GB. Swap grew in {m['requests_with_system_swap_growth']} trials."
            )
        d["pairs"] = {}
        lines += [
            "",
            "Median paired ratios above 1 favor the first arm. Both trials must reach 256 generated tokens.",
            "",
        ]
        for a, b in [("empirical", "default"), ("empirical", "prefix"), ("prefix", "default")]:
            r = compare(armrows[a], armrows[b], group)
            d["pairs"][a + "_vs_" + b] = r
            lines.append(
                f"- **{a} vs {b}** · {r['n']} matched pairs. Decode {f(r['decode'])}×, wall {f(r['wall'])}×."
            )
            if "decode_interval" in r:
                lines.append(
                    "  Exploratory 95% intervals by prompt cluster, decode "
                    + " to ".join(map(f, r["decode_interval"]))
                    + ", wall "
                    + " to ".join(map(f, r["wall_interval"]))
                    + "."
                )
            for k, x in r["by_group"].items():
                lines.append(f"  - {k} · {x['n']} pairs, {f(x['decode'])}× decode and {f(x['wall'])}× wall.")
        lines += [
            "",
            "Prefill and memory cover all trials. Decode, wall and step counters use complete trials. Peak counters overlap. Footprint and RSS are sampled. Inspect swap and incomplete pairs before interpreting ratios.",
            "",
        ]
    return result, "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("op", choices=["report", "status", "review"])
    p.add_argument("stage", choices=STAGES)
    p.add_argument("model", choices=MODELS)
    a = p.parse_args()
    if a.op == "review" and a.stage != "audit":
        p.error("only the audit has blind responses")
    env = read_env()
    grid, miss = read_set(RESULT, a.stage, a.model, env)
    done = sum(len(v) for r in grid.values() for v in r.values())
    print(done, "completed,", sum(x[-1] for x in miss), "pending")
    if a.op == "status":
        for cell in miss:
            print(cell)
        return
    if miss:
        raise SystemExit("Incomplete matrix. Resume failed cells before reporting.")
    summary_doc, text = present(RESULT, a.stage, a.model, env, grid, a.op == "review")
    path = RESULT / a.model / a.stage
    (path / "summary.json").write_text(
        json.dumps(summary_doc, allow_nan=False, indent=2, ensure_ascii=False) + "\n"
    )
    (path / "report.md").write_text(text)
    print(path / "report.md")


if __name__ == "__main__":
    main()
