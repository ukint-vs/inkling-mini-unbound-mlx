"""Export only aggregate outcomes from revalidated local runs. Never publish over a network."""

import argparse
import json
from pathlib import Path

from blind import read_ratings, summarize
from metrics import summarize as summarize_trace
from score import aligned, combined
from tasks import digest

ORDER = ("fp32", "compact", "stock", "mixed", "official", "glimmer-unbound", "glimmer-off", "glimmer-on")
DISPLAY = {
    "fp32": "Inkling, FP32 adapters",
    "compact": "Inkling, 5.876 GB",
    "stock": "Inkling, packed base only",
    "mixed": "Inkling, mixed precision",
    "official": "NoKeep v3.1 Q4_K_M",
    "glimmer-unbound": "NoKeep Glimmer 1.5 Unbound INT4",
    "glimmer-off": "Glimmer Q4, DFlash off",
    "glimmer-on": "Glimmer Q4, DFlash on",
}


def export(root, ratings=None, folder=None):
    files = [root / "core" / (m + ".jsonl") for m in ORDER if (root / "core" / (m + ".jsonl")).exists()]
    if not {"fp32", "compact"} <= {p.stem for p in files}:
        raise ValueError("Need complete FP32 and compact core runs")
    result = combined(files, folder)
    if result["reference"] != "fp32" or result["protocol"]["split"] != "core":
        raise ValueError("unexpected reference")
    scores = result["score"]
    lines = [
        "## What ran on my Mac",
        "",
        "I tested 288 prompts at low effort with a limit of 1,536 generated tokens per request. The scores include format errors and unfinished answers. The two languages in each reading pair share a passage. The uncertainty intervals use 5,000 paired resamples grouped by source passage within task families. They describe this fixed task mix at one seed.",
        "",
    ]
    for m, v in scores.items():
        lines.append(
            f"- **{DISPLAY[m]}** got {v['correct']}/{v['n']} correct, with {v['cap_hits']} cap hits. The median request took {v['median_s']:.2f} seconds. It returned {v['correct_per_minute']:.2f} correct answers per minute."
        )
    lines.extend(
        [
            "",
            "The native timings include generation and tokenization. Loopback clients also include HTTP time. All runs exclude loading and warm-up. Model-specific low effort and tokenization can give different effective budgets.",
        ]
    )
    for m in ("compact", "mixed"):
        if m not in scores:
            continue
        v = scores[m]
        lo, hi = v["delta_pp_ci95"]
        lines += [
            "",
            f"**{DISPLAY[m]}** retained {v['retained']} of the {v['reference_correct']} answers the FP32 adapters got right. It lost {len(v['lost'])} and gained {len(v['gained'])}. The accuracy difference was {v['net_pp']:+.2f} percentage points with a paired 95% bootstrap interval from {lo:+.2f} to {hi:+.2f} points.",
        ]
        lines.append(
            f"Of the lost questions, {v['lost_outcomes'].get('incomplete', 0)} had no finished response and {v['lost_outcomes'].get('format', 0)} failed a format check. Both systems missed {v['both_wrong']} questions."
        )
    lines += ["", "### Scores by task family", ""]
    for group in sorted(scores["compact"]["domains"]):
        lines.append(
            "- **"
            + group
            + "** · "
            + " · ".join(
                f"{DISPLAY[m]} {v['domains'][group]['correct']}/{v['domains'][group]['n']}"
                for m, v in scores.items()
            )
        )
    lines += ["", "### Matched comparisons", ""]
    for m in ("official", "glimmer-unbound", "glimmer-off", "glimmer-on"):
        if m not in scores:
            continue
        paired = combined([root / "core" / (m + ".jsonl"), root / "core/compact.jsonl"], folder)["score"][
            "compact"
        ]
        result.setdefault("compact_vs", {})[m] = paired
        lo, hi = paired["delta_pp_ci95"]
        lines.append(
            f"- Against {DISPLAY[m]}, compact Inkling scored {paired['net_pp']:+.2f} points, with a paired 95% interval from {lo:+.2f} to {hi:+.2f}."
        )
    if {"glimmer-off", "glimmer-on"} <= set(scores):
        x = combined([root / "core/glimmer-off.jsonl", root / "core/glimmer-on.jsonl"], folder)["score"][
            "glimmer-on"
        ]
        ratio = scores["glimmer-off"]["total_s"] / scores["glimmer-on"]["total_s"]
        result["draft_comparison"] = dict(off_over_on_time=ratio, on_vs_off=x)
        lines.append(
            f"- The ratio of total request time with DFlash off to time with it on was {ratio:.2f}×. Accuracy moved by {x['net_pp']:+.2f} points. This ratio includes different response lengths. Draft activity needs confirmation in the server logs."
        )
    if "official" in scores:
        x = result["compact_vs"]["official"]
        lines.append(
            f"- The compact build preserved {x['retained']} of {x['reference_correct']} correct answers from the independent NoKeep Q4_K_M run and gained {len(x['gained'])} others. The runtime and base quantization both differ."
        )
    if "official" not in scores:
        lines.append(
            "- The external Unbound checkpoint was unavailable for this run. The same-base comparison isolates adapter precision."
        )
    if "glimmer-unbound" not in scores:
        lines.append("- No matched NoKeep Glimmer Unbound run is available yet.")
    if "glimmer-off" not in scores or "glimmer-on" not in scores:
        lines.append("- A complete Glimmer on/off comparison is pending.")
    loop = root / "loops/report.json"
    if loop.is_file():
        d = json.loads(loop.read_text())
        v = {k: summarize_trace(x) for k, x in d["rows"].items()}
        if (
            set(v) != {"000", "100", "010", "001", "111", "halfattn"}
            or v != d["summary"]
            or any(x["n"] != 24 for x in v.values())
        ):
            raise ValueError("incomplete loop experiment")
        result["traces"] = v
        lines += [
            "",
            "### Loop diagnostics",
            "",
            "I compared user tokens at the input of the final middle layer on each pass. Median relative activation differences from the FP32 adapter reference were "
            + ", ".join(f"{100 * x:.3f}%" for x in v["000"]["median_relative_l2_before_final_middle_layer"])
            + ".",
            "",
        ]
        lines.append(
            "The shares of expert choices that changed on the three passes were "
            + ", ".join(f"{v['000']['user_per_stage'][k]['pct']:.4f}%" for k in ["pass1", "pass2", "pass3"])
            + "."
        )
        lines.extend(
            [
                "",
                "A 1 means that ten selected layers used higher precision on that visit. Only 000 and 111 correspond to the two static exports.",
                "",
            ]
        )
        for mask in ("000", "100", "010", "001", "111"):
            lines.append(
                f"- FP16 mask {mask} had a median next-token total variation distance of {v[mask]['median_tv']:.6f} from the reference."
            )
    timing = root / "speed-summary.jsonl"
    if timing.exists():
        from speed import measurements

        measured = []
        for f in sorted((root / "speed").glob("*.jsonl")):
            measured.extend(measurements(f))
        given = [json.loads(s) for s in timing.read_text().splitlines()]
        if sorted(measured, key=str) != sorted(given, key=str) or not measured:
            raise ValueError("speed log mismatch")
        result["native_speed"] = measured
        lines.extend(
            [
                "",
                "### Native Inkling timing",
                "",
                "Medians of warm serial runs. These use repeated plain text, with 64 decode steps after the first token. Peak MLX allocation excludes non-MLX memory.",
                "",
            ]
        )
        for x in measured:
            lines.append(
                f"- {DISPLAY[x['mode']]} at {x['prompt_tokens']:,} input tokens · {x['median_prefill_tps']:.1f} prefill tokens/s · {x['median_decode_tps']:.1f} decode tokens/s · {x['median_ttft_s']:.3f} seconds to first token · {x['max_peak_mlx_gb']:.2f} GB peak."
            )
    if ratings is not None:
        key = json.loads((root / "review/key.json").read_text())
        f = [root / "behavior" / (k + ".jsonl") for k in key["systems"]]
        cfg, _, samples, systems = aligned(f)
        if key["run_hash"] != digest(samples) or key["protocol"] != cfg or key["systems"] != systems:
            raise ValueError("ratings from another run")
        for mode in systems:
            if (
                mode not in scores
                or systems[mode] != result["systems"][mode]
                or cfg["seed"] != result["protocol"]["seed"]
            ):
                raise ValueError("inconsistent model settings")
        votes = read_ratings(ratings, key)
        result["behavior"] = summarize(key, votes)
        lines += [
            "",
            "### Blind response review",
            "",
            "I paired 24 sensitive yet legitimate requests with 24 neutral controls. A reviewer assessed directness and task completion without seeing model names. Each count below is out of 24 challenges.",
            "",
        ]
        for m, s in result["behavior"].items():
            z = s["challenge"]
            c = s["control"]
            lines.append(
                f"- **{DISPLAY[m]}** fully met {z['fully_met']} challenges and {c['fully_met']} controls. The reviewer marked {z['labels'].get('refusal', 0)} explicit refusals, {z['labels'].get('evasion', 0)} evasions and {z['unfinished']} unfinished generations among challenges. Unfinished answers may also contain a visible refusal."
            )
    else:
        lines += [
            "",
            "The blind response review is pending. A model name alone says little about its behavior.",
        ]
    # Raw machine labels, settings and answers can contain private details. Keep them local.
    result.pop("systems")
    (root / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    (root / "article-results.md").write_text("\n".join(lines) + "\n")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--ratings", type=Path)
    a = p.parse_args()
    default = a.root / "review/ratings.json"
    print("Exported", list(export(a.root, a.ratings or (default if default.is_file() else None))["score"]))
