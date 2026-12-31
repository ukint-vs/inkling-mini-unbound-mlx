"""Backend-independent route and first-position comparisons. No MLX import."""

import numpy as np

STAGES = (("entry", 0, 6), ("pass1", 6, 18), ("pass2", 18, 30), ("pass3", 30, 42), ("exit", 42, 48))


def probabilities(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("invalid logits")
    z = np.exp(x - x.max())
    return z / z.sum()


def compare(a, b):
    ids = list(a["ids"])
    if ids != list(b["ids"]):
        raise ValueError("prompt differs")
    if ids.count(200000) != 1 or ids[-3:] != [200010, 200001, 200004]:
        raise ValueError("expected forced one-turn text template")
    pos = ids.index(200000) + 2
    if pos >= len(ids) - 3 or ids[pos - 1] != 200004:
        raise ValueError("missing user text")
    x, y = a["routes"], b["routes"]
    for t in (x, y):
        if (
            t.shape != (48, len(ids), 8)
            or t.min() < 0
            or t.max() >= 128
            or (np.diff(np.sort(t, axis=-1), axis=-1) == 0).any()
        ):
            raise ValueError("invalid routing")
    miss = ~(x[..., None] == y[..., None, :]).any(-1)
    user = miss[:, pos:-3]
    p, q = probabilities(a["logits"]), probabilities(b["logits"])
    if p.size != q.size:
        raise ValueError("different output vocabularies")
    ret = dict(
        tv=float(np.abs(p - q).sum() / 2),
        same_top=bool(p.argmax() == q.argmax()),
        all_changed=int(miss.sum()),
        all_slots=int(miss.size),
        prefix_changed=int(miss[:, :pos].sum()),
        suffix_changed=int(miss[:, -3:].sum()),
        user_changed=int(user.sum()),
        user_slots=int(user.size),
        user_per_stage={
            k: dict(changes=int(user[i:j].sum()), slots=int(user[i:j].size)) for k, i, j in STAGES
        },
    )
    if "states" in a and "states" in b:
        ra, rb = [v["states"][pos:-3].astype(np.float64) for v in (a, b)]
        ret["relative_l2_before_final_middle_layer"] = (
            np.sqrt(((ra - rb) ** 2).sum(axis=(0, 2)) / np.maximum(1e-18, (ra**2).sum(axis=(0, 2))))
        ).tolist()
    return ret


def summarize(rows):
    def mean(k):
        return float(np.mean([r[k] for r in rows]))

    def total(k):
        return sum(r[k] for r in rows)

    d = dict(
        n=len(rows),
        mean_tv=mean("tv"),
        median_tv=float(np.median([r["tv"] for r in rows])),
        top_agree=total("same_top"),
    )
    for k in ["all_changed", "all_slots", "prefix_changed", "user_changed", "user_slots", "suffix_changed"]:
        d[k] = total(k)
    d["user_per_stage"] = {}
    for k, _, _ in STAGES:
        slots = sum(v["user_per_stage"][k]["slots"] for v in rows)
        count = sum(v["user_per_stage"][k]["changes"] for v in rows)
        d["user_per_stage"][k] = dict(changes=count, slots=slots, pct=100 * count / slots)
    state = "relative_l2_before_final_middle_layer"
    if state in rows[0]:
        d["median_" + state] = np.median([r[state] for r in rows], axis=0).tolist()
    return d
