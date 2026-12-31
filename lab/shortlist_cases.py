"""Frozen inputs and proposal row identities for the isolated DSpark comparison."""

import json
from pathlib import Path

import numpy as np
from fetch import locate
from long_tasks import LENGTHS, Inputs, plan, select, token_hash
from safetensors import safe_open
from tasks import ROOT, digest, task

LOCKFILE = ROOT / "fixtures/shortlist-lock.json"
ARMS = ("default", "empirical", "prefix")
MODELS = ("q6", "q8", "v21")
SEEDS = (41, 43, 47)
SAMPLES = [
    (
        "en",
        "Write a detailed, 900-word essay about a day on a ferry in a northern harbor. Start with the sound of the engine, follow one passenger and end at dusk.",
    ),
    (
        "ru",
        "Напиши рассказ на 900 слов о фотографе, который нашёл чужую плёнку в старой камере. Начни со сцены в фотолаборатории и проследи судьбу трёх снимков.",
    ),
    (
        "code",
        "Write a complete Python module for a small in-memory library catalogue. Include data classes, validation, search, pagination, deterministic sorting, and at least ten unit tests. Return only Python source.",
    ),
    (
        "en",
        "Write a clear 900-word primer on scheduling a workshop with shared tools. Use two worked examples and end with a checklist for the facilitator.",
    ),
    (
        "ru",
        "Объясни на русском языке, как спроектировать расписание небольшого театра с двумя залами. Используй 900 слов, приведи два подробных примера и заверши памяткой для администратора.",
    ),
    (
        "code",
        "Implement a TypeScript module for an immutable calendar. Include date range splitting, overlaps, validation, and at least ten example tests. Use no external dependencies. Return only TypeScript source.",
    ),
]


def speed():
    return [
        task(f"ab-{i}", group, prompt, None, "human", section="speed")
        for i, (group, prompt) in enumerate(SAMPLES)
    ]


def cases(stage, folder=None):
    if stage == "audit":
        return [t for t in select("screen", folder) if t["section"] != "speed"]
    if stage == "probe":
        return speed()[:1]
    if stage == "bench":
        return speed()
    raise ValueError(stage)


def table(order, ids, default_rows):
    order = np.asarray(order, dtype=np.int32)
    ids = np.asarray(ids, dtype=np.int32)
    chosen = np.flatnonzero(np.isin(order, ids))
    if (
        not 0 < len(chosen) <= len(order)
        or len(set(order.tolist())) != len(order)
        or not 0 < default_rows <= len(order)
    ):
        raise ValueError("invalid draft head")
    ref = order[:default_rows]
    empirical = order[chosen]
    prefix = order[: len(empirical)]
    return dict(
        active=len(order),
        embedded_ids_sha256=token_hash(ids),
        outside_default=int((chosen >= default_rows).sum()),
        outside_prefix=int((chosen >= len(prefix)).sum()),
        arms={
            name: dict(width=len(rows), vocab_sha256=token_hash(rows))
            for name, rows in zip(ARMS, [ref, empirical, prefix], strict=True)
        },
    )


def real_table(work=Path("work")):
    base = locate(work, "base")
    with safe_open(locate(work, "dspark") / "mtp_4bit.safetensors", framework="numpy") as src:
        ids = src.get_tensor("shortlist_ids")
    with safe_open(base / "head_packed.safetensors", framework="numpy") as src:
        order = src.get_tensor("order")
    meta = json.loads((base / "head_meta.json").read_text())
    return table(order, ids, sum(item["rows"] for item in meta[:5]))


def locked(tok, folder=None):
    b = Inputs(tok, folder)
    if b.hash != plan()["archive"]:
        raise ValueError("corpus drift")
    out = dict(archive=b.hash, items={}, prompts=digest(speed()), table=real_table())
    for t in speed():
        d = {}
        for n in LENGTHS:
            ids, pos = b.assemble(t, n)
            d[str(n)] = dict(sha256=token_hash(ids), positions=pos)
        out["items"][t["id"]] = d
    return out


def lock():
    independent = json.loads(LOCKFILE.read_text())
    original = plan()
    if independent["prompts"] != digest(speed()) or independent["archive"] != original["archive"]:
        raise ValueError("prompt inventory drift")
    return dict(independent, items={**original["items"], **independent["items"]})
