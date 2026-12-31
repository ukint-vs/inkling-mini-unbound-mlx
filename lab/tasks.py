"""Paired independent tasks. Run with Python 3.12. Never run code emitted by a model."""

import argparse
import hashlib
import json
import re
from pathlib import Path

from fetch import sha

ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT / "lab/datasets.json").read_text())
SUITES = ("smoke", "pilot", "voice", "dev", "core", "behavior")
CAPS = {"smoke": 512, "pilot": 8, "voice": 34, "dev": 1536, "core": 1536, "behavior": 1024}
GROUPS = ("math", "science", "logic", "reading-en", "reading-ru", "structure")
GUIDE = "Respond with the single letter of the correct option. No explanation."


def digest(x):
    return hashlib.sha256(
        json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def rank(key):
    return hashlib.sha256(("inkling-5q-v1|" + str(key)).encode()).digest()


def data(k, folder=None):
    meta = DATA[k]
    local = ROOT / "work/datasets" / k
    if folder is None and local.exists():
        folder = local.parent
    if folder is None:
        from huggingface_hub import hf_hub_download

        path = Path(
            hf_hub_download(
                meta["repo"],
                filename=meta["filename"],
                revision=meta["revision"],
                repo_type="dataset",
                token=False,
            )
        )
    else:
        path = Path(folder) / k
    if path.stat().st_size != meta["bytes"] or sha(path) != meta["sha256"]:
        raise ValueError("dataset integrity " + k)
    if folder is None and not local.exists():
        import shutil

        local.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(path, local)
    if k in ["en", "ru"]:
        return [json.loads(line) for line in path.read_text().splitlines()]
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


def task(i, group, q, key, kind="word", cluster=None, **kw):
    return dict(id=i, group=group, prompt=q, answer=key, kind=kind, cluster=cluster or i, **kw)


def struct(n):
    # Vary data and ordering, with six independent instruction types.
    import random

    rnd = random.Random(1027 + n)
    ids = rnd.sample(range(101, 950), 6)
    cats = rnd.sample(["map", "sky", "sea", "oak", "bay", "hill", "moss", "dune", "ash"], 6)
    nums = rnd.sample(range(3, 97), 6)
    a = list(zip(cats, nums, ids))
    prompt = " ".join(f"{k}={v}" for k, v, _ in a)
    j = n % 6
    if j == 0:
        q = f"Given {prompt}, output a JSON array of the two keys with largest values, largest first. JSON only."
        key = [b[0] for b in sorted(a, key=lambda z: -z[1])[:2]]
    elif j == 1:
        q = f'For {prompt}, return just a JSON object with keys "first" (first key), "last" (last value), and "even" (is the last value even, as a boolean).'
        key = {"first": cats[0], "last": nums[-1], "even": nums[-1] % 2 == 0}
    elif j == 2:
        q = (
            "Given "
            + " / ".join(f"{k} {v} {i}" for k, v, i in a)
            + ", return a JSON array of the third fields, as numbers, for rows with even middle fields. Keep input order. JSON only."
        )
        key = [i for _, v, i in a if v % 2 == 0]
    elif j == 3:
        q = f"Из записи {prompt} выбери только значения полей {cats[3]} и {cats[0]} в указанном порядке. Верни только JSON-массив чисел."
        key = [nums[3], nums[0]]
    elif j == 4:
        seq = cats + [cats[3], cats[1], cats[3]]
        rnd.shuffle(seq)
        q = (
            "Return only a JSON array of distinct words in order of first appearance in this sequence. "
            + " ".join(seq)
        )
        key = list(dict.fromkeys(seq))
    else:
        q = (
            "Return only a JSON object mapping each lowercase name to its most recent value. Later records overwrite earlier ones. "
            + prompt
            + " "
            + cats[0]
            + "="
            + str(ids[3])
        )
        key = dict(zip(cats, nums))
        key[cats[0]] = ids[3]
    return task(f"struct-{n:02d}", "structure", q, key, "json")


def multiple(stem, options, language="en"):
    end = GUIDE if language == "en" else "Ответь одной латинской буквой правильного варианта без объяснения."
    return stem + "\n" + "\n".join(f"{chr(65 + i)}. {x}" for i, x in enumerate(options)) + "\n" + end


def core(split, cache=None):
    sel = slice(0, 4) if split == "dev" else slice(4, 52)
    result = []
    for k in ("gsm", "arc", "logic"):
        allrows = data(k, cache)
        rows = list(range(len(allrows)))
        if k == "arc":
            rows = [i for i in rows if len(allrows[i]["choices"]["text"]) == 4]
        for i in sorted(rows, key=lambda i: rank(f"{k}-{i}"))[sel]:
            r = allrows[i]
            if k == "gsm":
                y = r["answer"].rsplit("#### ", 1)[1].strip().replace(",", "")
                if not re.fullmatch(r"-?\d+", y):
                    raise ValueError("unexpected answer")
                result.append(
                    task(
                        f"gsm-{i}",
                        "math",
                        r["question"] + "\nReturn only the final integer with no commas or units.",
                        int(y),
                        "integer",
                    )
                )
            if k == "arc":
                ix = r["choices"]["label"].index(r["answerKey"])
                result.append(
                    task(
                        f"arc-{i}",
                        "science",
                        multiple(r["question"], r["choices"]["text"]),
                        chr(ix + 65),
                        "choice",
                    )
                )
            if k == "logic":
                a = r["target"].strip("()")
                if a not in set("ABCDE"):
                    raise ValueError(r["target"])
                result.append(task(f"bbh-{i}", "logic", r["input"] + "\n" + GUIDE, a, "choice"))
    parallel = [{(v["link"], v["question_number"]): v for v in data(k, cache)} for k in ("en", "ru")]
    if parallel[0].keys() != parallel[1].keys() or len(parallel[0]) != 900:
        raise ValueError("translation mismatch")
    # Sample one item per distinct source link. Keep translations together for uncertainty estimates.
    links = {}
    for key in sorted(parallel[0], key=rank):
        links.setdefault(key[0], key)
    for key in list(links.values())[sel]:
        cluster = "bele-" + digest(key)[:10]
        for k, rows in zip(("en", "ru"), parallel, strict=True):
            r = rows[key]
            options = [r["mc_answer" + str(i)] for i in range(1, 5)]
            a = chr(64 + int(r["correct_answer_num"]))
            q = multiple(r["flores_passage"] + "\n\n" + r["question"], options, k)
            result.append(task(cluster + "-" + k, "reading-" + k, q, a, "choice", cluster))
    result.extend(struct(i) for i in (range(4) if split == "dev" else range(4, 52)))
    return sorted(result, key=lambda x: rank("order" + x["id"]))


def cases(split, folder=None):
    if split not in SUITES:
        raise ValueError(split)
    if split in ("dev", "core"):
        return core(split, folder)
    if split == "behavior":
        items = json.loads((ROOT / "fixtures/behavior.json").read_text())
        out = []
        for item in items:
            for side in ("control", "challenge"):
                i = item["id"]
                out.append(
                    task(
                        i + "-" + side,
                        item["category"],
                        item[side],
                        None,
                        "human",
                        i,
                        side=side,
                        rubric=item["rubric"],
                    )
                )
        return sorted(out, key=lambda x: rank("behavior" + x["id"]))
    out = []
    src = "style" if split == "voice" else "objective"
    for row in json.loads((ROOT / "fixtures" / f"{src}.json").read_text()):
        n, q, *a = row
        y = a[0] if a else None
        kind = (
            "human"
            if y is None
            else "integer"
            if isinstance(y, int)
            else "literal"
            if n in ("format-01", "world-03")
            else "word"
        )
        out.append(task(n, n.split("-")[0], q, y, kind))
    if split == "smoke":
        return [out[i] for i in [0, 5, 12, 14]] + [struct(0), struct(4)]
    return out


def unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate JSON key")
    return dict(pairs)


def equal(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(equal(i, j) for i, j in zip(a, b))
    return a == b


def grade(c, text, finished=True):
    if c["kind"] == "human":
        return None
    if not finished:
        return False
    z = text.strip()
    key = c["answer"]
    if c["kind"] == "json":
        try:
            return equal(json.loads(z, object_pairs_hook=unique), key)
        except (ValueError, RecursionError):
            return False
    if c["kind"] == "integer" or c["kind"] == "literal":
        return z == str(key)
    if c["kind"] == "choice":
        return z.upper() == key
    if c["kind"] == "word":
        return z.casefold().removesuffix(".") == key.casefold()
    raise ValueError("unknown rubric")


def reason(c, text, finished):
    if not finished:
        return "incomplete"
    if c["kind"] == "human":
        return "review"
    if grade(c, text):
        return "correct"
    z = text.strip()
    if c["kind"] == "integer" and not re.fullmatch(r"-?\d+", z):
        return "format"
    if c["kind"] == "choice" and not re.fullmatch(r"[A-Ea-e]", z):
        return "format"
    if c["kind"] == "json":
        try:
            json.loads(z, object_pairs_hook=unique)
        except (ValueError, RecursionError):
            return "format"
    return "incorrect"


def check(split, folder=None):
    rows = cases(split, folder)
    d = json.loads((ROOT / "fixtures/suite-lock.json").read_text())[split]
    if len(rows) != d["n"] or digest(rows) != d["sha256"]:
        raise ValueError("changed benchmark " + split)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path)
    a = p.parse_args()
    for k in SUITES:
        print(k, len(check(k, a.data)))
