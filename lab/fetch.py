"""Fetch only the pinned public inputs. Never publish weights or read a private repo."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCK = json.loads((HERE / "inputs.json").read_text())


def sha(file):
    with Path(file).open("rb") as s:
        return hashlib.file_digest(s, "sha256").hexdigest()


def verify(root, key):
    root = Path(root)
    data = LOCK[key]

    def check(pair):
        name, entry = pair
        p = root / name
        if not p.is_file() or p.stat().st_size != entry["size"]:
            raise ValueError(f"Missing or wrong size: {name}")
        if entry["sha256"] and sha(p) != entry["sha256"]:
            raise ValueError(f"Hash mismatch: {name}")
        return p.stat().st_size

    with ThreadPoolExecutor(3) as pool:
        total = sum(pool.map(check, data["files"].items()))
    if total != data["total"]:
        raise ValueError("lock size mismatch")
    return total


def fetch(key):
    from huggingface_hub import snapshot_download

    d = LOCK[key]
    result = Path(
        snapshot_download(
            d["repo"], revision=d["revision"], allow_patterns=list(d["files"]), max_workers=4, token=False
        )
    )
    verify(result, key)
    return result


def locate(root, key):
    return Path(json.loads((Path(root) / (key + ".json")).read_text())["path"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("keys", nargs="+", choices=list(LOCK))
    p.add_argument("--dir", default="work")
    p.add_argument("--offline", action="store_true")
    args = p.parse_args()
    folder = Path(args.dir)
    folder.mkdir(parents=True, exist_ok=True)
    for key in args.keys:
        src = locate(folder, key) if args.offline else fetch(key)
        if args.offline:
            verify(src, key)
        (folder / (key + ".json")).write_text(
            json.dumps({"path": str(src.resolve()), "revision": LOCK[key]["revision"]}) + "\n"
        )
        print(key, LOCK[key]["repo"], LOCK[key]["total"], "bytes verified", src)


if __name__ == "__main__":
    main()
