"""Local-only harness fixtures. All simulated timing files live in pytest's tmp_path."""

import json
import os
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
from long_run import add, emit
from long_tasks import LENGTHS
from shortlist_cases import ARMS, SEEDS, cases, lock, table
from shortlist_report import compare, present, read_set
from shortlist_run import Arm, check_arm, header, path_for, schedule

DATA = os.getenv("LOCKED_DATA")
ENV = {"machine": {"chip": "fixture", "system": "test"}, "packages": {"q6": {"total_bytes": 100}}}


def test_layout_and_control():
    spec = lock()["table"]
    assert [spec["arms"][a]["width"] for a in ARMS] == [125037, 32768, 32768]
    assert spec["outside_default"] == 587 and spec["outside_prefix"] == 17731
    tiny = table([3, 0, 1, 2], [1, 3, 3, 7], 3)
    x = Arm.__new__(Arm)
    x.head = SimpleNamespace(_draft_cache={0: (None, None, None, np.array([3, 1]))})
    x.plan = tiny["arms"]["empirical"]
    assert x.confirm_head() == x.plan["vocab_sha256"]
    x.plan = tiny["arms"]["prefix"]
    with pytest.raises(ValueError):
        x.confirm_head()
    x.head._draft_cache.clear()
    with pytest.raises(ValueError):
        x.confirm_head()


def test_rotations():
    for n in LENGTHS:
        runs = [a for length, seed, a in schedule("bench") if length == n]
        for i in range(3):
            assert set(runs[i::3]) == set(ARMS)
    assert len(list(schedule("probe"))) == 6
    assert len(list(schedule("bench"))) * len(cases("bench")) == 108
    assert Counter(t["group"] for t in cases("bench")) == {"ru": 2, "code": 2, "en": 2}


def sample(q, h, lk):
    a = h["arm"]
    n = h["n"]
    speed = q["section"] == "speed"
    sec = {"empirical": 1.0, "default": 2.0, "prefix": 1.5}[a]
    values = dict(
        engine="dspark_adaptive_sample",
        prompt_tokens=n,
        generated_tokens=256 if speed else 16,
        cache_tokens=0,
        model_prefill_s=10.0,
        draft_prefill_s=1.0,
        prefill_s=11.0,
        prefill_tps=n / 11.0,
        elapsed_s=11.0 + sec,
        decode_s=sec,
        decode_tps=(255 if speed else 15) / sec,
        engine_tps=15.0,
        peak_mlx_bytes=1200,
        peak_rss_bytes=2000,
        peak_footprint_bytes=None,
        swap_before_bytes=0,
        swap_after_bytes=0,
        samples=54,
        draft_checks=85 if speed else 5,
        tokens_per_check=3.0,
        serial_steps=0,
        answer="fixture",
        finished=True,
        hit_budget=False,
        sampling_shortlist="default" if a == "default" else "empirical",
        head_sha256=h["plan"]["vocab_sha256"],
        sampling_rows=h["plan"]["width"],
    )
    return add(values, q, h, lk)


def write_set(root, stage, folder=None):
    lk = lock()
    for n, seed, a in schedule(stage):
        h = header(stage, "q6", n, seed, a, ENV, lk["table"])
        dest = path_for(root, h)
        dest.parent.mkdir(exist_ok=True, parents=True)
        emit(dest, h)
        for q in cases(stage, folder):
            emit(dest, sample(q, h, lk))


def test_synthetic_pairing_and_resume(tmp_path):
    stage = "bench"
    write_set(tmp_path, stage)
    grid, missing = read_set(tmp_path, stage, "q6", ENV)
    assert not missing
    result, s = present(tmp_path, stage, "q6", ENV, grid)
    json.dumps(result, allow_nan=False)
    assert "1.500×" in s
    for n, v in result["lengths"].items():
        a = v["pairs"]["empirical_vs_default"]
        assert a["decode"] == 2 and a["wall"] == pytest.approx(13 / 12) and a["n"] == 18
        assert a["decode_interval"] == [2, 2] and a["by_group"]["code"]["n"] == 6
        assert v["arms"]["prefix"]["emitted_per_check"] == 3
    sub = grid[32768]
    r = next(iter(sub["empirical"].values()))
    h = header("bench", "q6", 32768, SEEDS[0], "empirical", ENV, lock()["table"])
    for bad in [dict(sampling_rows=125037), dict(head_sha256="x"), dict(sampling_shortlist="default")]:
        with pytest.raises(ValueError):
            check_arm(dict(r, **bad), h)
    group = {q["id"]: q["group"] for q in cases("bench")}
    r["generated_tokens"] = 14
    assert compare(sub["empirical"], sub["default"], group)["n"] == 17
    r["request_seed"] += 1
    with pytest.raises(ValueError):
        compare(sub["empirical"], sub["default"], group)
    path_for(tmp_path, h).unlink()
    _, missing = read_set(tmp_path, stage, "q6", ENV)
    assert missing == [(32768, SEEDS[0], "empirical", 6)]


@pytest.mark.skipif(not DATA, reason="verified data installed during setup")
def test_audit_review(tmp_path):
    assert len(cases("audit", DATA)) == 30
    write_set(tmp_path, "audit", DATA)
    grid, missing = read_set(tmp_path, "audit", "q6", ENV, DATA)
    assert not missing
    result, text = present(tmp_path, "audit", "q6", ENV, grid, True, DATA)
    assert len(list(tmp_path.rglob("review.html"))) == 2 and "ratings pending" in text
    for key in tmp_path.rglob("key.json"):
        meta = json.loads(key.read_text())
        assert len(meta["key"]) == 24
        answers = {k: dict(label="direct", fit=2) for k in meta["key"]}
        (key.parent / ("ratings-" + meta["batch"][:8] + ".json")).write_text(
            json.dumps(dict(batch=meta["batch"], ratings=answers))
        )
    rated, text = present(tmp_path, "audit", "q6", ENV, grid, False, DATA)
    assert all(v["behavior"]["status"] == "rated" for v in rated["lengths"].values())
