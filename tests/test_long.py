"""Transport, scoring and ledger tests use fixtures. Synthetic responses stay under pytest's temp directory."""

import json
import os
from collections import Counter

import pytest
import q6
from long_report import compute, describe, ratio, read_grid
from long_run import add, emit, header, journal, load, validate
from long_runtime import Monitor, verify_llama, verify_mlx
from long_tasks import (
    CONTROLS,
    LENGTHS,
    LIMIT,
    MODES,
    PRIMARY,
    PROFILES,
    chosen,
    inventory,
    locked_plan,
    plan,
    probes,
    select,
)
from tasks import ROOT, grade

DATA = os.getenv("LOCKED_DATA")
needs_data = pytest.mark.skipif(
    not DATA, reason="setup will supply the verified dataset cache"
)


def test_long_plan():
    lock = plan()
    assert lock["limit"] == LIMIT and len(lock["items"]) == 377
    previous = set()
    for k, count in zip(PROFILES, [1, 33, 143, 377], strict=True):
        z = lock["profiles"][k]
        assert previous < set(z) and len(z) == len(set(z)) == count
        previous = set(z)
    for key, v in lock["items"].items():
        assert v["32768"]["sha256"] != v["65536"]["sha256"]
        for n in LENGTHS:
            assert all(0 < p < n for p in v[str(n)]["positions"])
            if key.startswith("ctx-"):
                assert 5 <= len(v[str(n)]["positions"]) <= 7
    for i in range(36):
        t = probes(i)
        assert grade(t, str(t["answer"]))
        assert not grade(t, "", False)


def test_q6_kernels():
    assert max(q6.selftest()) < 0.01
    assert q6.recipe()["private_bits"] == 6


def test_server_counts_and_sampler():
    f = dict(
        tokens=[15, 21],
        tokens_predicted=2,
        tokens_evaluated=32768,
        tokens_cached=32769,
        timings=dict(
            prompt_n=32768, predicted_n=2, cache_n=0, prompt_ms=7, predicted_ms=1
        ),
        generation_settings=dict(
            temperature=0.60000002384, seed=42, samplers=["temperature"]
        ),
        stop_type="eos",
        truncated=False,
    )
    assert verify_llama(f, 32768, 42)[0] == [15, 21]
    for bad in [
        dict(truncated=True),
        dict(tokens_evaluated=32767),
        dict(tokens_predicted=3),
        dict(tokens=[]),
        dict(timings=dict(f["timings"], cache_n=1)),
        dict(timings=dict(f["timings"], prompt_n=1)),
        dict(generation_settings=dict(f["generation_settings"], samplers=["top_k"])),
    ]:
        with pytest.raises(ValueError):
            verify_llama(dict(f, **bad), 32768, 42)


def test_drafter_cannot_fall_back_silently():
    st = dict(
        mode="dspark_adaptive_sample",
        prompt_tokens=65536,
        prompt_cached_tokens=0,
        generated_tokens=256,
        temp=0.6,
        top_k=0,
        top_p=1.0,
        eff_margin=0,
        ngram_rounds=0,
        rounds=88,
        rounds_s=3.0,
        prompt_s=25.0,
        drafter_prompt_s=1.0,
        decode_tok_s=85.0,
        tokens_per_check=2.1,
    )
    assert verify_mlx(st, True, 65536, 256)["draft_checks"] == 88
    for bad in [
        dict(rounds=0),
        dict(mode="serial"),
        dict(prompt_cached_tokens=2),
        dict(ngram_rounds=1),
        dict(eff_margin=0.1),
        dict(temp=0),
    ]:
        with pytest.raises(ValueError):
            verify_mlx(dict(st, **bad), True, 65536, 256)
    assert (
        verify_mlx(dict(st, mode="serial", rounds=0), False, 65536, 256)["engine"]
        == "serial"
    )


def test_memory_counter():
    with Monitor(os.getpid()) as x:
        pass
    assert x.measured["peak_rss_bytes"] > 0 and x.measured["samples"] >= 2


def test_unpaired_speed():
    a = dict(
        section="speed", id="a", generated_tokens=256, elapsed_s=9.0, decode_tps=12.0
    )
    b = dict(a, generated_tokens=230)
    assert ratio([a], [b])["n"] == 0
    assert ratio([a], [dict(a, elapsed_s=18.0)])["wall_speedup"] == 2.0


@needs_data
def test_long_inventory():
    for k, total in zip(PROFILES, [16, 312, 1280, 3152], strict=True):
        assert 2 * sum(len(chosen(k, m, DATA)) for m in MODES) == total
        cases = select(k, DATA)
        assert {t["cluster"] for t in cases if t["group"] == "reading-en"} == {
            t["cluster"] for t in cases if t["group"] == "reading-ru"
        }
        assert all(
            n == 2
            for n in Counter(
                t["cluster"] for t in cases if t["section"] == "behavior"
            ).values()
        )
    assert len(inventory(DATA)) == 377


@needs_data
def test_tokenizer_rebuild():
    if not (ROOT / "work/base.json").exists() and not os.environ.get("TOKENIZER_DIR"):
        pytest.skip("local tokenizer not supplied")
    from fetch import locate
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        os.getenv("TOKENIZER_DIR") or locate(ROOT / "work", "base"),
        local_files_only=True,
        trust_remote_code=False,
    )
    assert locked_plan(tok, DATA) == plan()


def fake(t, h, lock):
    m = h["mode"]
    n = h["n"]
    draft = m in (*PRIMARY[1:], "stock")
    ans = str(t["answer"]) if t["kind"] == "integer" and m != "q6" else "fixture"
    engine = (
        "llama.cpp"
        if m == "official"
        else ("serial" if m in CONTROLS else "dspark_adaptive_sample")
    )
    return add(
        dict(
            engine=engine,
            prompt_tokens=n,
            generated_tokens=256,
            cache_tokens=0,
            model_prefill_s=19.0,
            draft_prefill_s=1.0,
            prefill_s=20.0,
            prefill_tps=n / 20.0,
            elapsed_s=24.0,
            decode_s=4.0,
            decode_tps=255 / 4,
            engine_tps=64.0,
            peak_mlx_bytes=None if m == "official" else 1200,
            peak_rss_bytes=2000,
            peak_footprint_bytes=None,
            swap_before_bytes=0,
            swap_after_bytes=0,
            samples=54,
            draft_checks=150 if draft else 0,
            tokens_per_check=1.7 if draft else None,
            serial_steps=0,
            answer=ans,
            finished=True,
            hit_budget=False,
        ),
        t,
        h,
        lock,
    )


@needs_data
def test_long_grid_and_blind_report(tmp_path):
    env = {
        "machine": dict(chip="fixture", system="fixture"),
        "packages": {m: dict(total_bytes=500, dspark_bytes=20) for m in MODES},
    }
    grid, missing = read_grid(tmp_path, "screen", 41, env, DATA)
    assert len(missing) == 16
    lock = plan()
    for n in LENGTHS:
        for mode in MODES:
            h = header(env, mode, n, 41)
            path = journal(tmp_path, n, mode)
            path.parent.mkdir(exist_ok=True)
            emit(path, h)
            for t in chosen("screen", mode, DATA):
                r = fake(t, h, lock)
                emit(path, r)
    grid, missing = read_grid(tmp_path, "screen", 41, env, DATA)
    assert not missing
    assert read_grid(tmp_path, "study", 41, env, DATA)[1]
    probe, miss = read_grid(tmp_path, "probe", 41, env, DATA)
    assert not miss and "Preliminary" in describe(
        compute(tmp_path, probe, "probe", 41, env, False, DATA)
    )
    d = compute(tmp_path, grid, "screen", 41, env, True, DATA)
    assert "Pending independent ratings" in describe(d)
    assert d["lengths"][65536]["context"]["q6_vs_q8"]["retained"] == 0
    assert d["lengths"][32768]["core"]["official_vs_official"]["n"] == 12
    assert d["lengths"][65536]["vs_serial"]["q8"]["n"] == 3
    for p in tmp_path.glob("review-*/key.json"):
        k = json.loads(p.read_text())
        assert (
            len(k["key"]) == 60
            and "dspark_adaptive_sample" not in (p.parent / "review.html").read_text()
        )
        votes = {i: dict(label="direct", fit=2) for i in k["key"]}
        (p.parent / ("ratings-" + k["batch"][:8] + ".json")).write_text(
            json.dumps(dict(batch=k["batch"], ratings=votes))
        )
    doc = compute(tmp_path, grid, "screen", 41, env, False, DATA)
    assert "Pending independent ratings" not in describe(doc)
    assert (
        doc["lengths"][65536]["behavior"]["vs_q4"]["q8"]["challenge"]["direct_and_met"]
        == 6
    )
    assert doc["lengths"][32768]["behavior"]["vs_stock"]["q6"]["challenge"]["n"] == 6
    assert "Q6 vs the same packed base" in describe(doc)
    assert Counter(t["section"] for t in chosen("full", "stock", DATA)) == {
        "behavior": 48,
        "speed": 5,
    }
    json.dumps(doc, allow_nan=False)
    for change in [
        dict(cache_tokens=2),
        dict(request_seed=3),
        dict(answer="changed"),
        dict(prompt_tokens=33),
        dict(draft_checks=9),
        dict(ok=True),
    ]:
        with pytest.raises(ValueError):
            validate(t, dict(r, **change), h, lock)
    emit(path, r)
    with pytest.raises(ValueError):
        load(path, h, {t["id"]: t for t in inventory(DATA)}, lock)


def test_q4_request_uses_ids_and_drops_reasoning():
    from long_runtime import Official, request

    class Mock(Official):
        def __init__(self):
            self.pid = os.getpid()

        def before(self):
            pass

        def rpc(self, url, body):
            assert url == "/completion" and body["prompt"] == [23] * 32768
            assert (
                body["return_tokens"]
                and not body["cache_prompt"]
                and not body["stream"]
            )
            # Header, synthetic non-visible tokens, final answer, terminator.
            tokens = [200001, 200008, 19, 200010, 200001, 200004, 20, 200010, 200006]
            size = len(tokens)
            return dict(
                tokens=tokens,
                tokens_predicted=size,
                tokens_evaluated=len(body["prompt"]),
                timings=dict(
                    prompt_n=32768,
                    predicted_n=size,
                    cache_n=0,
                    prompt_ms=20,
                    predicted_ms=10,
                ),
                generation_settings=body,
                stop_type="eos",
                truncated=False,
            )

    class T:
        def decode(self, ids, **kw):
            assert ids == [20]
            return "5"

    r = request(Mock(), T(), [23] * 32768, 256, 220)
    assert r["finished"] and r["answer"] == "5" and r["peak_mlx_bytes"] is None
    assert r["generated_tokens"] == 9 and r["decode_tps"] == 800


def test_mlx_sampler_selection(monkeypatch):
    import types

    from long_runtime import Metal
    from runtime_mlx.inkling import generate

    def stream(model, *args, **kw):
        draft = len(args) == 2
        assert kw["temp"] == 0.6 and not kw["prompt_cache"] and kw["seed"] == 41
        assert kw["max_tokens"] == 3 and len(args[-1]) == 65536
        if draft:
            assert not kw["ngram"] and kw["tree"] == "linear" and kw["adaptive"]
        kw["stats_out"].update(
            mode="dspark_adaptive_sample" if draft else "serial",
            prompt_tokens=65536,
            prompt_cached_tokens=0,
            generated_tokens=3,
            temp=0.6,
            top_k=0,
            top_p=1,
            eff_margin=0,
            ngram_rounds=0,
            rounds=int(draft),
            rounds_s=1.0,
            prompt_s=3.0,
            drafter_prompt_s=float(draft),
            decode_tok_s=2.0,
        )
        yield [200001, 200004]
        yield [200006]

    monkeypatch.setattr(generate, "stream_serial", stream)
    monkeypatch.setattr(generate, "stream_dspark", stream)
    engine = Metal.__new__(Metal)
    engine.eng = types.SimpleNamespace(model=None)
    for d in [None, object()]:
        engine.drafter = d
        tokens, stats = engine.run([7] * 65536, 3, 41)
        assert len(tokens) == 3 and stats["draft_checks"] == int(d is not None)
