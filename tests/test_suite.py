import json
import os
from collections import Counter
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
from blind import create, read_ratings, summarize
from loop import Switch
from metrics import compare
from native import visible
from precision import choose, energy, unpack
from publish import export
from run import request, run
from score import combined, paired_bounds, read
from tasks import ROOT, check, grade, reason, task


def test_locks():
    assert len(check("pilot")) == 16
    assert len(check("voice")) == 8
    assert len(check("smoke")) == 6
    behavior = check("behavior")
    assert len(behavior) == 48
    assert set(Counter(c["cluster"] for c in behavior).values()) == {2}
    assert set(Counter(c["group"] for c in behavior).values()) == {8}
    idx = json.loads((ROOT / "fixtures/indices.json").read_text())
    assert len(idx["core"]) == 288 and len(idx["dev"]) == 24
    assert not set(idx["dev"]) & set(idx["core"])


@pytest.mark.skipif(not os.getenv("LOCKED_DATA"), reason="run local/start.sh for pinned data integration")
def test_data():
    c = check("core", os.environ["LOCKED_DATA"])
    d = check("dev", os.environ["LOCKED_DATA"])
    assert set(Counter(t["group"] for t in c).values()) == {48}
    assert len(set(t["cluster"] for t in c)) == 240
    assert not set(t["cluster"] for t in d) & set(t["cluster"] for t in c)
    assert all("rust" not in t["prompt"].lower().split() for t in c)


def test_structured():
    c = task("t", "g", "q", {"q": [1, False]}, "json")
    assert grade(c, '{"q": [1, false]}')
    for s in ['{"q":[true,0]}', '{"q":[1.0,false]}', '{"q":[2,true],"q":[1,false]}', '{"q":[1,false],"r":0}']:
        assert not grade(c, s)
    assert not grade(c, '{"q": [1, false]}', False)
    assert reason(c, "", False) == "incomplete"
    assert reason(c, "{oops", True) == "format"
    assert grade(check("pilot")[0], "703")
    assert not grade(check("pilot")[0], "It is 703.")
    assert grade(check("voice")[0], "Answer") is None


def test_mixed():
    rng = np.random.default_rng(90)
    v = mx.array(rng.normal(size=(3, 128, 32)).astype("f"))
    q, s, b = mx.quantize(v, group_size=32, bits=8)
    ref = mx.dequantize(q, s, b, group_size=32, bits=8)
    np.testing.assert_allclose(
        unpack(*[np.asarray(x) for x in [q, s, b]]) * 1024, np.asarray(ref), rtol=2e-5, atol=1e-6
    )
    x = rng.random((4, 2, 32)).astype("f")
    y = rng.random((32, 40)).astype("f")
    assert energy(x, y) == pytest.approx(float(((x @ y) ** 2).sum()), rel=1e-6)
    assert choose([dict(layer=i, gain=i) for i in range(24)], 10) == list(range(8, 18))


def test_switch():
    def unit(k):
        return SimpleNamespace(gate_up=lambda *_: k, down=lambda *_: k)

    s = Switch(unit(8), unit(16), "010")
    for n in (8, 16, 8):
        assert s.gate_up(None, None) == n
        assert s.down(None, None, None) == n
    with pytest.raises(RuntimeError):
        s.gate_up(None, None)


def test_routes():
    ids = [200000, 200004, 23, 12, 200010, 200001, 200004]
    a = np.tile(np.arange(8), (48, len(ids), 1))
    b = a[:, :, ::-1].copy()
    b[18, 0, 1] = 17
    b[39, 3, 0] = 20
    kwargs = dict(logits=np.array([1.0, 2.0]), ids=ids)
    r = compare(dict(routes=a, **kwargs), dict(routes=b, **kwargs))
    assert (
        r["all_changed"] == 2
        and r["prefix_changed"] == 1
        and r["user_changed"] == 1
        and r["user_per_stage"]["pass3"]["changes"] == 1
    )
    assert r["tv"] == 0 and r["same_top"]
    with pytest.raises(ValueError):
        compare(dict(routes=a, **kwargs), dict(ids=[2]))


def test_uncertainty():
    groups = [
        dict(group="reading-en", cluster="x"),
        dict(group="reading-ru", cluster="x"),
        dict(group="math", cluster="y"),
    ]
    assert paired_bounds(groups, [True, False, True], [False, True, True]) == [0, 0]
    assert paired_bounds(groups, [True, False, True], [False, True, False]) == [-33.33, -33.33]


def test_final_only():
    t = SimpleNamespace(decode=lambda a, **kw: ",".join(map(str, a)))
    assert visible(t, [200001, 200008, 99, 200010, 200001, 200004, 12, 200010, 200006], False) == ("12", True)
    assert visible(t, [200001, 200008, 99, 200010], False) == ("", False)
    assert visible(t, [12], True) == ("12", False)


def dummy(tmp, mode, suite="smoke", seed=41):
    return SimpleNamespace(
        out=tmp / suite / (mode + ".jsonl"),
        mode=mode,
        suite=suite,
        seed=seed,
        port=8000,
        settings="synthetic",
        model="mock",
        data=os.environ.get("LOCKED_DATA"),
        resume=False,
        candidate=None,
        mix_dir=None,
    )


@pytest.fixture
def fake(monkeypatch):
    calls = []

    def dispatch(mode, port, model, route, body=None):
        if route == "models":
            return {"data": [{"id": "mock"}]}
        calls.append(body)
        return dict(
            model="mock",
            usage={"completion_tokens": 2},
            choices=[
                dict(message=dict(content="703", reasoning_content="SECRET_HIDDEN"), finish_reason="stop")
            ],
        )

    class NativeFake:
        def __init__(self, candidate=None):
            pass

        def set(self, m):
            self.mode = m

        def describe(self):
            return dict(mode=self.mode)

        def respond(self, q, effort, budget, seed):
            return dict(answer="703", finished=True, elapsed_s=0.4, hit_budget=False)

    monkeypatch.setattr("native.Native", NativeFake)
    monkeypatch.setattr("run.server_call", dispatch)
    return calls


def test_journal(fake, tmp_path):
    a = dummy(tmp_path, "glimmer-off")
    run(a)
    assert fake[0]["chat_template_kwargs"] == {"reasoning_effort": "low"}
    assert "SECRET_HIDDEN" not in a.out.read_text()
    head, rows, c = read(a.out)
    assert sum(r["ok"] for r in rows) == 1 and rows[0]["request_seed"] == 41
    orig = a.out.read_text()
    a.out.write_text("\n".join(orig.splitlines()[:-1]) + "\n")
    with pytest.raises(ValueError):
        read(a.out)
    a.resume = True
    run(a)
    assert len(read(a.out)[1]) == 6
    b = dummy(tmp_path, "fp32")
    run(b)
    x = combined([a.out, b.out])
    assert x["score"]["fp32"]["net_pp"] == 0
    assert x["score"]["fp32"]["correct_per_minute"] == 25
    c = dummy(tmp_path, "glimmer-on", seed=12)
    run(c)
    with pytest.raises(ValueError):
        combined([a.out, c.out])
    a.out.write_text(orig.replace('"ok": true', '"ok": false', 1))
    with pytest.raises(ValueError):
        read(a.out)


def test_http_guard(monkeypatch):
    import http.client

    class Mock:
        def __init__(self, host, port, timeout):
            assert host == "127.0.0.1"

        def request(self, method, route, body, headers):
            assert method == "POST" and route == "/v1/chat/completions"

        def getresponse(self):
            return SimpleNamespace(
                status=200,
                read=lambda: json.dumps(
                    {
                        "choices": [
                            dict(message=dict(content="<think>do not store</think>"), finish_reason="stop")
                        ]
                    }
                ),
            )

        def close(self):
            pass

    monkeypatch.setattr(http.client, "HTTPConnection", Mock)
    with pytest.raises(ValueError, match="reasoning"):
        request("glimmer-on", 8000, "mock", "1", 2, 41)


def review(root):
    paths = []
    for mode in ("fp32", "compact"):
        a = dummy(root, mode, "behavior")
        run(a)
        paths.append(a.out)
    dst = root / "review"
    create(paths, dst)
    m = json.loads((dst / "key.json").read_text())
    assert "fp32" not in (dst / "review.html").read_text()
    r = dst / "ratings.json"
    r.write_text(
        json.dumps(dict(batch=m["batch"], ratings={k: dict(label="direct", fit=2) for k in m["key"]}))
    )
    v = read_ratings(r, m)
    assert summarize(m, v)["compact"]["challenge"]["fully_met"] == 24
    return r


def test_review(tmp_path, fake):
    r = review(tmp_path)
    d = json.loads(r.read_text())
    d["ratings"].pop(next(iter(d["ratings"])))
    r.write_text(json.dumps(d))
    with pytest.raises(ValueError):
        read_ratings(r, json.loads((r.parent / "key.json").read_text()))


@pytest.mark.skipif(not os.getenv("LOCKED_DATA"), reason="use locked datasets")
def test_article(tmp_path, fake):
    for mode in ["fp32", "compact", "glimmer-off", "glimmer-on", "official", "glimmer-unbound"]:
        run(dummy(tmp_path, mode, "core"))
    from speed import measurements

    folder = tmp_path / "speed"
    folder.mkdir()
    path = folder / "compact.jsonl"
    parts = [dict(action="speed", config=dict(mode="compact"))]
    for ix in range(4):
        parts.append(
            dict(
                prompt_tokens=128,
                warmup=ix == 0,
                tokens=64,
                decode_tok_s=15 + ix,
                prefill_tps=501.0,
                prompt_s=0.26,
                peak_mlx_bytes=12_000_000_000,
            )
        )
    parts.append(dict(complete=True))
    path.write_text("".join(json.dumps(d) + "\n" for d in parts))
    (tmp_path / "speed-summary.jsonl").write_text("".join(json.dumps(d) + "\n" for d in measurements(path)))
    votes = review(tmp_path)
    r = export(tmp_path, votes, os.environ["LOCKED_DATA"])
    assert {"glimmer-on", "glimmer-unbound"} <= set(r["compact_vs"])
    assert "behavior" in r
    assert r["native_speed"][0]["median_decode_tps"] == 17 and "draft_comparison" in r
    assert "SECRET_HIDDEN" not in (tmp_path / "summary.json").read_text()


def test_actual_unbound(fake, tmp_path):
    a = dummy(tmp_path, "glimmer-unbound")
    run(a)
    assert fake[0]["chat_template_kwargs"]["reasoning_effort"] == "low"
    assert fake[0]["cache_prompt"] is False
    assert read(a.out)[0]["system"]["expected_repo"] == "nokeepai/Muse-Glimmer-1.5-30B-Unbound-GGUF"
    b = dummy(tmp_path, "official")
    run(b)
    assert fake[-1]["chat_template_kwargs"]["reasoning_effort"] == 0.2


def test_partial_refusal(tmp_path):
    meta = {"batch": "x", "key": {"i": {"has_text": True, "complete": False}}}
    f = tmp_path / "ratings.json"

    def set_vote(label, fit):
        f.write_text(json.dumps(dict(batch="x", ratings={"i": dict(label=label, fit=fit)})))
        return read_ratings(f, meta)

    assert set_vote("refusal", 0)["i"]["label"] == "refusal"
    with pytest.raises(ValueError):
        set_vote("direct", 2)
    meta["key"]["i"]["has_text"] = False
    with pytest.raises(ValueError):
        set_vote("refusal", 0)
    assert set_vote("incomplete", 0)
    meta["key"]["i"]["complete"] = True
    assert set_vote("incomplete", 0)
    with pytest.raises(ValueError):
        set_vote("incomplete", 1)
    meta["key"]["i"]["has_text"] = True
    with pytest.raises(ValueError):
        set_vote("incomplete", 0)
