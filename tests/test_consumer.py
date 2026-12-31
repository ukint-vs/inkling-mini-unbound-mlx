"""Model-free tests for the public command line and the adapter installer."""

from types import SimpleNamespace

import inkling
import pytest
import q6
from fetch import LOCK, sha
from long_runtime import package_info


def fixture(path):
    path.mkdir()
    for name in q6.FILES:
        (path / name).write_text(name)
    return sha(path / q6.WEIGHT), sha(path / "manifest.json")


def test_install_validated(tmp_path, monkeypatch):
    src, out = tmp_path / "source", tmp_path / "installed"
    w, m = fixture(src)

    def check(stage, base):
        assert set(x.name for x in stage.iterdir()) == q6.FILES
        assert base == "local" and not out.exists()
        return None, dict(weight_sha256=w)

    monkeypatch.setattr(q6, "read", check)
    assert inkling.install(src, out, "local", w, m)["manifest_sha256"] == m
    assert not any(x.is_symlink() for x in out.iterdir())
    with pytest.raises(FileExistsError):
        inkling.install(src, out, "local", w, m)


def test_corrupt_or_extra_file(tmp_path):
    src, out = tmp_path / "source", tmp_path / "installed"
    w, m = fixture(src)
    for a, b in [(w, "0" * 64), ("f" * 64, m), (w, "bad")]:
        with pytest.raises(ValueError):
            inkling.install(src, out, None, a, b)
        assert not out.exists()
    (src / "private-notes").write_text("never install")
    with pytest.raises(ValueError):
        inkling.install(src, out, None, w, m)


def test_pinned_hub_fetch(monkeypatch, tmp_path):
    import huggingface_hub

    path = tmp_path / "cache"
    w, m = fixture(path)
    (path / "irrelevant.txt").write_text("ignored")

    def fetch(repo, revision, allow_patterns, token):
        assert (
            token is False and revision == "1" * 40 and set(allow_patterns) == q6.FILES
        )
        return str(path)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fetch)
    monkeypatch.setattr(inkling, "WORK", tmp_path)
    monkeypatch.setattr(q6, "read", lambda stage, base: (None, dict(weight_sha256=w)))
    a = SimpleNamespace(
        repo="example/adapter", weights=w, manifest=m, private=False, revision="1" * 40
    )
    a.revision = "main"
    with pytest.raises(ValueError):
        inkling.fetch(a, None)
    a.revision = "1" * 40
    assert inkling.fetch(a, None)["revision"] == a.revision
    assert len(list((tmp_path / "q6").iterdir())) == 6
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **kw: pytest.fail("unexpected download"))
    with pytest.raises(FileExistsError):
        inkling.fetch(a, None)
    a.manifest = "bad"
    with pytest.raises(ValueError):
        inkling.fetch(a, None)


@pytest.mark.parametrize("head", ["serial", "default", "empirical"])
def test_consumer_dispatch(monkeypatch, head):
    tok = SimpleNamespace(decode=lambda xs, **kw: "5" if xs == [23] else "wrong")
    monkeypatch.setattr(inkling, "tokenize", lambda *args: [5])

    def stream(model, *args, **kw):
        assert (len(args) == 1) == (head == "serial")
        assert kw["temp"] == 0.6 and kw["seed"] == 41
        if head != "serial":
            assert kw["sampling_shortlist"] == head and kw["tree"] == "linear"
        tokens = [200001, 200008, 9, 200010, 200001, 200004, 23, 200010, 200001, 200004, 24]
        kw["stats_out"].update(
            prompt_tokens=1,
            prompt_cached_tokens=0,
            generated_tokens=len(tokens),
            mode="serial" if head == "serial" else "dspark_adaptive_sample",
            sampling_shortlist=head,
            rounds=1,
        )
        yield tokens

    monkeypatch.setattr(inkling, "stream_dspark", stream)
    monkeypatch.setattr(inkling, "stream_serial", stream)
    text, info = inkling.generate(
        None, tok, SimpleNamespace(reset=lambda: None), "Test", 64, 41, head
    )
    assert text == "5" and info["finished"]


def test_stock_package():
    pkg = package_info("stock")
    assert pkg["weight_sha256"] is None
    assert pkg["total_bytes"] == LOCK["base"]["total"] + LOCK["dspark"]["total"]
