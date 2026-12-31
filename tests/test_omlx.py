"""Exercise the worker and its consumer without the app, model files or generation."""

import asyncio
import io
import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock

import fetch
import native
import pytest
import q6
from runtime_mlx.inkling import drafter, generate
from tokenizers import Tokenizer, decoders, models

from local.omlx import worker


@pytest.fixture
def chat(monkeypatch):
    # Only the app supplies these imports. Use the real bridge and JSON protocol.
    monkeypatch.setenv('INKLING_HEAD', 'default')
    for name, module in {
        'omlx': NS(__version__='0.6.2', engine_pool=None, server=None),
        'omlx.engine.base': NS(BaseEngine=object, GenerationOutput=NS),
        'omlx.model_discovery': NS(DiscoveredModel=None),
        'omlx.settings': NS(init_settings=None), 'uvicorn': NS(),
        'fastapi': NS(HTTPException=ValueError),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    cls = runpy.run_path(str(Path(worker.__file__).with_name('serve.py')))['InklingEngine']
    engine = cls(cls.model_name)
    events = []

    async def read():
        return events.pop(0)

    engine.process = NS(returncode=None, stdout=NS(readline=read), wait=AsyncMock(),
                        stdin=NS(write=Mock(), drain=AsyncMock(), close=Mock()))
    monkeypatch.setattr(worker, 'send', lambda **e: events.append(json.dumps(e).encode() + b'\n'))
    monkeypatch.setattr(worker, 'select', NS(select=lambda *args: ([], [], [])))
    tokenizer = Tokenizer(models.WordLevel({'hidden': 0, ' ': 1, '<0xC3>': 2, '<0xA9>': 3}))
    tokenizer.decoder = decoders.ByteFallback()
    return engine, tokenizer


def test_empty_then_partial(chat):
    engine, tok = chat
    process = engine.process
    for tokens, message in [([0], 'max_tokens'), ([200001, 200004, 200010], 'template'),
                            ([200001, 200004, 1, 200010], 'template')]:
        worker.send(finish=worker.answer(tok, [tokens], False), tokens=len(tokens))
        with pytest.raises(ValueError, match=message):
            asyncio.run(engine.generate([42]))
        assert engine.process is process
    worker.send(finish=worker.answer(tok, [[2], [3]], True), tokens=2)
    output = asyncio.run(engine.generate([200001, 200004]))
    assert output.text == 'é' and output.finish_reason == 'length' and output.finished


@pytest.mark.parametrize('head', ['serial', 'default'])
def test_worker_stream(chat, monkeypatch, head):
    engine, tok = chat
    monkeypatch.setenv('INKLING_HEAD', head)
    monkeypatch.setattr(native, 'Native', lambda work: NS(model=None, t=NS(backend_tokenizer=tok)))
    monkeypatch.setattr(q6, 'attach', lambda *args: {'weight_sha256': worker.WEIGHT})
    monkeypatch.setattr(fetch, 'locate', lambda work, key: Path(key))
    monkeypatch.setattr(fetch, 'verify', lambda *args: None)
    draft = Mock()
    monkeypatch.setattr(drafter, 'DSparkDrafterMLX', draft)
    monkeypatch.setattr(sys, 'stdin', io.StringIO('{"direct":false,"prompt_ids":[42]}\n'))

    def stream(model, *args, **params):
        assert args == (() if head == 'serial' else (draft.return_value,))
        assert params['prompt_ids'] == [42] and params['eos_ids'] == native.ENDS
        yield [0, 200001]
        yield [200004, 2]
        yield [3, 200010, 0]
        params['stats_out'].update(mode=head, generated_tokens=7)

    monkeypatch.setattr(generate, 'stream_dspark', stream)
    monkeypatch.setattr(generate, 'stream_serial', stream)
    worker.run()
    assert json.loads(asyncio.run(engine.process.stdout.readline())) == {'ready': True}
    assert draft.call_count == draft.return_value.reset.call_count == int(head == 'default')
    output = asyncio.run(engine.generate([42]))
    assert (output.text, output.finish_reason, output.completion_tokens) == ('é', 'stop', 7)


def test_interrupted_stream_discards_worker(chat):
    engine, tok = chat
    process = engine.process
    worker.send(delta='partial')

    async def cancel():
        stream = engine.stream_generate([42])
        assert (await anext(stream)).new_text == 'partial'
        await stream.aclose()

    asyncio.run(cancel())
    assert engine.process is None and not engine.has_active_requests()
    process.stdin.close.assert_called_once()
    with pytest.raises(ValueError, match='control token'):
        worker.answer(tok, [[200008]], True)
