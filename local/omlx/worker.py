"""Resident, single-request Inkling runtime. Only final text crosses stdout."""

import fcntl
import json
import os
import select
import sys
from contextlib import closing, redirect_stdout
from pathlib import Path

from tokenizers.decoders import DecodeStream

WORK = Path('work')
WEIGHT = '6102039297ad89184f6577122b30263792846a6e4cf7d18763e4b0317da784ca'


def send(**event):
    print(json.dumps(event), file=sys.__stdout__, flush=True)


def answer(tokenizer, chunks, direct):
    from runtime_mlx.inkling.generate import TOK_MSG_MODEL, TOK_CONTENT_TEXT, TOK_END_MSG
    from native import ENDS

    decoder = DecodeStream()
    previous = None
    visible = direct
    ended = False
    for chunk in chunks:
        # EOF also covers a server crash during hidden reasoning.
        if select.select([sys.stdin], [], [], 0)[0]:
            return
        for token in chunk:
            token = int(token)
            if ended:
                continue
            if not visible:
                visible = previous == TOK_MSG_MODEL and token == TOK_CONTENT_TEXT
                previous = token
            elif token in ENDS or token == TOK_END_MSG:
                ended = True
            elif token >= 199999:
                raise ValueError('Unexpected control token in Inkling answer')
            else:
                text = decoder.step(tokenizer, token)
                if text:
                    send(delta=text)
    return 'stop' if ended else 'length'


def run():
    import mlx.core as mx
    import q6
    from fetch import locate, verify
    from native import Native, ENDS
    from runtime_mlx.inkling.generate import stream_dspark, stream_serial, TOK_END_MSG

    engine = Native(WORK)
    info = q6.attach(engine.model, WORK)
    if info['weight_sha256'] != WEIGHT:
        raise ValueError('Unexpected Prime Q6 weights')
    head = os.environ['INKLING_HEAD']
    drafter = None
    if head == 'default':
        from runtime_mlx.inkling.drafter import DSparkDrafterMLX

        source = locate(WORK, 'dspark')
        verify(source, 'dspark')
        drafter = DSparkDrafterMLX(source / 'mtp_4bit.safetensors', locate(WORK, 'base') / 'config.json')
    elif head != 'serial':
        raise ValueError('Expected default or serial chat')
    print(f"Inkling: verified Prime Q6 {WEIGHT}, head={head}")
    send(ready=True)
    for line in sys.stdin:
        params = json.loads(line)
        direct = params.pop('direct')
        stats = {}
        params.update(eos_ids=ENDS | {TOK_END_MSG} if direct else ENDS, prefill_chunk=2048, stats_out=stats)
        if drafter is None:
            stream = stream_serial(engine.model, **params)
        else:
            drafter.reset()
            stream = stream_dspark(engine.model, drafter, tree='linear', adaptive=True,
                                   ngram=False, sampling_shortlist='default', **params)
        with closing(stream) as chunks:
            finish = answer(engine.t.backend_tokenizer, chunks, direct)
        mx.synchronize()
        if not finish:
            return
        print(f"Inkling: {stats['mode']}, {stats['generated_tokens']} generated tokens")
        send(finish=finish, tokens=stats['generated_tokens'])


if __name__ == '__main__':
    with (WORK / 'project.lock').open('a') as lock, redirect_stdout(sys.stderr):
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            send(error='Inkling is in use by another project runner')
            sys.exit(1)
        run()
