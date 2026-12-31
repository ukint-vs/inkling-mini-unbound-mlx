"""Run the installed oMLX server with a private, single-model engine pool."""

import asyncio
import json
import os
import secrets
from pathlib import Path

import omlx

if omlx.__version__ != '0.6.2':
    raise SystemExit('This local engine requires oMLX.app 0.6.2; check the engine interface before upgrading.')

import uvicorn
from fastapi import HTTPException
from omlx import engine_pool, server
from omlx.engine.base import BaseEngine, GenerationOutput
from omlx.model_discovery import DiscoveredModel
from omlx.settings import init_settings
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
PROFILE = ROOT / 'work/omlx'
MODEL = 'Inkling-2-Mini-Unbound-v3.1-Prime-Q6'
ENTRY = PROFILE / 'models' / MODEL
HEAD = os.environ['INKLING_HEAD']
CONTEXT = 65536


def discover(directory):
    # Keep oMLX model management away from the real adapter and shared HF snapshots.
    if directory != ENTRY.parent:
        raise ValueError('Use the dedicated Inkling model directory')
    inputs = json.loads((ROOT / 'lab/inputs.json').read_text())
    size = inputs['base']['total']
    if HEAD == 'default':
        size += inputs['dspark']['total']
    size += sum(p.stat().st_size for p in (ROOT / 'work/q6').iterdir())
    return {MODEL: DiscoveredModel(MODEL, str(ENTRY), 'llm', 'batched', size,
                                  config_model_type='inkling2_loop', model_context_length=CONTEXT)}


async def receive(process):
    line = await process.stdout.readline()
    if not line:
        raise RuntimeError('Inkling worker exited; check the server terminal')
    event = json.loads(line)
    if 'error' in event:
        raise RuntimeError(event['error'])
    return event


class InklingEngine(BaseEngine):
    model_type = 'inkling2_loop'
    model_name = str(ENTRY)
    tokenizer = None

    def __init__(self, model_name, **kwargs):
        if model_name != self.model_name:
            raise ValueError('This profile only serves Inkling Prime Q6')
        self.lock = asyncio.Lock()
        self.process = None
        self.stopped = False

    async def _load(self):
        if self.stopped:
            raise RuntimeError('Inkling has been unloaded')
        if self.process is not None and self.process.returncode is None:
            return self.process
        env = dict(os.environ, PYTHONPATH=f'{ROOT}/work/runtime:{ROOT}/lab',
                   LAMQ_GLOBAL_KV='fp16', LAMQ_SHARED_LOOP_KV='0')
        process = await asyncio.create_subprocess_exec(
            ROOT / '.venv/bin/python', Path(__file__).with_name('worker.py'),
            cwd=ROOT, env=env, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        )
        self.process = process
        try:
            if self.stopped or not (await receive(process)).get('ready'):
                raise RuntimeError('Inkling startup interrupted')
            if self.tokenizer is None:
                base = json.loads((ROOT / 'work/base.json').read_text())['path']
                self.tokenizer = await asyncio.to_thread(
                    AutoTokenizer.from_pretrained, base, local_files_only=True, trust_remote_code=False,
                )
            return process
        except BaseException:
            await self._close(process)
            raise

    async def start(self):
        await self._load()

    async def _close(self, process):
        process.stdin.close()
        try:
            await asyncio.wait_for(process.wait(), timeout=3)
        except TimeoutError:
            process.kill()
            await process.wait()
        if self.process is process:
            self.process = None

    async def stop(self):
        self.stopped = True
        if self.process is not None:
            await self._close(self.process)

    def has_active_requests(self):
        return self.lock.locked()

    def get_stats(self):
        return {'model_name': MODEL, 'active_requests': int(self.has_active_requests())}

    def get_cache_stats(self):
        return None

    def _apply_chat_template(self, messages, tools=None, chat_template_kwargs=None, is_partial=False):
        if tools or is_partial or any(m['role'] not in ('system', 'user', 'assistant') for m in messages):
            raise ValueError('Inkling supports complete text messages only, without tools')
        options = chat_template_kwargs or {}
        effort = 'none' if options.get('enable_thinking') is False else options.get('reasoning_effort', 'low')
        prompt = self.tokenizer.apply_chat_template(
            messages, reasoning_effort=effort, add_generation_prompt=True, tokenize=False,
        )
        if effort == 'none':
            prompt += '<|message_model|><|content_text|>'
        return prompt

    def count_chat_tokens(self, messages, tools=None, **kwargs):
        prompt = self._apply_chat_template(messages, tools, **kwargs)
        return len(self.tokenizer.encode(prompt, add_special_tokens=False))

    async def preflight_chat(self, messages, **kwargs):
        if not 1 <= kwargs['max_tokens'] <= 8192:
            raise HTTPException(400, 'Inkling max_tokens must be between 1 and 8192')
        if (kwargs.get('stop') or kwargs.get('min_p') or kwargs.get('presence_penalty')
                or kwargs.get('frequency_penalty') or kwargs.get('xtc_probability')
                or kwargs.get('repetition_penalty', 1) != 1 or kwargs.get('compiled_grammar')):
            raise HTTPException(400, 'Inkling supports temperature, top_p, top_k and seed, not custom stops, penalties or grammar')

    def stream_chat(self, messages, tools=None, chat_template_kwargs=None, is_partial=False, **kwargs):
        prompt = self._apply_chat_template(messages, tools, chat_template_kwargs, is_partial)
        return self.stream_generate(prompt, **kwargs)

    async def stream_generate(self, prompt, max_tokens=1024, temperature=0.6, top_p=1.0, top_k=0,
                              seed=41, thinking_budget=None, **kwargs):
        ids = self.tokenizer.encode(prompt, add_special_tokens=False) if isinstance(prompt, str) else prompt
        if not ids or len(ids) > CONTEXT or not 1 <= max_tokens <= 8192:
            raise ValueError('Invalid Inkling prompt or generation length')
        params = dict(prompt_ids=ids, direct=ids[-2:] == [200001, 200004], max_tokens=max_tokens,
                      temp=temperature, top_p=top_p, top_k=top_k, seed=seed, max_thinking_tokens=thinking_budget)
        async with self.lock:
            process = await self._load()
            finished = False
            text = ''
            try:
                process.stdin.write(json.dumps(params).encode() + b'\n')
                await process.stdin.drain()
                while True:
                    event = await receive(process)
                    delta = event.get('delta', '')
                    text += delta
                    finished = 'finish' in event
                    # The worker has drained this request and can safely be reused.
                    if finished and not text.strip():
                        if event['finish'] == 'length':
                            raise HTTPException(422, 'No visible answer before the token limit. Increase max_tokens (up to 8192) or reduce reasoning.')
                        raise HTTPException(422, 'Inkling ended without a visible answer. Check the chat template and retry.')
                    yield GenerationOutput(text=text, new_text=delta, prompt_tokens=len(ids),
                                           completion_tokens=event.get('tokens', 0), finished=finished,
                                           finish_reason=event.get('finish'))
                    if finished:
                        return
            finally:
                # Never let the next request consume the tail of a cancelled stream.
                if not finished:
                    await self._close(process)

    async def generate(self, prompt, **kwargs):
        async for output in self.stream_generate(prompt, **kwargs):
            pass
        return output

    async def chat(self, messages, **kwargs):
        async for output in self.stream_chat(messages, **kwargs):
            pass
        return output


if __name__ == '__main__':
    ENTRY.mkdir(parents=True, exist_ok=True)
    # The pool rechecks config.json on disk before admitting a discovered model.
    config = ENTRY / 'config.json'
    if not config.exists():
        config.write_text(json.dumps(dict(model_type=InklingEngine.model_type, max_position_embeddings=CONTEXT)))
    settings = init_settings(PROFILE)
    settings.server.host = '127.0.0.1'
    settings.server.port = int(os.environ['INKLING_PORT'])
    if not 1024 <= settings.server.port <= 65535:
        raise SystemExit('Use a port between 1024 and 65535.')
    origin = f'http://127.0.0.1:{settings.server.port}'
    settings.server.cors_origins = [origin]
    settings.model.model_dirs = [str(ENTRY.parent)]
    settings.huggingface.hf_cache_enabled = False
    if not (PROFILE / 'settings.json').exists():
        settings.sampling.temperature = 0.6
        settings.sampling.top_p = 1.0
        settings.sampling.max_tokens = 1024
        settings.auth.api_key = secrets.token_urlsafe(32)
        settings.save()
    if not settings.auth.api_key or settings.auth.skip_api_key_verification:
        raise SystemExit('Enable authentication in the dedicated oMLX profile before serving.')

    # 0.6.2 has no external-engine registry. Scope both hooks to this process.
    engine_pool.discover_models = discover
    engine_pool.BatchedEngine = InklingEngine
    server.init_server(str(ENTRY.parent), api_key=settings.auth.api_key, global_settings=settings)
    mode = 'serial' if HEAD == 'serial' else 'DSpark'
    print(f'Inkling ({mode}): {origin}/admin/chat  |  Copy login key: bash inkling.sh omlx key')
    uvicorn.run(server.app, host=settings.server.host, port=settings.server.port, access_log=False)
