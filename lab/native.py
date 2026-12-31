"""Single-stream, resident Apple Silicon runner. Does not start any servers."""

import gc
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path

import mlx.core as mx
from compact import attach, audit, raw_paths
from fetch import LOCK, locate, verify
from runtime_mlx.inkling.generate import stream_serial
from runtime_mlx.inkling.model import (
    _ATTN_PROJECTIONS,
    Inkling2LoopPackedMLX,
    Inkling2MLXModel,
)
from runtime_mlx.lora import attach_adapter, detach_adapters
from runtime_mlx.lora_io import AdapterSpec
from transformers import AutoTokenizer

VARIANTS = ("stock", "v21", "fp32", "halfattn", "q8", "compact", "zero")
ENDS = {199999, 200006}


def tokenize(t, q, effort):
    text = t.apply_chat_template(
        [dict(role="user", content=q)], reasoning_effort=effort, tokenize=False, add_generation_prompt=True
    )
    if effort == "none":
        text += "<|message_model|><|content_text|>"
    return t.encode(text, add_special_tokens=False)


def visible(t, tokens, direct):
    if not direct:
        starts = [i for i, x in enumerate(tokens) if x == 200004 and i and tokens[i - 1] == 200001]
        if not starts:
            return "", False
        tokens = tokens[starts[-1] + 1 :]
    end = next((i for i, x in enumerate(tokens) if x in ENDS or x == 200010), None)
    if any(x >= 199999 for x in tokens[:end]):
        return "", False
    return t.decode(tokens[:end], skip_special_tokens=False).strip(), end is not None


def env():
    info = mx.device_info()
    return dict(
        chip=info.get("device_name"),
        memory=info.get("memory_size"),
        system=platform.mac_ver()[0],
        mlx=version("mlx"),
        python=platform.python_version(),
        base=LOCK["base"]["revision"],
    )


class Native:
    def __init__(self, work=Path("work"), candidate=None):
        if not mx.metal.is_available():
            raise RuntimeError("Use a native Apple Silicon Python with Metal.")
        self.work = Path(work)
        self.folder = Path(candidate) if candidate else self.work / "candidate"
        base = locate(self.work, "base")
        verify(base, "base")
        self.t = AutoTokenizer.from_pretrained(str(base), local_files_only=True, trust_remote_code=False)
        self.model = Inkling2MLXModel(Inkling2LoopPackedMLX(base))
        if not self.model.inner._fast:
            raise RuntimeError("expected fast Metal path")
        self.verified = False
        self.variant = None

    def set(self, mode):
        if mode not in VARIANTS:
            raise ValueError(mode)
        mx.synchronize()
        detach_adapters(self.model)
        gc.collect()
        mx.clear_cache()
        self.variant = mode
        if mode == "stock":
            return
        if mode == "compact":
            attach(self.model, self.folder)
            return
        source = locate(self.work, "source")
        if not self.verified:
            verify(source, "source")
            self.verified = True
        paths = raw_paths(source)
        if mode == "v21":
            paths = paths[:1]
        if mode == "zero":
            paths = [AdapterSpec(str(p), scale=0.0) for p in paths]
        stats = attach_adapter(self.model, paths, quantize_q8=mode == "q8")
        if stats.get("unmatched_matrices") or (mode != "v21" and stats["expert_matrices"] != 72):
            raise ValueError(stats)
        if mode == "halfattn":
            for layer in self.model.layers:
                for attr in _ATTN_PROJECTIONS:
                    layer.user_loras[attr] = [
                        (a.astype(mx.float16), b.astype(mx.float16), s) for a, b, s in layer.user_loras[attr]
                    ]
        gc.collect()
        mx.clear_cache()

    def describe(self):
        return dict(
            env(),
            mode=self.variant,
            adapter_sha256=audit(self.folder)["sha256"] if self.variant == "compact" else None,
        )

    def respond(self, prompt, effort, budget, seed):
        direct = effort == "none"
        mx.synchronize()
        mx.reset_peak_memory()
        start = time.perf_counter()
        ids = tokenize(self.t, prompt, effort)
        stats = {}
        out = [
            int(x)
            for part in stream_serial(
                self.model,
                ids,
                max_tokens=budget,
                temp=0.0 if direct else 0.6,
                top_p=1.0,
                top_k=0,
                max_thinking_tokens=None,
                eos_ids=ENDS | {200010} if direct else ENDS,
                stats_out=stats,
                seed=seed,
            )
            for x in part
        ]
        mx.synchronize()
        answer, end = visible(self.t, out, direct)
        return dict(
            answer=answer,
            finished=end,
            elapsed_s=time.perf_counter() - start,
            prompt_tokens=len(ids),
            generated_tokens=len(out),
            decode_tps=stats["decode_tok_s"],
            first_token_s=stats["prompt_s"],
            peak_mlx_gb=stats["peak_gb"],
            hit_budget=len(out) >= budget and not end,
        )

    def bench(self, n, steps):
        basis = self.t.encode(
            "On Tuesday the ferry left port carrying six crates of apples and three crates of pears.\n",
            add_special_tokens=False,
        )
        ids = (basis * (n // len(basis) + 1))[:n]
        mx.synchronize()
        mx.reset_peak_memory()
        stats = {}
        count = sum(
            len(part)
            for part in stream_serial(
                self.model,
                ids,
                max_tokens=steps + 1,
                eos_ids=set(),
                temp=0.0,
                stats_out=stats,
                prompt_cache=None,
            )
        )
        mx.synchronize()
        if count != steps + 1 or stats["prompt_cached_tokens"] != 0:
            raise RuntimeError(stats)
        return dict(stats, peak_mlx_bytes=mx.get_peak_memory(), prefill_tps=n / max(stats["prompt_s"], 1e-9))


def write_line(f, obj):
    print(json.dumps(obj, ensure_ascii=False, allow_nan=False), file=f, flush=True)
