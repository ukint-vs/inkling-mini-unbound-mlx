"""Single-session local inference. Only final answer text and timing counters leave the engine."""

import ctypes
import http.client
import json
import os
import platform
import re
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import psutil
from fetch import LOCK, locate, sha, verify
from long_tasks import CONTROLS

LLAMA_REV = "19bc41dbb41e858eebc269b49ccdec1f0d28880c"
LLAMA = Path("work/llama-build/bin/llama-server")
TEMP = 0.6
WORK = Path("work")


def sample_fn(pid):
    # rusage_info_v2 has a 16-byte uuid followed by eight uint64 fields up to ri_phys_footprint.
    if platform.system() != "Darwin":
        return lambda: None
    try:
        read = ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage
        read.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        read.restype = ctypes.c_int
    except (AttributeError, OSError):
        return lambda: None
    buf = (ctypes.c_uint64 * 128)()

    def take():
        return (int(buf[9]) or None) if read(pid, 2, ctypes.byref(buf)) == 0 else None

    return take


class Monitor:
    def __init__(self, pid):
        self.p = psutil.Process(pid)
        self.physical = sample_fn(pid)
        self.event = threading.Event()
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.samples = 0
        self.rss = self.foot = 0
        self.error = None

    def sample(self):
        self.rss = max(self.rss, self.p.memory_info().rss)
        self.foot = max(self.foot, self.physical() or 0)
        self.samples += 1

    def loop(self):
        try:
            while not self.event.wait(0.1):
                self.sample()
        except Exception as e:
            self.error = e

    def __enter__(self):
        self.swap = psutil.swap_memory().used
        self.sample()
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.event.set()
        self.thread.join()
        if not exc[0]:
            if self.error:
                raise self.error
            self.sample()
            self.measured = dict(
                peak_rss_bytes=self.rss,
                peak_footprint_bytes=self.foot or None,
                swap_before_bytes=self.swap,
                swap_after_bytes=psutil.swap_memory().used,
                samples=self.samples,
            )


def verify_mlx(st, draft, n, count):
    if st["mode"] != ("dspark_adaptive_sample" if draft else "serial"):
        raise ValueError("unexpected inference mode")
    if (
        st["prompt_tokens"] != n
        or st["prompt_cached_tokens"] != 0
        or st["generated_tokens"] != count
    ):
        raise ValueError("MLX token or cache count mismatch")
    if (st["temp"], st["top_k"], st["top_p"]) != (TEMP, 0, 1.0):
        raise ValueError("sampler drift")
    if draft and (
        st["eff_margin"] or st["ngram_rounds"] or (count > 1 and st["rounds"] <= 0)
    ):
        raise ValueError("DSpark draft verification missing or different algorithm")
    return dict(
        engine=st["mode"],
        cache_tokens=0,
        model_prefill_s=st["prompt_s"],
        draft_prefill_s=st.get("drafter_prompt_s", 0.0),
        decode_s=st["rounds_s"],
        engine_tps=st["decode_tok_s"],
        draft_checks=st.get("rounds", 0),
        tokens_per_check=st.get("tokens_per_check"),
        serial_steps=st.get("serial_steps", 0),
    )


def verify_llama(resp, n, seed):
    t = resp["timings"]
    ids = resp["tokens"]
    if (
        resp["truncated"]
        or resp["tokens_evaluated"] != n
        or t["prompt_n"] != n
        or t["cache_n"] != 0
    ):
        raise ValueError("Q4 prompt truncated, cached or changed")
    if not ids or len(ids) != resp["tokens_predicted"] or len(ids) != t["predicted_n"]:
        raise ValueError("Q4 token counts disagree")
    s = resp["generation_settings"]
    if (
        abs(s["temperature"] - TEMP) > 0.0001
        or s["seed"] != seed
        or s.get("samplers") != ["temperature"]
    ):
        raise ValueError("unexpected llama.cpp sampling parameters")
    return ids, dict(
        engine="llama.cpp",
        cache_tokens=0,
        model_prefill_s=t["prompt_ms"] / 1000,
        draft_prefill_s=0.0,
        decode_s=t["predicted_ms"] / 1000,
        engine_tps=t.get("predicted_per_second"),
        draft_checks=0,
        tokens_per_check=None,
        serial_steps=0,
        stop_type=resp["stop_type"],
        peak_mlx_bytes=None,
    )


def package_info(mode):
    import compact
    import q6

    k = mode.split("-")[0]
    if k == "official":
        return dict(
            model_bytes=LOCK["official"]["total"],
            weight_sha256=next(iter(LOCK["official"]["files"].values()))["sha256"],
            dspark_bytes=0,
            total_bytes=LOCK["official"]["total"],
            server_sha256=sha(LLAMA),
        )
    base = LOCK["base"]["total"]
    if k == "stock":
        extra, h = 0, None
    elif k == "v21":
        a = LOCK["source"]["files"]
        extra = sum(b["size"] for name, b in a.items() if name.startswith("lora_v2.1/"))
        h = a["lora_v2.1/peft-r64/adapter_model.safetensors"]["sha256"]
    elif k == "q8":
        p = compact.audit(WORK / "candidate")
        extra, h = p["adapter_and_docs"], p["sha256"]
    elif k == "q6":
        p = q6.read(WORK / "q6", locate(WORK, "base"))[1]
        extra, h = p["adapter_bytes"], p["weight_sha256"]
    else:
        raise ValueError(mode)
    ds = 0 if mode in CONTROLS else LOCK["dspark"]["total"]
    return dict(
        model_bytes=base + extra,
        weight_sha256=h,
        dspark_bytes=ds,
        total_bytes=base + extra + ds,
    )


class Metal:
    def __init__(self, mode):
        import q6
        from native import Native
        from runtime_mlx.inkling.drafter import DSparkDrafterMLX

        self.pid = os.getpid()
        self.eng = Native()
        cfg = self.eng.model.inner.cfg
        if cfg.global_kv_mode != "fp16" or cfg.global_kv_plan or cfg.shared_loop_kv:
            raise ValueError("unexpected MLX cache configuration")
        k = mode.split("-")[0]
        if k == "q6":
            q6.attach(self.eng.model, WORK)
            self.eng.variant = k
        else:
            self.eng.set({"q8": "compact", "v21": "v21", "stock": "stock"}[k])
        self.drafter = None
        if mode not in CONTROLS:
            p = locate(WORK, "dspark")
            verify(p, "dspark")
            self.drafter = DSparkDrafterMLX(
                p / "mtp_4bit.safetensors",
                locate(WORK, "base") / "config.json",
                bits=4,
                group_size=64,
            )

    def before(self):
        import mlx.core as mx

        if self.drafter is not None:
            self.drafter.reset()
        mx.synchronize()
        mx.clear_cache()
        mx.reset_peak_memory()

    def run(self, ids, cap, seed):
        import mlx.core as mx
        from native import ENDS
        from runtime_mlx.inkling.generate import stream_dspark, stream_serial

        stats = {}
        kw = dict(
            max_tokens=cap,
            temp=TEMP,
            top_p=1.0,
            top_k=0,
            seed=seed,
            eos_ids=ENDS,
            max_thinking_tokens=None,
            prefill_chunk=2048,
            prompt_cache=None,
            stats_out=stats,
        )
        draft = self.drafter is not None
        option = getattr(self, "sampling_shortlist", None)
        if option is not None:
            kw["sampling_shortlist"] = option
        stream = (
            stream_dspark(
                self.eng.model,
                self.drafter,
                ids,
                tree="linear",
                adaptive=True,
                ngram=False,
                **kw,
            )
            if draft
            else stream_serial(self.eng.model, ids, **kw)
        )
        out = [int(x) for part in stream for x in part]
        mx.synchronize()
        result = dict(
            verify_mlx(stats, draft, len(ids), len(out)),
            peak_mlx_bytes=int(mx.get_peak_memory()),
        )
        if option is not None:
            if stats.get("sampling_shortlist") != option:
                raise ValueError("sampler switch ignored by runtime")
            result.update(
                sampling_shortlist=option,
                sampling_rows=stats["sampling_shortlist_rows"],
            )
        return out, result

    def close(self):
        pass


class Official:
    def __init__(self, n, tok):
        root = locate(WORK, "official")
        verify(root, "official")
        path = root / next(iter(LOCK["official"]["files"]))
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.log = tempfile.TemporaryFile()
        cmd = [
            str(LLAMA),
            "-m",
            str(path),
            "--alias",
            "nokeep-q4",
            # This llama.cpp revision reports the GPU layer count at trace level.
            "--log-verbosity",
            "4",
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "-np",
            "1",
            "-c",
            str(n + 2048),
            "-ngl",
            "99",
            "-fa",
            "on",
            "--fit",
            "off",
            "--cache-type-k",
            "f16",
            "--cache-type-v",
            "f16",
            "--jinja",
            "--no-context-shift",
            "--cache-ram",
            "0",
            "--no-ui",
            "-b",
            "2048",
            "-ub",
            "512",
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdout=self.log,
            stderr=subprocess.STDOUT,
            env={k: v for k, v in os.environ.items() if not k.startswith("LLAMA_ARG_")},
        )
        self.pid = self.proc.pid
        try:
            deadline = time.monotonic() + 1800
            while self.proc.poll() is None and time.monotonic() < deadline:
                try:
                    if self.rpc("/health", timeout=4).get("status") == "ok":
                        break
                except (OSError, http.client.HTTPException, ValueError):
                    pass
                time.sleep(1)
            else:
                raise RuntimeError("Q4 startup failed or timed out")
            if self.proc.poll() is not None:
                raise RuntimeError("lost Q4 process")
            log = self.log_text()
            match = re.search(r"offloaded (\d+)/(\d+) layers to GPU", log)
            if (
                not match
                or int(match[1]) <= 0
                or match[1] != match[2]
                or "metal" not in log.lower()
            ):
                raise RuntimeError("full Metal offload unconfirmed")
            self.offload = match[0]
            # A tokenizer mismatch can leave all visible answers empty even with the correct length.
            for control in (
                199999,
                200000,
                200001,
                200002,
                200004,
                200006,
                200008,
                200010,
            ):
                symbol = tok.convert_ids_to_tokens(control)
                remote = self.rpc(
                    "/tokenize",
                    dict(content=symbol, add_special=False, parse_special=True),
                )["tokens"]
                if remote != [control]:
                    raise RuntimeError("Q4 special token differs " + symbol)
            for sample in [
                "Which box was shipped? 145, 98.",
                "Перечитай текст и ответь одним словом.",
            ]:
                remote = self.rpc(
                    "/tokenize",
                    dict(content=sample, add_special=False, parse_special=False),
                )["tokens"]
                if remote != tok.encode(sample, add_special_tokens=False):
                    raise RuntimeError("Q4 tokenizer differs")
        except BaseException:
            print(self.log_text()[-3000:])
            self.close()
            raise

    def log_text(self):
        return os.pread(
            self.log.fileno(), min(os.fstat(self.log.fileno()).st_size, 4_000_000), 0
        ).decode(errors="replace")

    def rpc(self, url, body=None, timeout=7200):
        sock = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            sock.request(
                "GET" if body is None else "POST",
                url,
                None if body is None else json.dumps(body),
                {"Content-Type": "application/json"},
            )
            res = sock.getresponse()
            if res.status != 200:
                raise ValueError(f"{url} HTTP {res.status}")
            return json.loads(res.read())
        finally:
            sock.close()

    def before(self):
        if self.proc.poll() is not None:
            raise RuntimeError("Q4 server exited")

    def run(self, ids, cap, seed):
        resp = self.rpc(
            "/completion",
            dict(
                prompt=ids,
                n_predict=cap,
                seed=seed,
                temperature=TEMP,
                min_p=0,
                top_k=0,
                top_p=1.0,
                repeat_penalty=1.0,
                samplers=["temperature"],
                stream=False,
                cache_prompt=False,
                return_tokens=True,
            ),
        )
        return verify_llama(resp, len(ids), seed)

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.log.close()


def request(engine, tok, ids, cap, seed):
    from native import visible

    engine.before()
    with Monitor(engine.pid) as mon:
        started = time.perf_counter()
        out, info = engine.run(ids, cap, seed)
        elapsed = time.perf_counter() - started
    if not 0 < len(out) <= cap:
        raise ValueError("unexpected output length")
    answer, finished = visible(tok, out, False)
    pre = info["model_prefill_s"] + info["draft_prefill_s"]
    return dict(
        info,
        **mon.measured,
        elapsed_s=elapsed,
        prompt_tokens=len(ids),
        generated_tokens=len(out),
        answer=answer,
        finished=finished,
        hit_budget=len(out) == cap and not finished,
        prefill_s=pre,
        prefill_tps=len(ids) / pre if pre else None,
        decode_tps=(len(out) - 1) / info["decode_s"]
        if info["decode_s"] and len(out) > 1
        else None,
    )
