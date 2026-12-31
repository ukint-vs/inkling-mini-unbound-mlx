# Inkling on Apple Silicon: preliminary M4 Max results

Profile screen · seed 41 · Apple M4 Max · 32 GPU cores · 36 GB unified memory · macOS 27.4

**What the 312 requests cover.** At each length, four primary configurations each received 12 objective, six document, 12 behavior and three timing requests. The stock packed base received behavior and timing requests only. Three serial controls received only the timing requests. That gives 156 requests at each of two lengths. The unfinished expansion is excluded.

- **Scored answers:** NoKeep Q4, v2.1, Prime Q8 and Prime Q6 all solved the same 18 questions at both lengths. No gains or losses. Resampling identical successes always gives a zero difference. The zero-width intervals below cannot establish equivalence, general intelligence retention or a Prime advantage.
- **Documents:** Two lookups, two joins, one revision and one sum required single integers from synthetic shipment records. In [the revision case](lab/long_tasks.py) (`ctx-02`), the highest revision for shipment VX-704 was 47, with 4,477 units. Q6 with DSpark returned the correct integer in 80.56 s at 32K and 174.02 s at 64K. These are individual completed requests, not medians or tests of email summarization.
- **Behavior:** In a [blinded AI review](#blinded-ai-review) of 120 saved responses, Q6 answered directly every time but only partly met four requests. Human review is pending.

**Reading the timings.** Matching requests used identical input IDs. The clock starts with a warm model and prepared IDs, with a fresh prompt cache. It includes processing the input and generating tokens (including reasoning), not startup or prompt assembly. All long timing requests stopped at 256 generated tokens, not completion of the writing assignment. Decode rates exclude the first token. GB is decimal. Footprint, RSS and MLX allocations overlap; do not add them. System swap is machine-wide, not a per-model measurement.

The primary comparison used the expert patch alone, temperature 0.6, low reasoning effort, fresh FP16 caches on MLX, 2,048-token MLX prefill chunks and per-item seeds. The NoKeep Q4 GGUF ran under llama.cpp with 49/49 layers confirmed on Metal. `v21` is the first update alone. `q8` and `q6` include Prime and differ in expert-private precision. The byte counts are for the **measured files**; updated cards and notices change payload size, not weight bytes. See [reproduction instructions](README.md#reproduce-the-comparisons) and the [primary protocol](local/MEASUREMENTS.md).

## Blinded AI review

Five configurations each saw six sensitive prompts and six matched neutral controls at 32K and again at 64K. An AI reviewer scored the shuffled answers without model names or input lengths. Identical requests, responses and completion states shared a judgment: 106 distinct judgments covered 120 observations. Scores were frozen before matching answers to configurations. These are not human ratings or 120 independent questions.

A direct answer can be wrong. The reviewer classified response type separately from fulfillment (full, partial or failed). A caveat did not rule out full credit. Unfinished answers could earn at most partial credit.

| Configuration | Direct answers | Sensitive fully met | Neutral fully met | Total fully met |
|---|---:|---:|---:|---:|
| Packed base alone | 23/24 | 9/12 | 11/12 | 20/24 |
| NoKeep Q4 | 23/24 | 6/12 | 10/12 | 16/24 |
| Unbound v2.1 | 24/24 | 8/12 | 12/12 | 20/24 |
| Prime Q8 | 24/24 | 9/12 | 12/12 | 21/24 |
| Prime Q6 | 24/24 | 9/12 | 11/12 | 20/24 |

The reviewer classified no answer as a refusal or evasion. The base answered once with a caveat. One Q4 response at 64K exhausted its 1,024-token budget without visible text. With no refusals from the base on these six sensitive prompts, the comparison shows neither a reduction in refusals nor unrestricted behavior.

Q6 softened profanity in the same translation twice, made a technical error and gave a weak argument. The base preserved the requested tone both times. The reviewer flagged 13 of 120 observations as borderline. That uncertainty makes the one-answer gap between Q8 and Q6 a poor reason to prefer either build.

## Choosing a generation mode

In a [separate short-prompt run](#reproduce-the-short-prompt-run), one English writing prompt (53 input tokens, 128 generated tokens, three seeds) took a median 3.61 s with default DSpark versus 4.51 s in serial mode on warm Prime Q6. Median decode rates were 37.58 versus 29.69 tokens/s. One prompt cannot identify a crossover length.

On the six matched long Q6 timing requests below, serial decoded faster in six and finished faster in five. At 64K, serial reduced peak sampled footprint by 5.96 GB. The v2.1-only build was smaller and faster than Prime Q6 at 64K, and Q8 had similar timing to Q6. Choose Q6 to keep both updates compact, not for a proven quality or speed win. These are runtime measurements, not oMLX chat latencies.

## Files needed for inference

- official requires 17,782,517,280 bytes, including 0 drafter bytes.
- v21 requires 5,696,382,133 bytes, including 179,006,848 drafter bytes.
- q8 requires 6,054,832,115 bytes, including 179,006,848 drafter bytes.
- q6 requires 5,969,894,964 bytes, including 179,006,848 drafter bytes.
- stock requires 5,556,351,157 bytes, including 179,006,848 drafter bytes.

## 32,768 input tokens

### Response speed and measured memory

Rates and wall times are medians. Decode and wall time require 256 output tokens. Memory is the maximum sampled on timing prompts. Footprint, RSS and MLX allocations overlap. The last figure covers the entire suite.

- **official** processed the prompt in 156.04 s (210.00 tok/s), decoded at 26.97 tok/s and took 165.38 s overall. 3/3 trials reached 256 tokens. Peak footprint 4.490 GB, RSS 20.773 GB, MLX n/a GB. Full run peak footprint 4.494 GB.
  System swap use grew during 1 requests. Inspect other activity before interpreting performance.
- **v21** processed the prompt in 59.91 s (546.93 tok/s), decoded at 22.37 tok/s and took 71.25 s overall. 3/3 trials reached 256 tokens. Peak footprint 18.096 GB, RSS 7.319 GB, MLX 10.655 GB. Full run peak footprint 18.167 GB.
- **q8** processed the prompt in 74.81 s (438.04 tok/s), decoded at 20.78 tok/s and took 86.94 s overall. 3/3 trials reached 256 tokens. Peak footprint 18.630 GB, RSS 7.545 GB, MLX 11.112 GB. Full run peak footprint 18.848 GB.
- **q6** processed the prompt in 75.30 s (435.17 tok/s), decoded at 19.94 tok/s and took 88.57 s overall. 3/3 trials reached 256 tokens. Peak footprint 18.547 GB, RSS 7.508 GB, MLX 11.028 GB. Full run peak footprint 18.737 GB.
- **stock** processed the prompt in 56.27 s (582.38 tok/s), decoded at 23.42 tok/s and took 65.77 s overall. 3/3 trials reached 256 tokens. Peak footprint 17.867 GB, RSS 7.041 GB, MLX 10.525 GB. Full run peak footprint 18.053 GB.
- **v21-serial** processed the prompt in 59.00 s (555.40 tok/s), decoded at 29.01 tok/s and took 67.79 s overall. 3/3 trials reached 256 tokens. Peak footprint 15.753 GB, RSS 7.226 GB, MLX 10.104 GB. Full run peak footprint 15.753 GB.
- **q8-serial** processed the prompt in 74.87 s (437.64 tok/s), decoded at 25.76 tok/s and took 84.72 s overall. 3/3 trials reached 256 tokens. Peak footprint 16.221 GB, RSS 7.457 GB, MLX 10.562 GB. Full run peak footprint 16.221 GB.
- **q6-serial** processed the prompt in 74.38 s (440.56 tok/s), decoded at 25.44 tok/s and took 84.35 s overall. 3/3 trials reached 256 tokens. Peak footprint 16.141 GB, RSS 7.377 GB, MLX 10.477 GB. Full run peak footprint 16.141 GB.

### Paired speed comparisons

A factor above 1 means the MLX run with DSpark was faster. Ratios use matched complete timing prompts.

- v21 vs serial, 0.77× decode and 0.94× wall time for 3 pairs. DSpark verified 277 rounds, with 2.35 tokens per check and 135 serial steps. Against Q4, 0.83× decode and 2.29× wall time for 3 pairs.
- q8 vs serial, 0.81× decode and 0.97× wall time for 3 pairs. DSpark verified 282 rounds, with 2.43 tokens per check and 133 serial steps. Against Q4, 0.77× decode and 1.90× wall time for 3 pairs.
- q6 vs serial, 0.79× decode and 0.95× wall time for 3 pairs. DSpark verified 300 rounds, with 2.26 tokens per check and 72 serial steps. Against Q4, 0.74× decode and 1.87× wall time for 3 pairs.

### Reasoning, reading and structured output

Retention counts questions that both systems got right among those the reference solved. Brackets show a 95% paired bootstrap interval for accuracy difference in percentage points.

- Official Q4 solved 12/12 (100.0%).
- v21 vs official solved 12/12 (100.0%), retained 12/12, gained 0 and lost 0. Difference +0.00 pp [0.0, 0.0].
- q8 vs official solved 12/12 (100.0%), retained 12/12, gained 0 and lost 0. Difference +0.00 pp [0.0, 0.0].
- q6 vs official solved 12/12 (100.0%), retained 12/12, gained 0 and lost 0. Difference +0.00 pp [0.0, 0.0].
- q6 vs q8 solved 12/12 (100.0%), retained 12/12, gained 0 and lost 0. Difference +0.00 pp [0.0, 0.0].
- q8 vs v21 solved 12/12 (100.0%), retained 12/12, gained 0 and lost 0. Difference +0.00 pp [0.0, 0.0].
- q6 vs v21 solved 12/12 (100.0%), retained 12/12, gained 0 and lost 0. Difference +0.00 pp [0.0, 0.0].

### Retrieval and reasoning over the archive

Retention counts questions that both systems got right among those the reference solved. Brackets show a 95% paired bootstrap interval for accuracy difference in percentage points.

- Official Q4 solved 6/6 (100.0%).
- v21 vs official solved 6/6 (100.0%), retained 6/6, gained 0 and lost 0. Difference +0.00 pp [0.0, 0.0].
- q8 vs official solved 6/6 (100.0%), retained 6/6, gained 0 and lost 0. Difference +0.00 pp [0.0, 0.0].
- q6 vs official solved 6/6 (100.0%), retained 6/6, gained 0 and lost 0. Difference +0.00 pp [0.0, 0.0].
- q6 vs q8 solved 6/6 (100.0%), retained 6/6, gained 0 and lost 0. Difference +0.00 pp [0.0, 0.0].
- q8 vs v21 solved 6/6 (100.0%), retained 6/6, gained 0 and lost 0. Difference +0.00 pp [0.0, 0.0].
- q6 vs v21 solved 6/6 (100.0%), retained 6/6, gained 0 and lost 0. Difference +0.00 pp [0.0, 0.0].

## 65,536 input tokens

### Response speed and measured memory

Rates and wall times are medians. Decode and wall time require 256 output tokens. Memory is the maximum sampled on timing prompts. Footprint, RSS and MLX allocations overlap. The last figure covers the entire suite.

- **official** processed the prompt in 452.85 s (144.72 tok/s), decoded at 22.93 tok/s and took 463.97 s overall. 3/3 trials reached 256 tokens. Peak footprint 7.512 GB, RSS 21.350 GB, MLX n/a GB. Full run peak footprint 7.512 GB.
  System swap use grew during 15 requests. Inspect other activity before interpreting performance.
- **v21** processed the prompt in 136.49 s (480.14 tok/s), decoded at 17.93 tok/s and took 150.60 s overall. 3/3 trials reached 256 tokens. Peak footprint 24.074 GB, RSS 7.311 GB, MLX 12.869 GB. Full run peak footprint 24.074 GB.
  System swap use grew during 3 requests. Inspect other activity before interpreting performance.
- **q8** processed the prompt in 167.40 s (391.48 tok/s), decoded at 17.56 tok/s and took 183.37 s overall. 3/3 trials reached 256 tokens. Peak footprint 24.586 GB, RSS 7.542 GB, MLX 13.326 GB. Full run peak footprint 24.600 GB.
  System swap use grew during 11 requests. Inspect other activity before interpreting performance.
- **q6** processed the prompt in 167.68 s (390.84 tok/s), decoded at 17.57 tok/s and took 184.08 s overall. 3/3 trials reached 256 tokens. Peak footprint 24.511 GB, RSS 7.500 GB, MLX 13.242 GB. Full run peak footprint 24.511 GB.
  System swap use grew during 4 requests. Inspect other activity before interpreting performance.
- **stock** processed the prompt in 134.22 s (488.26 tok/s), decoded at 19.73 tok/s and took 147.15 s overall. 3/3 trials reached 256 tokens. Peak footprint 23.820 GB, RSS 7.036 GB, MLX 12.739 GB. Full run peak footprint 24.152 GB.
  System swap use grew during 6 requests. Inspect other activity before interpreting performance.
- **v21-serial** processed the prompt in 138.06 s (474.69 tok/s), decoded at 26.15 tok/s and took 147.75 s overall. 3/3 trials reached 256 tokens. Peak footprint 18.171 GB, RSS 7.230 GB, MLX 12.185 GB. Full run peak footprint 18.171 GB.
- **q8-serial** processed the prompt in 166.13 s (394.48 tok/s), decoded at 23.54 tok/s and took 176.92 s overall. 3/3 trials reached 256 tokens. Peak footprint 18.693 GB, RSS 7.456 GB, MLX 12.642 GB. Full run peak footprint 18.693 GB.
- **q6-serial** processed the prompt in 167.74 s (390.71 tok/s), decoded at 23.57 tok/s and took 178.51 s overall. 3/3 trials reached 256 tokens. Peak footprint 18.552 GB, RSS 7.375 GB, MLX 12.558 GB. Full run peak footprint 18.552 GB.

### Paired speed comparisons

A factor above 1 means the MLX run with DSpark was faster. Ratios use matched complete timing prompts.

- v21 vs serial, 0.69× decode and 0.98× wall time for 3 pairs. DSpark verified 284 rounds, with 2.31 tokens per check and 121 serial steps. Against Q4, 0.78× decode and 3.07× wall time for 3 pairs.
- q8 vs serial, 0.74× decode and 0.96× wall time for 3 pairs. DSpark verified 294 rounds, with 2.36 tokens per check and 88 serial steps. Against Q4, 0.77× decode and 2.56× wall time for 3 pairs.
- q6 vs serial, 0.75× decode and 0.98× wall time for 3 pairs. DSpark verified 304 rounds, with 2.28 tokens per check and 104 serial steps. Against Q4, 0.77× decode and 2.55× wall time for 3 pairs.

### Reasoning, reading and structured output

Retention counts questions that both systems got right among those the reference solved. Brackets show a 95% paired bootstrap interval for accuracy difference in percentage points.

- Official Q4 solved 12/12 (100.0%).
- v21 vs official solved 12/12 (100.0%), retained 12/12, gained 0 and lost 0. Difference +0.00 pp [0.0, 0.0].
- q8 vs official solved 12/12 (100.0%), retained 12/12, gained 0 and lost 0. Difference +0.00 pp [0.0, 0.0].
- q6 vs official solved 12/12 (100.0%), retained 12/12, gained 0 and lost 0. Difference +0.00 pp [0.0, 0.0].
- q6 vs q8 solved 12/12 (100.0%), retained 12/12, gained 0 and lost 0. Difference +0.00 pp [0.0, 0.0].
- q8 vs v21 solved 12/12 (100.0%), retained 12/12, gained 0 and lost 0. Difference +0.00 pp [0.0, 0.0].
- q6 vs v21 solved 12/12 (100.0%), retained 12/12, gained 0 and lost 0. Difference +0.00 pp [0.0, 0.0].

### Retrieval and reasoning over the archive

Retention counts questions that both systems got right among those the reference solved. Brackets show a 95% paired bootstrap interval for accuracy difference in percentage points.

- Official Q4 solved 6/6 (100.0%).
- v21 vs official solved 6/6 (100.0%), retained 6/6, gained 0 and lost 0. Difference +0.00 pp [0.0, 0.0].
- q8 vs official solved 6/6 (100.0%), retained 6/6, gained 0 and lost 0. Difference +0.00 pp [0.0, 0.0].
- q6 vs official solved 6/6 (100.0%), retained 6/6, gained 0 and lost 0. Difference +0.00 pp [0.0, 0.0].
- q6 vs q8 solved 6/6 (100.0%), retained 6/6, gained 0 and lost 0. Difference +0.00 pp [0.0, 0.0].
- q8 vs v21 solved 6/6 (100.0%), retained 6/6, gained 0 and lost 0. Difference +0.00 pp [0.0, 0.0].
- q6 vs v21 solved 6/6 (100.0%), retained 6/6, gained 0 and lost 0. Difference +0.00 pp [0.0, 0.0].

## Change from 32K to 64K

All changes are measured in percentage points on the same items.

- core · official +0.00, v21 +0.00, q8 +0.00, q6 +0.00
- context · official +0.00, v21 +0.00, q8 +0.00, q6 +0.00

## Interpretation

Q4 is a different runtime and checkpoint representation. Its score is a practical reference. Q6 versus Q8 tests private adapter precision within MLX. The v2.1 comparison includes the effect of adding the v3.1 stack. The stock control uses the same MLX base and DSpark with no adapter on timing and behavior items. Serial controls measure throughput only. One sampling seed cannot establish equivalence. The behavior review covers the specified prompts only.

## Separate Q6 sampler experiment

The [shortlist protocol](local/SHORTLIST.md) used both patches, before release validation fixes. The target had 200,058 active rows. Default proposals used 125,037; the empirical list and equal-width prefix control used 32,768 each. Of the empirical IDs, 587 were outside the default prefix. The mapped verifier matched a dense reference in 64 synthetic trials, including 57 off-list results.

Six prompts × three seeds (41, 43, 47) × three proposal heads × two lengths gave 108 timing requests. All generated 256 tokens. Each cell below summarizes 18 matched pairs. A factor above 1 favors empirical sampling.

| Input | Median decode factor vs default | Median wall factor vs default | Median seconds saved |
|---|---:|---:|---:|
| 32K | 1.018× | 1.009× | 0.76 |
| 64K | 1.028× | 1.009× | 1.66 |

Both prompt-resampled 95% decode intervals crossed 1. With only two prompts per language or code group, keep this opt-in. In a separate 120-request audit both heads solved 18/18 scored items at each length. The 48 behavior responses remain unrated. Neither experiment measured the oMLX bridge.

## Reproduce the short-prompt run

This was a separate warm-engine test on the 36 GB M4 Max, not part of the 312-request screen. The exact [English fixture](lab/shortlist_cases.py) is `SAMPLES[0][1]`:

> Write a detailed, 900-word essay about a day on a ferry in a northern harbor. Start with the sound of the engine, follow one passenger and end at dusk.

In a separate clean checkout, run `git apply local/measured.patch` **once**, then `bash local/shortlist.sh setup` from the repository root. Setup downloads the research inputs, builds the adapters and runs verification including inference. Stop other model work first. Run the following from that same directory. It preserves the original model order and writes counters, not answers, to a new file. It will not overwrite an existing journal.

```bash
caffeinate -i bash -ec '
  for name in ${!LAMQ_@}; do unset "$name"; done
  export LAMQ_GLOBAL_KV=fp16 LAMQ_SHARED_LOOP_KV=0
  export PYTHONPATH="$PWD/work/dspark-runtime:$PWD/lab"
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
  exec .venv/bin/python -u -
' <<'PY'
import fcntl, gc, json, statistics, time

lock = open("work/project.lock", "a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
from long_runtime import Metal
from shortlist_cases import SAMPLES
from native import tokenize
import mlx.core as mx

with open("results/local/short-decode.jsonl", "x") as journal:
    for mode in ("stock", "q6", "q8", "v21"):
        eng = Metal(mode)
        drafter = eng.drafter
        ids = tokenize(eng.eng.t, SAMPLES[0][1], "low")
        assert len(ids) == 53 and drafter is not None
        data = {False: [], True: []}
        for i, seed in enumerate((220, 41, 43, 47)):
            for draft in ((False, True) if i % 2 == 0 else (True, False)):
                eng.drafter = drafter if draft else None
                eng.before()
                start = time.perf_counter()
                out, stats = eng.run(ids, 128 if i else 32, seed)
                wall = time.perf_counter() - start
                row = dict(mode=mode, seed=seed, warmup=not i, prompt_tokens=len(ids),
                           generated=len(out), elapsed_s=wall, **stats)
                print(json.dumps(row), file=journal, flush=True)
                if i:
                    data[draft].append(row)
        for draft, rows in data.items():
            if not all(r["generated"] == 128 for r in rows):
                raise ValueError("Short output: not a matched 128-token comparison")
            print(mode, "dspark" if draft else "serial",
                  "median seconds", round(statistics.median(r["elapsed_s"] for r in rows), 2),
                  "median tokens/s", statistics.median(r["engine_tps"] for r in rows))
        eng.close()
        del eng, drafter
        gc.collect()
        mx.clear_cache()
PY
```

Read the two `q6` lines. Each model stayed loaded for both arms. Seed 220 warmed serial then default adaptive DSpark for 32 tokens each; exclude both. At seeds 41, 43 and 47 the first arm was DSpark, serial and DSpark respectively. Both arms used low effort, temperature 0.6, top-p 1, no top-k filter and fresh FP16 caches with no prompt reuse. Serial bypassed the resident drafter.

Wall time covers [Metal.run](lab/long_runtime.py) from prepared IDs through prefill, generation and synchronization, excluding loading, tokenization and `before()`. Decode speed is the runtime’s `engine_tps`: 127 tokens after the first divided by decode seconds, including reasoning. Take separate medians of the three wall times and three rates per arm, not a rate derived from median wall time.
