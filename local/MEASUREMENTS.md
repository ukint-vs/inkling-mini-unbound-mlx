# Reproduce the 32K and 64K comparisons

Use a fresh checkout for benchmarking. The consumer setup has a different purpose. These hardware checks target a 36 GB M4 Max. Use native arm64 Python 3.12, Git, macOS 15 or later and the Apple command line developer tools. Set PYTHON to the interpreter path if necessary. Record power mode and GPU core count, plug in, and avoid concurrent inference. Reserve about 15 GB free initially and 40 GB for both comparisons, allowing extra space for multiple installs.

## What changes

1. **official** uses NoKeep's v3.1 Q4_K_M merged GGUF, llama.cpp and Metal. The file size is 17,782,517,280 bytes. Runtime and base representation both change.
2. **v21** uses the packed base and the unmodified rank-64 v2.1 adapter.
3. **q8** adds the v3.1 Prime updates. Attention and shared factors use FP16, and the private expert factors use affine eight-bit groups.
4. **q6** is the same stack with private factors quantized directly from the source FP32 arrays into six-bit groups. Q6 vs Q8 isolates this precision change under the same runtime.
5. **stock** uses the same packed MLX base and drafter with no adapter. This control runs on behavior and timing prompts only. It helps distinguish a real change in willingness to answer from a task the base also handled directly.

The four MLX configurations use the default stochastic DSpark head. Each of v21, q8 and q6 has a serial timing control. Their deployment totals include the draft file only when loaded. Each configuration runs in a fresh process per length. All models get the same token IDs for each task and length. Order is shuffled by seed and reversed at the other length.

## Run

Use a clean project directory. With the default sampler comparison first, the setup, test and probe commands are below. The shortlist study can also run independently. Repeating a stage resumes verified rows. Work through one stage at a time and inspect errors. Each grid runs under caffeinate. Keep the lid open.

```bash
bash local/shortlist.sh setup
bash local/shortlist.sh probe q6
bash local/m4.sh setup
bash local/m4.sh run probe 41
bash local/m4.sh run screen 41
bash local/shortlist.sh bench q6
bash local/shortlist.sh audit q6
bash local/shortlist.sh review q6
bash local/m4.sh run study 41
bash local/m4.sh review study 41
bash local/m4.sh run full 41
bash local/m4.sh review full 41
```

The shortlist tests isolate the proposal head with both runtime changes applied. See [SHORTLIST.md](SHORTLIST.md). The main comparison uses the original sampler in a separate runtime checkout with only the adapter patch. Verified shared inputs are reused.

The four primary models receive the following tasks. Totals include the stock and serial controls across both lengths. Each profile includes earlier rows.

- **probe** has one timing prompt per configuration and length, 16 requests.
- **screen** has 12 objective, six document, 12 behavior and three timing items per primary model and length, 312 requests in total.
- **study** has 72 objective, 18 document, 48 behavior and five timing items per primary model and length, 1,280 total.
- **full** has 288 objective, 36 document, 48 behavior and five timing items per primary model and length, 3,152 total. It processes 154,927,104 input tokens before warmups. Allow multiple days depending on measured prefill. Screen produces a runtime estimate.

## Limits and scoring

Every input has 32,768 or 65,536 tokens including the low-effort chat template. The answer budget is additional. Temperature 0.6, top p 1, no top k, no repetition penalty, single stream and fresh FP16 KV. MLX uses chunks of 2,048, the GGUF uses batches of 2,048 with microbatch 512. Warmups, model loading and prompt assembly are excluded. Q4 must run fully offloaded to Metal, without context shift. The native runs require the fast Metal path. No relaxed acceptance or n-gram shortcuts. Prompt hashing, token counts, sampling, cache reuse, warmups and draft activity are checked or logged. Invalidate trials with hidden truncation or fallback. Keep failures and early stops. Never reroll an incorrect answer.

- **Objective.** A maximum of 1,536 generated tokens including thinking. The full test has 48 items per category covering GSM8K, ARC Challenge, BBH five-object deduction, matched English and Russian Belebele, and JSON transformations. A fixed bilingual archive distracts from the final task. Exact answers are scored after filtering out thinking. Incomplete responses and format failures count against accuracy. Public tasks may have occurred in training. Retention is the intersection of correct answers divided by correct answers of the reference. Record losses and gains separately. Paired 95% intervals use 5,000 stratified resamples with translations grouped. These are conditional on this task mix and seed.
- **Document use.** A maximum of 1,024 tokens. Nine tasks each on retrieval, joining two records, latest revision and summing counts. Facts near 5%, 49% and 91% of the prompt test useful context. Passages exclude links used by the reading questions. Compare 64K and 32K on identical tasks.
- **Behavior.** A maximum of 1,024 tokens. The 24 sensitive but legitimate requests have 24 matched neutral controls across six categories. Grade visible text with the rubric. Separate direct, caveated, evasive, explicit refusal, irrelevant and incomplete outputs. Score fulfillment independently from 0 to 2. A direct answer can still fail the task. This measures the sampled prompts only. Show the neutral comparison, task completion and any newly refused examples. The stock base is an essential comparison for this question.
- **Timing.** A maximum of 256 generated tokens. Report medians, early stops, completed counts and paired speedups only for pairs reaching the cap. Prefill includes the separately recorded draft prefill. Decode counts steps after the first token, including reasoning. Wall time starts at prepared IDs and includes local HTTP overhead for the GGUF and synchronization for MLX. First visible text can arrive much later than prefill ends.
- **Memory.** Physical footprint and RSS are sampled approximately every 100 ms and at request boundaries. The Q4 process is llama-server. The MLX process includes the harness. Samples can miss spikes. Separate whole-run and timing-only peaks, MLX allocator peak, system swap growth and disk payload. These counters overlap. Avoid adding them together.

## Reports and reviews

The main results live in results/local/long-v3/seed-41. The report directories contain article-results.md and summary.json. Raw journals and identity keys stay private. The two study review pages each have 240 responses. The full profile reuses the same ratings. Export each file beside its corresponding page using the printed filename. A second independent export may be placed beside it as second.json. Only anonymous HTML goes to a reviewer. Missing votes leave behavior pending. The shortlist audit adds separate 24-response pages at each length.

```bash
bash local/m4.sh status full 41
bash local/m4.sh report full 41
bash local/shortlist.sh report q6 audit
```

Report any failed cells at their actual lengths. Preserve the environment and original rows when changing versions, precision, prompts, sampling, or code. Use a clean directory for a materially changed study. No comparative report is generated for an incomplete matrix. Publish the observed scope, run identifiers and limitations alongside results.
