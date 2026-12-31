# Comparing stochastic DSpark proposal heads

The deployed target and drafter weights stay identical in all three arms. The old stochastic path constructs its draft projection from the first five packed buckets. The first five buckets in the pinned 5.4 GB full-codec head contain 125,037 active rows. Validate that against the actual cache on the Mac. The CPU fallback scores all 200,058 rows by default.

- **default** uses the original projection, sampler and verifier fast path.
- **empirical** uses the embedded DSpark list. The packed projection groups selected vocabulary IDs by target ordinal, with duplicates and inactive IDs removed. The sampler returns a local column. Verification looks up the matching target ordinal for acceptance and correction after a rejection.
- **prefix** supplies the first 32,768 entries of the packed target order to the same empirical code in memory. No weight is rewritten. This holds the number of output rows and the mapping implementation fixed.

Of the 32,768 empirical entries, 587 are absent from the five-bucket baseline and 17,731 are absent from the equal-width prefix. The width and overlap figures come from reading the actual head metadata, vocabulary order and draft file. A baseline win could come from a smaller projection. Check the equal-width comparison to estimate how much selection matters. The prefix versus default comparison also changes the mapping implementation.

## Frozen design

Each length uses exactly 32,768 or 65,536 input tokens including the chat template. Answers use an additional budget. The default codec is full. Inference is single-request, resident, with fresh FP16 KV per prompt, 2,048-token prefill chunks, temperature 0.6, top p 1, no top k, linear adaptive stochastic DSpark and no n-gram shortcuts or relaxed acceptance. Sampling may follow different trajectories even with identical seeds.

The warmup runs before measurement in each fresh process and triggers construction of one draft head. The harness checks the actual cached vocabulary IDs against a SHA-256 lock and compares the runtime proposal width to the expected width on every trial with draft rounds. An empty, missing or wrong shortlist invalidates the run. A one-token answer can legitimately have zero checks. The input archive, per-task token IDs and head membership are locked in fixtures/shortlist-lock.json and fixtures/long-lock.json.

There are two long writing prompts each in English and Russian and two programming prompts. Each has a 256-token output budget. Seeds 41, 43 and 47 rotate all three arms through each position. The second length reverses arm order. Prompts are shuffled consistently within paired trials. Separate processes prevent a cached alternative projection from inflating the measured footprint. Probe observations are excluded from bench.

Compute each speedup on the same prompt ID, length and seed. A value of 1.10 means the first arm was 10% faster. Decode uses output tokens after the first divided by runtime decode seconds. Wall speedup divides the reference time by candidate time. Only pairs where both reached 256 output tokens qualify. Report the counts and preserve shorter rows. Ratios of medians and medians of paired ratios can differ. Intervals use 5,000 paired resamples of six prompt clusters, keeping all seeds together, only for complete grids. Six clusters give exploratory intervals.

Prefill includes draft setup during the prompt phase. Wall time starts at prepared token IDs and includes synchronization. Decode includes any reasoning tokens. The committed rate per verifier call uses emitted tokens after the initial token, subtracts serial steps and divides by draft checks. The upstream mean tokens per check is also retained because it may include verified tokens beyond an EOS or length cutoff. It is not an acceptance percentage.

Process footprint and resident memory are sampled around every 100 ms, including request boundaries. Timing reports include the maximum across all timing requests and a separate MLX peak allocation. Memory metrics overlap. System swap growth is a warning, not proof of causation. Head construction during the initial warmup is outside the timed steady-state measurement. The two heads do not require separate downloads.

## Results

Results are under results/local/shortlist/&lt;model&gt;/&lt;phase&gt; with raw per-length journals and warmups, report.md and summary.json. The setup fingerprint in work/shortlist-environment.json ties rows to the machine, runtime diff, patch, weights, prompt lock and sampling settings. The Q6 audit reuses the locked 12 core tasks, six archive probes and six behavior challenge/control pairs at each length, seed 41. It checks regressions on a small sample. The complete four-model study uses its own baseline and remains independent.

The [sampler patch](../open-source/inkling-dspark-shortlist.patch) applies to the original runtime without the LoRA change. For stochastic sampling (`temp > 0`, `top_p > 0`), pass `sampling_shortlist="empirical"` to `stream_dspark` or `generate_dspark` to opt in. The comparison uses both runtime changes and the experimental adapters.
