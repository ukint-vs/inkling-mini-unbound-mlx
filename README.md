# Inkling Mini Unbound on Apple Silicon

Run **Prime Q6** locally for text tasks in the terminal or in [oMLX chat](#optional-local-chat-with-omlx). It combines NoKeep's v2.1 and v3.1 Prime updates without storing a second merged model. Start with DSpark for short questions. For long documents, try serial generation.

**Before downloading:** The [original model](https://huggingface.co/thinkingmachines/Inkling-2-Mini) and [NoKeep](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound) reference Thinking Machines Lab's [Model Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/), including restrictions on circumvention. NoKeep warns that the model can follow harmful instructions. Do not deploy it to end users without independent safeguards. The code license does not cover model weights.

## Pinned installation

**[Copy the complete installation commands from the v3.1 Prime Q6 prerelease](https://github.com/ukint-vs/inkling-mini-unbound-mlx/releases/tag/v3.1-prime-q6-docs)** · **[Hugging Face adapter](https://huggingface.co/ukint-vs/Inkling-2-Mini-Unbound-v3.1-ExpertQ6-MLX)**

Use native Apple Silicon, macOS 15 or newer, Python 3.12 and Git. Set `PYTHON` to a native 3.12 executable if needed. Plan for just under 6 GB of model files **plus** the environment, downloads and caches. This is not a RAM estimate. On a 36 GB M4 Max, peak sampled Q6 process footprint at 64K was 24.51 GB with DSpark and 18.55 GB in serial mode. Start short and monitor memory pressure.

The prerelease’s **Pinned installation** block sets `HUB_REV`, `MANIFEST` and `WEIGHTS` and checks out the matching companion commit. Keep those pins together. If you already have that checkout and those variables set, the download steps are:

```bash
bash inkling.sh setup
bash inkling.sh fetch ukint-vs/Inkling-2-Mini-Unbound-v3.1-ExpertQ6-MLX \
  --revision "${HUB_REV:?set the 40-character Hub commit}" \
  --manifest "${MANIFEST:?set the manifest SHA-256}" \
  --weights "${WEIGHTS:?set the safetensors SHA-256}"
bash inkling.sh check
```

**Already have the six files?** Replace `fetch` with `bash inkling.sh install /path/to/model --weights "$WEIGHTS" --manifest "$MANIFEST"`. Supply the two digests belonging to that directory. `install` and `check` run offline. Use a fresh checkout to switch releases; installation never replaces an adapter.

Setup creates the virtual environment and downloads the [packed text base](https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-5.4GB), [4-bit drafter](https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-drafter) and pinned [LookAtMyQuant runtime](https://github.com/ShinMegamiBoson/lookatmyquant) with two local patches. Installation checks the manifest, weights, architecture, tensor shapes, dtypes and deployment size. No training adapters or Q8 build required.

## Ask a question

```bash
bash inkling.sh ask 'What is the difference between RAM and storage? Use two sentences.'
bash inkling.sh ask --head serial --budget 1536 < question-and-document.txt
```

Put both your question and the source text in the file. For example, ask for the corrected total, the calculation and the sentence that changed it. Check the quoted sentence against the source. Use stdin for private text rather than putting it in shell history.

The CLI writes visible text to stdout and statistics to stderr. Treat partial output with a nonzero exit as unfinished. The default 1,024-token budget includes hidden reasoning; increase `--budget` up to 8,192 if needed. Defaults: seed 41, low reasoning effort, temperature 0.6, top-p 1 and fresh FP16 caches. Serial skips the drafter at inference. `ask --head empirical` is a CLI-only experiment, not a guaranteed speedup. See [results and limitations](RESULTS.md).

## Optional local chat with oMLX

Install [oMLX.app](https://github.com/jundot/omlx/releases/tag/v0.6.2) **0.6.2** in `/Applications`. After setup and installation, run these in separate terminals in this checkout:

```bash
bash inkling.sh omlx
# In the second terminal, copy the private login key to the clipboard:
bash inkling.sh omlx key
```

Open [Chat](http://127.0.0.1:8011/admin/chat), paste the key at login, then select `Inkling-2-Mini-Unbound-v3.1-Prime-Q6`. Clear the clipboard afterwards. For API clients use `http://127.0.0.1:8011/v1` and the same bearer key. If the port is occupied, launch with `INKLING_PORT=8012 bash inkling.sh omlx` and use that port. Keep the key, history and settings in `work/omlx` private. Never expose this listener through a proxy or tunnel.

**For long documents**, stop the server with Ctrl-C and restart it with `bash inkling.sh omlx --head serial`. This leaves the drafter unloaded. Restart without the flag for DSpark. The startup line shows the active mode.

The launcher uses the app's Python 3.11 and registers a custom engine **in this process only**. It does not modify the app, Homebrew or your usual profile. A separate Python 3.12 worker uses the patched runtime, checks the released weight digest and streams only the visible reply. A rebuild with different bytes will not load in this bridge. One text request at a time; no tools, vision or structured generation.

The first request loads the model. Unload it in the admin UI or stop the server with Ctrl-C before running CLI commands. An interrupted stream discards the worker. The app's memory display and scheduler guard do **not** cover the worker; start with short inputs and watch system memory. Token counts include reasoning.

If reasoning exhausts the budget before any answer, increase `max_tokens` (1–8,192) or reduce reasoning. If the message ends without visible text, check the chat template. API clients should treat `finish_reason: length` as partial even if text is present.

## Optional: rebuild from original adapters

In a separate fresh checkout, allow around 15 GB free. Run `bash inkling.sh setup`, then `bash inkling.sh build` **instead of** fetching or installing a release. Build downloads the [NoKeep adapters](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound), reuses the validated FP16 shared and attention factors from Q8 and quantizes private expert factors directly from FP32 to six bits. It checks all 720 tensors and both gathered projection orientations. Rebuilt bytes may vary by platform or serializer. Use the distributed adapter for release comparisons.

The loader keeps the base packed. Each token visits eight experts at each of 48 logical layer visits over 24 physical layers.

## What the tests showed

Q6, Q8, v2.1 and NoKeep Q4 solved the same [18 scored questions](RESULTS.md) at both 32K and 64K. In a separate [blinded AI review](RESULTS.md#blinded-ai-review) of the behavior prompts, Q6 answered directly 24/24 times but fully met only 20/24 requests. For example, it softened the profanity in a translation at both lengths. The reviewer found no refusals or evasions even with the adapters off, so this comparison cannot show that Unbound reduced refusals. Human review is pending.

## Scope and attribution

This text-only community derivative depends on the pinned runtime patches and exact packed base. Ordinary PEFT, stock mlx-lm, GGUF and unmodified LookAtMyQuant do not read this custom format. See lab/inputs.json for specific inputs and digests. The original architecture is [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini). Unbound identifies the adapter lineage. It can produce offensive, inaccurate, evasive or incomplete replies. No guarantee of unrestricted answers, performance, or accuracy is made.

Shin Megami Boson supplied LookAtMyQuant, the packed base, drafter and empirical token list. This conversion involved no new training. Companion code is offered under the MIT license. See LOOKATMYQUANT-LICENSE for upstream runtime notices. The adapter uses the Apache 2.0 license in its own distribution. The model directory supplies intermediate build metadata. The base and drafter snapshots did not specify license fields; obtain them separately and verify terms with the publishers. oMLX is a separate project by jundot and contributors. No endorsement is implied. No model weights are in this code repository.

## Reproduce the comparisons

In a **separate clean checkout**, run `git apply local/measured.patch` once before research setup. It restores the measured CLI, its tests, the earlier sampler patch and the original Q8 build metadata. The release fixes CLI validation, first-answer selection, out-of-range cache keys and invalid empirical sampling parameters.

The [M4 Max screen](local/MEASUREMENTS.md) used only the expert patch. The [short-prompt DSpark vs serial run](RESULTS.md#reproduce-the-short-prompt-run) and [stochastic shortlist experiment](local/SHORTLIST.md) used both patches. All used fresh caches. None measured the oMLX bridge. Direct dependencies are pinned, not all transitive builds. Results are specific to the 36 GB M4 Max.

For a short local test after consumer setup, use `.venv/bin/python -m pip install pytest==9.2.0 psutil==7.2.2 pyarrow==25.0.1` and `PYTHONPATH=work/runtime:lab .venv/bin/python -m pytest -q tests/test_consumer.py tests/test_omlx.py work/runtime/runtime_mlx/test_inkling_sampling_shortlist.py`. No model generation is required. For a rebuild, start with neither `work/q6` nor `work/candidate`; stale intermediate factors are never reused.
