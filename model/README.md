---
license: apache-2.0
base_model: shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-5.4GB
library_name: mlx
tags:
- inkling2
- mlx
- mixture-of-experts
- adapter
- experimental
---

# Inkling 2 Mini Unbound · intermediate Prime Q8 build

This is an experimental **text-only adapter** for one pinned LookAtMyQuant base. It combines NoKeep’s v2.1 rank-64 attention adapter with its v3.1 Prime updates. It approximates Unbound on an independently compressed base. Treat instruction following, refusal behavior, accuracy, speed and looping as evaluation questions.

## What the local Q8 build contains

One safetensors file stores 264 attention pairs and the factors for 72 expert projections across 24 physical layers. The shared and attention factors use FP16. Each private expert matrix uses 8-bit affine groups of 32 along rank. The 128 experts share the gate and up input projection and the down output projection. Router decisions still come from the base model.

The adapter requires a separate 5,377,344,309-byte text base. This is a custom format. Generic PEFT, GGUF, stock mlx-lm and the unmodified LookAtMyQuant 0.8.14 CLI cannot open it. The runtime, its temporary allocations, KV cache, original adapters, optional vision and optional speculative assistant are outside the text payload count.

## Local use

The companion’s `bash inkling.sh build` creates this intermediate adapter in `work/candidate`. The Q6 build reuses its FP16 factors but quantizes the private factors directly from FP32, not from Q8. This directory is not the distributed Q6 adapter. For inference, use the [pinned Q6 installation](https://github.com/ukint-vs/inkling-mini-unbound-mlx/releases/tag/v3.1-prime-q6-docs), not the Q8 directory or its manifest.

Intended for single-stream Apple Silicon evaluation with the resident base and static routing. Do not infer that an answer is reliable from its confident wording. This derivative can produce offensive or unsuitable material. Evaluate on the tasks relevant to your deployment.

## Sources and changes

- [Thinking Machines Lab Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
- [Shin Megami Boson's compressed base](https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-5.4GB/tree/e7b7ac4edce2aeca0e22978df750a9fb17db3bab)
- [NoKeep Unbound adapters](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound/tree/f523e1f2565057066aab4b9c3702e45588db1b40)
- [LookAtMyQuant runtime](https://github.com/ShinMegamiBoson/lookatmyquant/tree/6d20b8939557bb0fba8fbeffd49f2e03d78d960b)

The license and notice here cover the derived adapter. Obtain the separate base and runtime from their publishers under the applicable upstream terms. This is a community experiment.

## Evaluation status

The [M4 Max comparison](https://github.com/ukint-vs/inkling-mini-unbound-mlx/blob/v3.1-prime-q6-docs/RESULTS.md) used Q8 as a precision reference. Matching scores on those tasks do not establish equivalent quality. For the original build sizes, [restore the measured metadata](https://github.com/ukint-vs/inkling-mini-unbound-mlx/tree/v3.1-prime-q6-docs#reproduce-the-comparisons) before building.
