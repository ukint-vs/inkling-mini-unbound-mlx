"""Report medians by prefill length. Out-of-band router instrumentation is disabled."""

import json
import statistics
import sys
from pathlib import Path


def measurements(file):
    head, *rows, last = [json.loads(x) for x in Path(file).read_text().splitlines()]
    if head["action"] != "speed" or last != {"complete": True}:
        raise ValueError("incomplete or wrong study")
    if not rows:
        raise ValueError("missing samples")
    for n in sorted({r["prompt_tokens"] for r in rows}):
        rr = [r for r in rows if r["prompt_tokens"] == n and not r["warmup"]]
        if not rr:
            raise ValueError("missing repeats")

        def med(k):
            return round(statistics.median(r[k] for r in rr), 4)

        yield dict(
            mode=head["config"]["mode"],
            prompt_tokens=n,
            repeats=len(rr),
            steps=med("tokens"),
            median_decode_tps=med("decode_tok_s"),
            median_prefill_tps=med("prefill_tps"),
            median_ttft_s=med("prompt_s"),
            max_peak_mlx_gb=max(r["peak_mlx_bytes"] for r in rr) / 1e9,
        )


if __name__ == "__main__":
    for file in sys.argv[1:]:
        for row in measurements(file):
            print(json.dumps(row))
