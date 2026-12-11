"""Count how often the first sample after a workgroup-size switch reports the previous size's time.

  WG_TRACE=1 WG_TS=same ./target/release/wg-sweep sweep 1024 4096 5 10 20 2> trace.jsonl
  python trace_lag.py trace.jsonl
"""
import json
import sys
from statistics import median

seq = [json.loads(line) for line in open(sys.argv[1])]
med = {w: median(r["gpu_ms"] for r in seq if r["wg"] == w) for w in {r["wg"] for r in seq}}


def near(v, w, rel):
    return abs(v - med[w]) / med[w] < rel


starts = [n for n, r in enumerate(seq) if n and r["iter"] == 0]
# The first sample of a block matches the previous block's median and not its own.
lag = [n for n in starts if near(seq[n]["gpu_ms"], seq[n - 1]["wg"], 0.10) and not near(seq[n]["gpu_ms"], seq[n]["wg"], 0.15)]
print(f"block starts reporting the previous size: {len(lag)} of {len(starts)}")
