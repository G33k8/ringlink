#!/usr/bin/env python3
"""Merge per-rank ringlink traces into one file for ui.perfetto.dev.

Usage: scripts/merge_traces.py results/trace   (reads results/trace.rank*.json)
Writes results/trace.json with one process row per rank.
"""
import glob
import json
import sys

prefix = sys.argv[1]
events = []
for path in sorted(glob.glob(prefix + ".rank*.json")):
    events += json.load(open(path))["traceEvents"]
for rank in sorted({e["pid"] for e in events}):
    events.append({"name": "process_name", "ph": "M", "pid": rank, "args": {"name": f"rank {rank}"}})
json.dump({"traceEvents": events}, open(prefix + ".json", "w"))
print(f"{len(events)} events -> {prefix}.json")
