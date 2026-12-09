#!/usr/bin/env python3
"""Runs ON the Colab VM (GB-130). Lists every finished artifact under /content/gb105 with size and sha256 so the box can
persist each one right after it is written. Only complete files are listed: writers use tmp+rename, '*.tmp*' is skipped.
Hashes are cached by (size, mtime) in .shacache.json so a poll costs ~1 s. Output: one JSON object per line.
  {"kind": "art", "rel": "shards/shard_00030.npz", "size": 57231528, "sha": "..."}   immutable artifact
  {"kind": "log", "rel": "pipeline.log", "size": 1811}                                growing log (copied per VM incarnation)
"""
import glob, hashlib, json, os
W = "/content/gb105"
ART = ["shards_val/*.npz", "shards/*.npz", "shards_gen/*.npz", "shards_genval/*.npz", "hidden/*.npz", "hidden/*.npy",
       "gen/gen_*.jsonl", "items_out/items_scores.jsonl", "seqs_gen_train.npy", "seqs_gen_val.npy", "stage_*.done", "probe.json"]
LOGS = ["pipeline.log", "bench_*.jsonl", "bench_*.err"]
cache_p = os.path.join(W, ".shacache.json")
try:
    cache = json.load(open(cache_p))
except Exception:
    cache = {}
def sha(p):
    st = os.stat(p); key = f"{st.st_size}:{st.st_mtime_ns}"
    if cache.get(p, [None])[0] == key:
        return cache[p][1]
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    cache[p] = [key, h.hexdigest()]; return cache[p][1]
done_stages = {os.path.basename(x)[6:-5] for x in glob.glob(os.path.join(W, "stage_*.done"))}
for pat in ART + LOGS:
    for p in sorted(glob.glob(os.path.join(W, pat))):
        if ".tmp" in os.path.basename(p) or not os.path.isfile(p):
            continue
        rel = os.path.relpath(p, W); kind = "art" if pat in ART else "log"
        # a bench file is final once its stage marker exists, then it is persisted like any other artifact
        if kind == "log" and rel.startswith("bench_") and rel.endswith(".jsonl") and ("bench_" + rel[6:-6]) in done_stages:
            kind = "art"
        rec = {"kind": kind, "rel": rel, "size": os.path.getsize(p)}
        if kind == "art":
            rec["sha"] = sha(p)
        print(json.dumps(rec))
tmp = cache_p + ".tmp"; json.dump(cache, open(tmp, "w")); os.replace(tmp, cache_p)
print(json.dumps({"kind": "end"}))
