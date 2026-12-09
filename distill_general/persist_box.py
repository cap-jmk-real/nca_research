#!/usr/bin/env python3
"""Box-side persistence for the GB-105 teacher run (GB-130). Every finished VM artifact is copied off the VM as soon as the
poller sees it (atomic: download to .part, sha256 against the VM manifest, rename), then mirrored to the engine and checked
there by sha256. Results go to an append-only manifest teacher/MANIFEST.tsv (rel, sha256, size, utc, engine=ok|pending);
the latest line per rel wins. Resume (done lists, stage markers, files to restore on a new VM) is computed from it.

  persist_box.py pull VM_MANIFEST.jsonl INCARNATION   download new artifacts + logs, mirror + verify on engine
  persist_box.py bootstrap                            register local artifacts that predate the manifest (engine-verified)
  persist_box.py donelists                            write done_{val,train,gen,genval}.txt from the manifest
  persist_box.py resume                               print MARKER <stage> and RESTORE <local> <rel> lines for a new VM
No secrets are read or printed. Engine work runs under nice/ionice.
"""
import hashlib, json, os, shlex, subprocess, sys, time
from pathlib import Path
N = Path(os.environ.get("NCA_DIR", "/var/tmp/nca")); LOCAL = N / "teacher"; MAN = LOCAL / "MANIFEST.tsv"
ENG = os.environ.get("ENG", "/home/s4il0r/nca_data_e1/gb105_teacher"); ENG_HOST = os.environ.get("ENG_HOST", "engine")
COLAB = os.environ.get("COLAB", "").split(); S = os.environ.get("SESSION", "gb105"); RD = "/content/gb105"
NO_ENGINE = os.environ.get("NO_ENGINE") == "1"
DONE_DIRS = {"val": "shards_val", "train": "shards", "gen": "shards_gen", "genval": "shards_genval"}   # real layout
def log(m): print(f"[{time.strftime('%F %T')}] {m}", flush=True)
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()
def load():
    m = {}
    if MAN.exists():
        for l in MAN.read_text().splitlines():
            f = l.split("\t")
            if len(f) == 5: m[f[0]] = {"sha": f[1], "size": int(f[2]), "utc": f[3], "engine": f[4]}
    return m
def append(rows):
    with open(MAN, "a") as fh:
        for rel, s, size, eng in rows:
            fh.write(f"{rel}\t{s}\t{size}\t{time.strftime('%FT%TZ', time.gmtime())}\t{eng}\n")
        fh.flush(); os.fsync(fh.fileno())
def ssh(cmd, timeout=600):
    return subprocess.run(["ssh", "-o", "BatchMode=yes", ENG_HOST, cmd], capture_output=True, text=True, timeout=timeout)
def engine_sync(rels, man):
    """rsync rels to the engine, verify sha256 there; returns {rel: 'ok'|'pending'}"""
    if not rels: return {}
    if NO_ENGINE: return {r: "pending" for r in rels}
    try:
        lst = N / ".persist_rsync.lst"; lst.write_text("\n".join(rels) + "\n")
        r = subprocess.run(["rsync", "-a", "--partial", "--files-from", str(lst), "--rsync-path", "nice -n 15 ionice -c3 rsync",
                            str(LOCAL) + "/", f"{ENG_HOST}:{ENG}/"], capture_output=True, text=True, timeout=1800)
        if r.returncode != 0: log(f"engine rsync failed rc={r.returncode} (will retry)"); return {x: "pending" for x in rels}
        out = ssh(f"cd {shlex.quote(ENG)} && nice -n 15 ionice -c3 sha256sum " + " ".join(shlex.quote(x) for x in rels)).stdout
        got = {l.split("  ", 1)[1]: l.split("  ", 1)[0] for l in out.splitlines() if "  " in l}
    except Exception as e:
        log(f"engine sync error {type(e).__name__} (will retry)"); return {x: "pending" for x in rels}
    res = {}
    for x in rels:
        res[x] = "ok" if got.get(x) == man[x]["sha"] else "pending"
        if res[x] != "ok": log(f"engine checksum mismatch or missing {x} (will retry)")
    return res
def retry_pending(man):
    pend = [r for r, v in man.items() if v["engine"] != "ok" and (LOCAL / r).exists()]
    st = engine_sync(pend, man)
    rows = [(r, man[r]["sha"], man[r]["size"], st[r]) for r in pend if st[r] == "ok"]
    append(rows)
    for r, *_ in rows: log(f"engine verified (retry) {r}")
def pull(vm_manifest, inc):
    man = load(); recs = [json.loads(l) for l in open(vm_manifest) if l.strip().startswith("{")]
    if not recs or recs[-1].get("kind") != "end":
        log("VM manifest incomplete, skipping this pull"); return 2
    new = []
    for r in recs:
        if r["kind"] != "art": continue
        rel = r["rel"]; dst = LOCAL / rel
        if rel in man:
            if man[rel]["sha"] != r["sha"]:
                log(f"keep first persisted copy of {rel} (VM copy differs, not overwritten)")
            continue
        if dst.exists() and dst.stat().st_size == r["size"] and sha(dst) == r["sha"]:
            new.append((rel, r["sha"], r["size"])); continue
        dst.parent.mkdir(parents=True, exist_ok=True); part = dst.with_name(dst.name + ".persist-part")   # own suffix: never collides with another downloader
        try:
            subprocess.run(COLAB + ["download", "-s", S, f"{RD}/{rel}", str(part)], capture_output=True, timeout=1200)
        except subprocess.TimeoutExpired:
            log(f"download timeout {rel} (will retry)"); continue
        if part.exists() and part.stat().st_size == r["size"] and sha(part) == r["sha"]:
            os.replace(part, dst); new.append((rel, r["sha"], r["size"])); log(f"persisted {rel} sha256 ok ({r['size']} B)")
        else:
            log(f"download failed or sha256 mismatch {rel} (will retry)")
            if part.exists(): part.rename(dst.with_name(dst.name + f".bad{int(time.time())}"))   # kept, never deleted
    for rel, s, size in new: man[rel] = {"sha": s, "size": size, "engine": "pending"}
    st = engine_sync([x[0] for x in new], man)
    append([(rel, s, size, st.get(rel, "pending")) for rel, s, size in new])
    # growing logs: copy per VM incarnation, never overwrite an older VM's log
    ld = LOCAL / "logs" / f"vm{inc}"; ld.mkdir(parents=True, exist_ok=True)
    for r in recs:
        if r["kind"] != "log": continue
        part = ld / (r["rel"].replace("/", "_") + ".part")
        try:
            subprocess.run(COLAB + ["download", "-s", S, f"{RD}/{r['rel']}", str(part)], capture_output=True, timeout=600)
            if part.exists(): os.replace(part, ld / r["rel"].replace("/", "_"))
        except subprocess.TimeoutExpired:
            pass
    if (ld / "pipeline.log").exists():   # compat for the watch routines: teacher/pipeline.log = current VM's log
        tmp = LOCAL / "pipeline.log.tmp"; tmp.write_bytes((ld / "pipeline.log").read_bytes()); os.replace(tmp, LOCAL / "pipeline.log")
    if not NO_ENGINE:
        subprocess.run(["rsync", "-a", "--rsync-path", "nice -n 15 ionice -c3 rsync", str(LOCAL / "logs") + "/", f"{ENG_HOST}:{ENG}/logs/"],
                       capture_output=True, timeout=600)
        subprocess.run(["rsync", "-a", "--rsync-path", "nice -n 15 ionice -c3 rsync", str(MAN), f"{ENG_HOST}:{ENG}/MANIFEST.tsv"],
                       capture_output=True, timeout=300)
    retry_pending(load())
    print(f"PERSISTED {len(new)}"); return 0
def bootstrap():
    man = load(); rows = []
    pats = ["shards_val/*.npz", "shards/*.npz", "shards_gen/*.npz", "shards_genval/*.npz", "hidden/*.np[yz]", "gen/gen_*.jsonl",
            "items_out/items_scores.jsonl", "seqs_gen_train.npy", "seqs_gen_val.npy", "stage_*.done", "probe.json", "bench_*.jsonl"]
    for pat in pats:
        for p in sorted(LOCAL.glob(pat)):
            rel = str(p.relative_to(LOCAL))
            if rel in man or ".tmp" in p.name or p.name.endswith(".part"): continue
            man[rel] = {"sha": sha(p), "size": p.stat().st_size, "engine": "pending"}; rows.append(rel)
    st = engine_sync(rows, man)
    append([(r, man[r]["sha"], man[r]["size"], st.get(r, "pending")) for r in rows])
    log(f"bootstrap: registered {len(rows)} existing artifacts, engine ok {sum(v == 'ok' for v in st.values())}")
def donelists():
    man = load()
    for k, d in DONE_DIRS.items():
        names = sorted(Path(r).name for r in man if r.startswith(d + "/") and r.endswith(".npz") and (LOCAL / r).exists())
        tmp = N / f"done_{k}.txt.tmp"; tmp.write_text("".join(n + "\n" for n in names)); os.replace(tmp, N / f"done_{k}.txt")
        print(f"done_{k}.txt {len(names)}")
def counts():
    import numpy as np
    c = N / "corpus"
    return {"val": -(-len(np.load(c / "seqs_val.npy", mmap_mode="r")) // 2048), "train": -(-len(np.load(c / "seqs_train.npy", mmap_mode="r")) // 2048),
            "gen": -(-sum(1 for _ in open(c / "prompts_ids.jsonl")) // 1024), "items": sum(1 for _ in open(N / "items" / "items.jsonl"))}
def resume():
    man = {r: v for r, v in load().items() if (LOCAL / r).exists()}; n = counts(); have = lambda d: sum(1 for r in man if r.startswith(d + "/"))
    marks = set(Path(r).name[6:-5] for r in man if r.startswith("stage_") and r.endswith(".done"))
    # stages whose outputs are complete locally are skipped on a new VM; install + fetch are always rerun (model is needed)
    for ck in ("w4a16", "fp8"):
        b = LOCAL / f"bench_{ck}.jsonl"
        if f"bench_{ck}" in marks or (b.exists() and sum('"tok_s"' in l for l in open(b)) >= 10): print(f"MARKER bench_{ck}")
    if have("shards_val") >= n["val"]: print("MARKER val")
    if have("shards") >= n["train"]: print("MARKER train")
    it = LOCAL / "items_out" / "items_scores.jsonl"
    if "items_out/items_scores.jsonl" in man and sum(1 for _ in open(it)) == n["items"]: print("MARKER items")
    gen_done = have("gen") >= n["gen"]; pack_done = "seqs_gen_train.npy" in man and "seqs_gen_val.npy" in man
    if gen_done: print("MARKER gen")
    if pack_done: print("MARKER packgen")
    for s in ("genscore", "hidden"):
        if s in marks: print(f"MARKER {s}")
    if not pack_done:      # gen chunks are skipped by the VM if present, so restore the persisted ones
        for r in sorted(x for x in man if x.startswith("gen/")): print(f"RESTORE {LOCAL / r} {r}")
    elif "genscore" not in marks:
        for r in ("seqs_gen_train.npy", "seqs_gen_val.npy"): print(f"RESTORE {LOCAL / r} {r}")
    print(f"COUNTS {json.dumps(n)} HAVE val={have('shards_val')} train={have('shards')} gen={have('gen')}")
if __name__ == "__main__":
    m = sys.argv[1]
    if m == "pull": sys.exit(pull(sys.argv[2], sys.argv[3]))
    {"bootstrap": bootstrap, "donelists": donelists, "resume": resume}[m]()
