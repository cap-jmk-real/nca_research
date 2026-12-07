#!/usr/bin/env python3
"""GB-105 M0: Qwen4 option-scoring of the frozen decisions. Resumable, single slot.

For every decision and each of 2 option permutations, ask the teacher for the next
tool as a lettered option (same prompt style as stage0/score_teachers.py so numbers are
comparable with the paper's zero-shot teachers) and record the first-token
top_logprobs over the option letters. One request at a time (the teacher server has
ONE slot and belongs to someone else): no parallelism, small pause between calls,
backoff on errors, graceful stop via STOP file. Output is append-only JSONL, fsynced
per record, keyed by (id, perm); a restart skips what is done.

Env: TEACHER_URL (default http://10.63.81.100:8084), TEACHER_MODEL (qwen4-35b-a3b)
Usage: label_m0.py WORKDIR     (WORKDIR holds decisions.jsonl, writes labels.jsonl, STATUS.json)
"""
from __future__ import annotations
import hashlib, json, math, os, random, string, sys, time, urllib.error, urllib.request
from pathlib import Path

LABELS = json.load(open(Path(__file__).resolve().parents[1] / "stage0" / "labels.json"))
LET = string.ascii_uppercase[: len(LABELS)]
URL = os.environ.get("TEACHER_URL", "http://10.63.81.100:8084").rstrip("/")
MODEL = os.environ.get("TEACHER_MODEL", "qwen4-35b-a3b")
PERMS = 2
PAUSE_S = float(os.environ.get("M0_PAUSE_S", "0.25"))
TEMPLATE_VERSION = "m0-v1"


def perm_for(did: str, k: int) -> list[int]:
    """Option order. perm 0 = canonical (labels.json), perm 1 = seeded shuffle per decision."""
    idx = list(range(len(LABELS)))
    if k == 0:
        return idx
    seed = int(hashlib.sha256(f"{did}|{k}".encode()).hexdigest()[:12], 16)
    random.Random(seed).shuffle(idx)
    return idx


def build_prompt(d: dict, order: list[int]) -> str:
    hist = "\n".join(f"- {t}: {r[:300]}" for t, r in d["steps"]) or "(none yet)"
    opts = "\n".join(f"{LET[i]}. {LABELS[j]}" for i, j in enumerate(order))
    return (f"You are routing an AI coding agent. Predict which tool the agent calls next.\n"
            f"User goal:\n{d['goal'][:500]}\n\nRecent steps (tool: result):\n{hist}\n\n"
            f"Options (respond = reply to the user without a tool):\n{opts}\n\n"
            f"Answer with the single letter of the next tool.")


def call(prompt: str) -> tuple[dict, float]:
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "max_tokens": 1,
            "temperature": 0, "seed": 0, "logprobs": True, "top_logprobs": 20, "cache_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"{URL}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t = time.perf_counter()
    out = json.load(urllib.request.urlopen(req, timeout=300))
    return out, (time.perf_counter() - t) * 1000


def parse(resp: dict, order: list[int]) -> tuple[dict, str | None, float]:
    """-> (logprob by LABEL name for letters seen in top-k, generated letter, letter prob mass)"""
    ch = resp["choices"][0]
    content = ((ch.get("logprobs") or {}).get("content") or [{}])[0]
    seen = {}
    for tl in content.get("top_logprobs", []) or []:
        k = tl["token"].strip().rstrip(".")
        if k in LET and k not in seen:
            seen[k] = tl["logprob"]
    by_label = {LABELS[order[LET.index(k)]]: lp for k, lp in seen.items()}
    gen = (ch.get("message", {}).get("content") or "").strip()[:1] or None
    return by_label, gen, sum(math.exp(v) for v in seen.values())


def write_status(work: Path, **kw) -> None:
    tmp = work / "STATUS.json.tmp"
    tmp.write_text(json.dumps(kw, indent=2)); tmp.replace(work / "STATUS.json")


def main() -> None:
    work = Path(sys.argv[1])
    dec = [json.loads(l) for l in open(work / "decisions.jsonl")]
    # interleave benches so any prefix of the run is balanced across sources
    by_b: dict[str, list] = {}
    for d in dec:
        by_b.setdefault(d["bench"], []).append(d)
    queue = []
    for i in range(max(len(v) for v in by_b.values())):
        for b in sorted(by_b):
            if i < len(by_b[b]):
                for k in range(PERMS):
                    queue.append((by_b[b][i], k))
    out_path = work / "labels.jsonl"
    done = set()
    if out_path.exists():
        for l in open(out_path):
            try:
                r = json.loads(l); done.add((r["id"], r["perm"]))
            except Exception:
                pass  # a torn last line is simply redone
    todo = [(d, k) for d, k in queue if (d["id"], k) not in done]
    print(f"{len(done)} done, {len(todo)} todo, teacher {URL} model {MODEL}", flush=True)
    t0, n_new, lat, fails = time.time(), 0, [], 0
    with open(out_path, "a") as fh:
        for d, k in todo:
            if (work / "STOP").exists():
                print("STOP file found, exiting cleanly", flush=True); break
            order = perm_for(d["id"], k)
            prompt = build_prompt(d, order)
            got = None
            backoff = 5
            while got is None and not (work / "STOP").exists():
                try:
                    got = call(prompt)
                except (urllib.error.URLError, TimeoutError, ConnectionError, OSError, ValueError) as e:
                    fails += 1
                    print(f"{time.strftime('%F %T')} request failed ({type(e).__name__}); retry in {backoff}s", flush=True)
                    write_status(work, state="waiting_for_teacher", done=len(done) + n_new, total=len(queue),
                                 fails=fails, updated=time.strftime("%F %T %Z"))
                    time.sleep(backoff); backoff = min(backoff * 2, 300)
            if got is None:
                print("STOP file found while waiting, exiting cleanly", flush=True); break
            resp, ms = got
            by_label, gen, mass = parse(resp, order)
            tm = resp.get("timings", {})
            rec = {"id": d["id"], "bench": d["bench"], "perm": k, "order": [LABELS[j] for j in order],
                   "gold": d["gold"], "logp": by_label, "gen_letter": gen, "letter_mass": round(mass, 6),
                   "ms": round(ms, 1), "prompt_n": tm.get("prompt_n"), "cache_n": tm.get("cache_n"),
                   "template": TEMPLATE_VERSION, "model": MODEL, "ts": round(time.time(), 1)}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n"); fh.flush(); os.fsync(fh.fileno())
            n_new += 1; lat.append(ms); lat = lat[-200:]
            if n_new % 25 == 0 or n_new == 1:
                el = time.time() - t0; rate = n_new / el
                left = len(todo) - n_new
                write_status(work, state="running", done=len(done) + n_new, total=len(queue),
                             calls_per_min=round(60 * rate, 2), eta_min=round(left / rate / 60, 1) if rate else None,
                             median_ms=round(sorted(lat)[len(lat) // 2], 1), fails=fails,
                             updated=time.strftime("%F %T %Z"))
                print(f"{time.strftime('%F %T')} {len(done)+n_new}/{len(queue)} {60*rate:.1f}/min", flush=True)
            time.sleep(PAUSE_S)
    finished = len(done) + n_new >= len(queue)
    write_status(work, state="finished" if finished else "stopped", done=len(done) + n_new, total=len(queue),
                 fails=fails, updated=time.strftime("%F %T %Z"))


if __name__ == "__main__":
    main()
