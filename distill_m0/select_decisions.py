#!/usr/bin/env python3
"""GB-105 M0: freeze the decision sample BEFORE any teacher call.

Draws N test decisions per benchmark from the paper's frozen test splits
(NCA_DATA_ROOT/stage0_splits/<bench>/test.jsonl), seeded, no teacher involved.
Writes decisions.jsonl (context + gold, stays on the data root, not committed)
and decisions.manifest.json (counts, label distribution, sha256; committed).

Usage: NCA_DATA_ROOT=... select_decisions.py OUTDIR [N_PER_BENCH=500]
"""
from __future__ import annotations
import hashlib, json, random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage0"))
from common import load_split, dist, SPLIT_SEED  # noqa: E402

BENCHES = ("curated", "bfcl_e1v2", "toolbench", "apibank")  # "curated" = Hermes traces in the paper
BENCHES = tuple(x for x in __import__("os").environ.get("M0_BENCHES", "").split(",") if x) or BENCHES
LABELS = json.load(open(Path(__file__).resolve().parents[1] / "stage0" / "labels.json"))
SEED = SPLIT_SEED + 105  # fixed, derived from the paper split seed


def main() -> None:
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 500
    target = out / "decisions.jsonl"
    if target.exists():
        raise SystemExit(f"{target} exists; the sample is frozen and never overwritten")
    rows, man = [], {"seed": SEED, "n_per_bench": n, "benches": {}}
    for b in BENCHES:
        exs = [(j, e) for j, e in enumerate(load_split(b, "test")) if e.label in LABELS]
        pick = sorted(random.Random(SEED).sample(range(len(exs)), min(n, len(exs))))
        sel = [exs[i] for i in pick]
        man["benches"][b] = {"test_rows_eligible": len(exs), "selected": len(sel),
                             "labels": dist([e.label for _, e in sel]),
                             "majority_gold_in_sample": max(
                                 (sum(1 for _, e in sel if e.label == l) for l in LABELS), default=0) / max(1, len(sel))}
        for j, e in sel:
            rows.append({"id": f"{b}:{j}", "bench": b, "session_id": e.session_id, "gold": e.label,
                         "goal": e.goal, "steps": [[t, str(r)] for t, r in e.steps]})
    with open(target, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    man["n_total"] = len(rows)
    man["decisions_sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
    (out / "decisions.manifest.json").write_text(json.dumps(man, indent=2, ensure_ascii=False))
    print(json.dumps({"n_total": len(rows), "sha256": man["decisions_sha256"]}))


if __name__ == "__main__":
    main()
