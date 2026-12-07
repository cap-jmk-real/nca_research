#!/usr/bin/env python3
"""GB-105 M0: teacher-usefulness check. Qwen4 option-scoring vs gold, majority and 'always terminal'.

Reads WORKDIR/labels.jsonl (one row per decision x permutation). Writes WORKDIR/m0_report.json and
prints a markdown table. Per source: teacher top-1/top-3/macro-F1 (permutation-averaged distribution),
per-permutation top-1, permutation agreement, majority-class and always-terminal baselines on the same
sample, paired-bootstrap 95% CI of teacher minus majority, ECE, position bias, letter-mass coverage.
Only decisions with all permutations present are used. No gold labels are used for anything but scoring.
"""
from __future__ import annotations
import json, math, random, sys
from collections import Counter, defaultdict
from pathlib import Path

LABELS = json.load(open(Path(__file__).resolve().parents[1] / "stage0" / "labels.json"))
PAPER_MAJ = {"curated": 52.86, "bfcl_e1v2": 56.07, "toolbench": 36.26, "apibank": 33.54}  # paper, train-majority on full test


def dist_from(recs):
    """mean over permutations of per-permutation renormalised distribution (letters outside top-k = 0)."""
    acc = Counter(); n = 0
    for r in recs:
        p = {l: math.exp(v) for l, v in r["logp"].items()}
        z = sum(p.values())
        if z <= 0:
            continue
        for l, v in p.items():
            acc[l] += v / z
        n += 1
    return {l: v / n for l, v in acc.items()} if n else {}


def argmax(d):
    return max(d, key=d.get) if d else None


def macro_f1(gold, pred):
    f = []
    for c in set(gold):
        tp = sum(1 for g, p in zip(gold, pred) if g == c and p == c)
        fp = sum(1 for g, p in zip(gold, pred) if g != c and p == c)
        fn = sum(1 for g, p in zip(gold, pred) if g == c and p != c)
        pr = tp / (tp + fp) if tp + fp else 0; rc = tp / (tp + fn) if tp + fn else 0
        f.append(2 * pr * rc / (pr + rc) if pr + rc else 0)
    return sum(f) / len(f)


def ece(conf, ok, bins=10):
    n = len(conf); e = 0.0
    for b in range(bins):
        idx = [i for i, c in enumerate(conf) if (c > b / bins or b == 0) and c <= (b + 1) / bins]
        if idx:
            e += len(idx) / n * abs(sum(ok[i] for i in idx) / len(idx) - sum(conf[i] for i in idx) / len(idx))
    return e


def boot_ci(diffs, B=2000, seed=0):
    rng = random.Random(seed); n = len(diffs)
    ms = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return ms[int(0.025 * B)], ms[int(0.975 * B) - 1]


def main():
    work = Path(sys.argv[1])
    rows = [json.loads(l) for l in open(work / "labels.jsonl") if l.strip()]
    perms = max(r["perm"] for r in rows) + 1
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[r["bench"]][r["id"]].append(r)
    report = {"model": rows[0]["model"], "template": rows[0]["template"], "perms": perms, "sources": {}}
    for b in sorted(by):
        items = [(i, rs) for i, rs in by[b].items() if len({r["perm"] for r in rs}) == perms]
        if not items:
            continue
        gold = [rs[0]["gold"] for _, rs in items]
        dists = [dist_from(rs) for _, rs in items]
        pred = [argmax(d) for d in dists]
        ok = [int(p == g) for p, g in zip(pred, gold)]
        maj = Counter(gold).most_common(1)[0][0]
        ok_maj = [int(g == maj) for g in gold]
        ok_term = [int(g == "terminal") for g in gold]
        diff = [a - c for a, c in zip(ok, ok_maj)]
        lo, hi = boot_ci(diff)
        diff_t = [a - c for a, c in zip(ok, ok_term)]; lot, hit = boot_ci(diff_t)
        top3 = sum(g in sorted(d, key=d.get, reverse=True)[:3] for g, d in zip(gold, dists)) / len(gold)
        per_perm = {}
        for k in range(perms):
            pk = [argmax(dist_from([r for r in rs if r["perm"] == k])) for _, rs in items]
            per_perm[k] = round(100 * sum(int(p == g) for p, g in zip(pk, gold)) / len(gold), 2)
        p0 = [argmax(dist_from([r for r in rs if r["perm"] == 0])) for _, rs in items]
        p1 = [argmax(dist_from([r for r in rs if r["perm"] == 1])) for _, rs in items] if perms > 1 else p0
        conf = [max(d.values()) if d else 0 for d in dists]
        letters = Counter(r["gen_letter"] for _, rs in items for r in rs)
        mass = [r["letter_mass"] for _, rs in items for r in rs]
        ms = sorted(r["ms"] for _, rs in items for r in rs)
        pred_dist = Counter(pred)
        report["sources"][b] = {
            "n_decisions": len(items),
            "teacher_top1": round(100 * sum(ok) / len(ok), 2), "teacher_top3": round(100 * top3, 2),
            "teacher_macro_f1": round(100 * macro_f1(gold, pred), 2),
            "per_perm_top1": per_perm,
            "perm_agreement": round(100 * sum(a == c for a, c in zip(p0, p1)) / len(p0), 2),
            "majority_label_in_sample": maj, "majority_top1_sample": round(100 * sum(ok_maj) / len(ok_maj), 2),
            "paper_train_majority_top1_full_test": PAPER_MAJ.get(b),
            "always_terminal_top1": round(100 * sum(ok_term) / len(ok_term), 2),
            "teacher_minus_majority_pp": round(100 * sum(diff) / len(diff), 2),
            "teacher_minus_majority_ci95": [round(100 * lo, 2), round(100 * hi, 2)],
            "teacher_minus_terminal_pp": round(100 * sum(diff_t) / len(diff_t), 2),
            "teacher_minus_terminal_ci95": [round(100 * lot, 2), round(100 * hit, 2)],
            "ece_pct": round(100 * ece(conf, ok), 2),
            "mean_confidence": round(sum(conf) / len(conf), 3),
            "letter_mass_mean": round(sum(mass) / len(mass), 4), "letter_mass_min": round(min(mass), 4),
            "no_letter_rows": sum(1 for m in mass if m <= 0),
            "teacher_pred_distribution_top5": dict(pred_dist.most_common(5)),
            "gold_distribution_top5": dict(Counter(gold).most_common(5)),
            "latency_ms_median": ms[len(ms) // 2], "latency_ms_p95": ms[int(0.95 * (len(ms) - 1))],
        }
    tot = sum(s["n_decisions"] for s in report["sources"].values())
    report["n_decisions_total"] = tot
    (work / "m0_report.json").write_text(json.dumps(report, indent=2))
    print("| source | n | teacher top-1 | top-3 | macro-F1 | majority (sample) | always terminal | teacher - majority (95% CI) | perm top-1 | perm agree | ECE |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for b, s in report["sources"].items():
        print(f"| {b} | {s['n_decisions']} | {s['teacher_top1']} | {s['teacher_top3']} | {s['teacher_macro_f1']} | "
              f"{s['majority_top1_sample']} ({s['majority_label_in_sample']}) | {s['always_terminal_top1']} | "
              f"{s['teacher_minus_majority_pp']:+} [{s['teacher_minus_majority_ci95'][0]:+}, {s['teacher_minus_majority_ci95'][1]:+}] | "
              f"{s['per_perm_top1']} | {s['perm_agreement']} | {s['ece_pct']} |")


if __name__ == "__main__":
    main()
