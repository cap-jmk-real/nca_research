#!/usr/bin/env python3
"""GB-105 M0 deep evaluation of the Qwen4 teacher labels.

Extends analyze_m0.py with: gold-label coverage of the returned top-20, missing-mass
handling, per-option-permutation accuracy and position bias, prior-correcting the
teacher distribution towards a label prior (temperature and prior weight fitted on
half the decisions, scored on the other half, 5 random splits), soft-label quality on
teacher-wrong rows, and a small per-source teacher/benchmark label-noise estimate.
Usage: eval_m0_deep.py LABELS_JSONL OUT_JSON
"""
from __future__ import annotations
import json, math, random, sys
from collections import Counter, defaultdict

LABELS = json.load(open(__file__.rsplit("/", 1)[0] + "/../stage0/labels.json"))
N = len(LABELS)


def load(path):
    by = defaultdict(lambda: defaultdict(dict))
    for l in open(path):
        if l.strip():
            r = json.loads(l)
            by[r["bench"]][r["id"]][r["perm"]] = r
    return by


def probs(rec, missing_lp):
    out = {}
    for lab in LABELS:
        out[lab] = math.exp(rec["logp"][lab]) if lab in rec["logp"] else math.exp(missing_lp)
    z = sum(out.values())
    return {k: v / z for k, v in out.items()}


def decision_dist(recs, missing="floor"):
    ds = []
    for k in sorted(recs):
        r = recs[k]
        if missing == "floor":
            ml = min(r["logp"].values()) - 2.0 if r["logp"] else -20.0
        else:
            ml = -1e9
        ds.append(probs(r, ml))
    return {l: sum(d[l] for d in ds) / len(ds) for l in LABELS}


def top(d):
    return max(d, key=d.get)


def ci(x, B=2000, seed=0):
    rng = random.Random(seed); n = len(x)
    ms = sorted(sum(x[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return round(100 * ms[int(.025 * B)], 2), round(100 * ms[int(.975 * B)], 2)


def ece(conf, ok, bins=10):
    n = len(conf); e = 0.0
    for b in range(bins):
        idx = [i for i, c in enumerate(conf) if b / bins < c <= (b + 1) / bins or (b == 0 and c == 0)]
        if idx:
            e += len(idx) / n * abs(sum(ok[i] for i in idx) / len(idx) - sum(conf[i] for i in idx) / len(idx))
    return 100 * e


def adjust(d, T, prior, w):
    z = {l: math.log(max(d[l], 1e-12)) / T + w * math.log(max(prior[l], 1e-6)) for l in LABELS}
    m = max(z.values()); e = {l: math.exp(v - m) for l, v in z.items()}; s = sum(e.values())
    return {l: v / s for l, v in e.items()}


def main():
    by = load(sys.argv[1]); out = {"sources": {}}
    pooled = defaultdict(list)
    for b in sorted(by):
        ids = [i for i, rs in by[b].items() if len(rs) >= 2]
        D = [decision_dist(by[b][i]) for i in ids]
        Dz = [decision_dist(by[b][i], "zero") for i in ids]
        gold = [next(iter(by[b][i].values()))["gold"] for i in ids]
        pred = [top(d) for d in D]
        ok = [int(p == g) for p, g in zip(pred, gold)]
        maj = Counter(gold).most_common(1)[0][0]
        okm = [int(g == maj) for g in gold]
        # gold label coverage in the returned top-20 of each permutation
        cov = []
        for i in ids:
            rs = by[b][i]; g = next(iter(rs.values()))["gold"]
            cov.append(sum(g in r["logp"] for r in rs.values()) / len(rs))
        # per-permutation
        perm_acc = {}; letter_pick = {}
        for k in (0, 1):
            pk = []
            lc = Counter()
            for i in ids:
                r = by[b][i][k]
                pk.append(int(top(probs(r, -1e9)) == r["gold"]))
                if r["logp"]:
                    am = top(r["logp"]); lc[chr(65 + r["order"].index(am))] += 1
            perm_acc[k] = round(100 * sum(pk) / len(pk), 2)
            letter_pick[k] = dict(sorted(lc.items()))
        # top-3 / gold rank
        top3 = sum(g in sorted(d, key=d.get, reverse=True)[:3] for g, d in zip(gold, D)) / len(gold)
        # when teacher wrong: rank of gold
        ranks_wrong = []
        for g, d, o in zip(gold, D, ok):
            if not o:
                order = sorted(d, key=d.get, reverse=True); ranks_wrong.append(order.index(g) + 1)
        # prior-corrected teacher: fit T, w on half, test on half
        grid_T = [0.5, 0.75, 1, 1.5, 2, 3]; grid_w = [0, 0.25, 0.5, 0.75, 1, 1.5, 2]
        corr_test, raw_test, maj_test, params = [], [], [], []
        for sp in range(5):
            rng = random.Random(100 + sp); idx = list(range(len(ids))); rng.shuffle(idx)
            A, Bt = idx[: len(idx) // 2], idx[len(idx) // 2:]
            prior = Counter(gold[j] for j in A); pa = {l: (prior[l] + 1) / (len(A) + N) for l in LABELS}
            best = None
            for T in grid_T:
                for w in grid_w:
                    a = sum(top(adjust(D[j], T, pa, w)) == gold[j] for j in A)
                    if best is None or a > best[0]:
                        best = (a, T, w)
            _, T, w = best; params.append([T, w])
            corr_test.append(100 * sum(top(adjust(D[j], T, pa, w)) == gold[j] for j in Bt) / len(Bt))
            raw_test.append(100 * sum(ok[j] for j in Bt) / len(Bt))
            mj = Counter(gold[j] for j in A).most_common(1)[0][0]
            maj_test.append(100 * sum(gold[j] == mj for j in Bt) / len(Bt))
        conf = [max(d.values()) for d in D]
        mass = [r["letter_mass"] for i in ids for r in by[b][i].values()]
        # soft target for gold vs teacher-chosen label
        pg = [d[g] for d, g in zip(D, gold)]
        nll = -sum(math.log(max(p, 1e-9)) for p in pg) / len(pg)
        # agreement of perms
        p0 = [top(probs(by[b][i][0], -1e9)) for i in ids]; p1 = [top(probs(by[b][i][1], -1e9)) for i in ids]
        s = {
            "n_decisions": len(ids),
            "teacher_top1": round(100 * sum(ok) / len(ok), 2), "teacher_top1_ci95": ci(ok),
            "teacher_top3": round(100 * top3, 2),
            "majority_label": maj, "majority_top1": round(100 * sum(okm) / len(okm), 2),
            "teacher_minus_majority_pp": round(100 * (sum(ok) - sum(okm)) / len(ok), 2),
            "teacher_minus_majority_ci95": ci([a - c for a, c in zip(ok, okm)]),
            "per_perm_top1": perm_acc, "perm_agreement": round(100 * sum(a == c for a, c in zip(p0, p1)) / len(p0), 2),
            "answer_letter_distribution_perm0": letter_pick[0], "answer_letter_distribution_perm1": letter_pick[1],
            "gold_in_top20_share": round(sum(cov) / len(cov), 4),
            "gold_missing_from_top20_decisions": sum(1 for c in cov if c == 0),
            "letter_mass_median": round(sorted(mass)[len(mass) // 2], 4),
            "letter_mass_share_below_0.9": round(sum(m < .9 for m in mass) / len(mass), 4),
            "ece_pct": round(ece(conf, ok), 2), "mean_confidence": round(sum(conf) / len(conf), 3),
            "mean_teacher_prob_on_gold": round(sum(pg) / len(pg), 4), "nll_gold_nats": round(nll, 3),
            "gold_rank_when_teacher_wrong_median": sorted(ranks_wrong)[len(ranks_wrong) // 2] if ranks_wrong else None,
            "gold_top3_when_teacher_wrong_pct": round(100 * sum(r <= 3 for r in ranks_wrong) / max(1, len(ranks_wrong)), 2),
            "prior_correction_holdout": {
                "raw_teacher": round(sum(raw_test) / 5, 2), "corrected_teacher": round(sum(corr_test) / 5, 2),
                "majority_from_fit_half": round(sum(maj_test) / 5, 2), "fitted_T_w_per_split": params},
            "teacher_pred_top5": dict(Counter(pred).most_common(5)),
            "gold_top5": dict(Counter(gold).most_common(5)),
        }
        out["sources"][b] = s
        pooled["ok"] += ok; pooled["okm"] += okm
    ok, okm = pooled["ok"], pooled["okm"]
    out["pooled_note"] = "pooled over the sampled decisions, unweighted by benchmark size"
    out["pooled"] = {"n": len(ok), "teacher_top1": round(100 * sum(ok) / len(ok), 2), "majority_top1": round(100 * sum(okm) / len(okm), 2),
                     "teacher_minus_majority_pp": round(100 * (sum(ok) - sum(okm)) / len(ok), 2),
                     "teacher_minus_majority_ci95": ci([a - c for a, c in zip(ok, okm)])}
    json.dump(out, open(sys.argv[2], "w"), indent=2)
    for b, s in out["sources"].items():
        pc = s["prior_correction_holdout"]
        print(f"{b}: n={s['n_decisions']} teacher={s['teacher_top1']} {s['teacher_top1_ci95']} top3={s['teacher_top3']} maj={s['majority_top1']}({s['majority_label']}) "
              f"diff={s['teacher_minus_majority_pp']} {s['teacher_minus_majority_ci95']} perm={s['per_perm_top1']} agree={s['perm_agreement']} ece={s['ece_pct']} "
              f"goldcov={s['gold_in_top20_share']} goldtop3|wrong={s['gold_top3_when_teacher_wrong_pct']} priorcorr raw={pc['raw_teacher']} corr={pc['corrected_teacher']} majfit={pc['majority_from_fit_half']} Tw={pc['fitted_T_w_per_split']}")
    print("pooled", out["pooled"])


if __name__ == "__main__":
    main()
