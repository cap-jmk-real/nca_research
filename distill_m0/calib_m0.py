#!/usr/bin/env python3
"""GB-105 M0 calibration of the Qwen4 option distribution: reliability bins, Brier, NLL,
temperature scaling fitted on one half and scored on the other (5 splits), per source.
Usage: calib_m0.py LABELS_JSONL OUT_JSON"""
from __future__ import annotations
import json, math, random, sys
from collections import defaultdict

LABELS = json.load(open(__file__.rsplit("/", 1)[0] + "/../stage0/labels.json"))


def dist(recs):
    acc = {l: 0.0 for l in LABELS}
    for r in recs:
        p = {l: math.exp(v) for l, v in r["logp"].items()}
        floor = math.exp(min(r["logp"].values()) - 2.0) if r["logp"] else 1e-9
        q = {l: p.get(l, floor) for l in LABELS}; z = sum(q.values())
        for l in LABELS:
            acc[l] += q[l] / z
    return {l: v / len(recs) for l, v in acc.items()}


def temp(d, T):
    z = {l: math.log(max(v, 1e-12)) / T for l, v in d.items()}; m = max(z.values())
    e = {l: math.exp(v - m) for l, v in z.items()}; s = sum(e.values())
    return {l: v / s for l, v in e.items()}


def scores(ds, gold):
    conf = [max(d.values()) for d in ds]; pred = [max(d, key=d.get) for d in ds]
    ok = [int(p == g) for p, g in zip(pred, gold)]
    e = 0.0; bins = []
    for b in range(10):
        idx = [i for i, c in enumerate(conf) if b / 10 < c <= (b + 1) / 10 or (b == 0 and c == 0)]
        if idx:
            a = sum(ok[i] for i in idx) / len(idx); c = sum(conf[i] for i in idx) / len(idx)
            e += len(idx) / len(conf) * abs(a - c)
            bins.append({"bin": f"{b/10:.1f}-{(b+1)/10:.1f}", "n": len(idx), "conf": round(c, 3), "acc": round(a, 3)})
    brier = sum(sum((d[l] - (1.0 if l == g else 0.0)) ** 2 for l in LABELS) for d, g in zip(ds, gold)) / len(ds)
    nll = -sum(math.log(max(d[g], 1e-9)) for d, g in zip(ds, gold)) / len(ds)
    return {"ece_pct": round(100 * e, 2), "brier": round(brier, 4), "nll": round(nll, 3),
            "mean_conf": round(sum(conf) / len(conf), 3), "acc": round(100 * sum(ok) / len(ok), 2), "bins": bins}


def main():
    by = defaultdict(lambda: defaultdict(list))
    for l in open(sys.argv[1]):
        if l.strip():
            r = json.loads(l); by[r["bench"]][r["id"]].append(r)
    out = {}
    for b in sorted(by):
        ids = [i for i, rs in by[b].items() if len(rs) >= 2]
        ds = [dist(by[b][i]) for i in ids]; gold = [by[b][i][0]["gold"] for i in ids]
        raw = scores(ds, gold)
        Ts, ece_t, nll_t, ece_r, nll_r = [], [], [], [], []
        for sp in range(5):
            idx = list(range(len(ids))); random.Random(sp).shuffle(idx)
            A, Bt = idx[: len(idx) // 2], idx[len(idx) // 2:]
            best = min([x / 4 for x in range(2, 41)], key=lambda T: scores([temp(ds[j], T) for j in A], [gold[j] for j in A])["nll"])
            Ts.append(round(best, 2))
            st = scores([temp(ds[j], best) for j in Bt], [gold[j] for j in Bt]); sr = scores([ds[j] for j in Bt], [gold[j] for j in Bt])
            ece_t.append(st["ece_pct"]); nll_t.append(st["nll"]); ece_r.append(sr["ece_pct"]); nll_r.append(sr["nll"])
        # confidence when wrong vs right
        conf = [max(d.values()) for d in ds]; pred = [max(d, key=d.get) for d in ds]
        cw = [c for c, p, g in zip(conf, pred, gold) if p != g]; cr = [c for c, p, g in zip(conf, pred, gold) if p == g]
        out[b] = {"raw": raw, "temperature_scaling_holdout": {
            "T_per_split": Ts, "ece_raw": round(sum(ece_r) / 5, 2), "ece_scaled": round(sum(ece_t) / 5, 2),
            "nll_raw": round(sum(nll_r) / 5, 3), "nll_scaled": round(sum(nll_t) / 5, 3)},
            "mean_conf_when_right": round(sum(cr) / max(1, len(cr)), 3), "mean_conf_when_wrong": round(sum(cw) / max(1, len(cw)), 3),
            "share_conf_above_0.9": round(sum(c > .9 for c in conf) / len(conf), 3),
            "acc_when_conf_above_0.9": round(sum(p == g for c, p, g in zip(conf, pred, gold) if c > .9) / max(1, sum(c > .9 for c in conf)), 3)}
    json.dump(out, open(sys.argv[2], "w"), indent=2)
    for b, s in out.items():
        r = s["raw"]; t = s["temperature_scaling_holdout"]
        print(b, "acc", r["acc"], "ece", r["ece_pct"], "brier", r["brier"], "nll", r["nll"], "conf", r["mean_conf"],
              "| T", t["T_per_split"], "ece raw/scaled", t["ece_raw"], t["ece_scaled"], "nll raw/scaled", t["nll_raw"], t["nll_scaled"],
              "| conf right/wrong", s["mean_conf_when_right"], s["mean_conf_when_wrong"], "share>0.9", s["share_conf_above_0.9"], "acc>0.9", s["acc_when_conf_above_0.9"])


if __name__ == "__main__":
    main()
