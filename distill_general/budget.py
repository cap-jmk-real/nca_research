"""Token and compute budget for the scaling study. Assumptions are explicit and printed; all rates are ESTIMATES, not measurements."""
import json, subprocess, sys
sizes = {0.5e6: 100e6, 3e6: 300e6, 15e6: 600e6, 50e6: 1000e6, 100e6: 1500e6}      # student non-emb params -> distillation tokens
T_STUB = dict(gen_munenori=39 * 3600, echo_munenori_pr=1050 * 3600 * 0.6)       # tok/h (gen measured 39 tok/s; echo is an upper-bound x0.6 derate)
RATE = {"3060_bf16_eff": 5e12, "H100_bf16_eff": 150e12}                          # effective FLOP/s assumptions (~25% / ~15-20% utilisation)
out = subprocess.check_output([sys.executable, __file__.rsplit("/", 1)[0] + "/size_table.py", "32768"]).decode().splitlines()
rows = [json.loads(l) for l in out]
print("size  arch         nonemb  tokens  trainFLOP   3060_h   H100_h")
tot = {"nca": 0.0, "transformer": 0.0}
for r in rows:
    D = sizes[r["target"]]; fl = 3 * r["gflops_tok"] * 1e9 * D               # fwd+bwd ~ 3x fwd
    tot[r["kind"]] += fl
    print(f"{r['target']/1e6:>5.1f}M {r['kind']:<12} {r['non_embedding']/1e6:>6.1f}M {D/1e6:>6.0f}M {fl:9.2e} {fl/RATE['3060_bf16_eff']/3600:8.1f} {fl/RATE['H100_bf16_eff']/3600:8.2f}")
for k, v in tot.items():
    print(f"TOTAL {k}: {v:.2e} FLOP  3060 {v/RATE['3060_bf16_eff']/86400:.1f} d  H100 {v/RATE['H100_bf16_eff']/3600:.1f} h")
print("teacher corpus needed (max over sizes, shared by prefix):", max(sizes.values()) / 1e6, "M tokens")
for name, tph in T_STUB.items():
    print(name, f"{tph/1e3:.0f}k tok/h ->", {d: f"{tph*24*d/1e6:.1f}M" for d in (1, 3, 7)}, "tokens in d days")
