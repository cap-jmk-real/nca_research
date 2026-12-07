# GB-105 M0: Qwen4 teacher sanity check

Part of the distillation plan in `PLAN.md` (Milestone 0). No student is trained here.

1. `select_decisions.py` freezes 500 test decisions per benchmark (2000 total, seeded) from the paper's test splits before any teacher call.
2. `label_m0.py` asks Qwen4 (llama.cpp server, OpenAI-style API, one slot) for the next tool as a lettered option, 2 option permutations per decision, and stores first-token top-20 logprobs over the option letters. One request at a time, resumable, append-only.
3. `analyze_m0.py` reports teacher top-1, top-3, macro-F1 vs gold, against the majority class and "always terminal", with paired-bootstrap CIs, permutation agreement, ECE and position bias, per source.

The prompt matches `stage0/score_teachers.py` so the numbers are comparable with the paper's zero-shot teachers.
Run: `NCA_DATA_ROOT=... distill_m0/run_m0.sh` (env `TEACHER_URL`, `TEACHER_MODEL`). Stop: `touch $WORK/STOP`. Status: `$WORK/STATUS.json`.
Decision text stays on the data root. Only ids, gold labels and teacher logprobs are committed. No secrets.
