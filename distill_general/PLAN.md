# GB-105 v2: How far can a large model be compressed? A distillation scaling study with a Graph/Sequence NCA student

Branch `gb105/general-distill`, status 2026-12-08, owner Julian M. Kleber. This replaces the M0 tool-labelling plan.
Julian decided the three open pilot choices on 2026-12-08 06:06 (section 12). P0 runs on his prepaid Colab A100.

## 1. Question

Main question: **how far can Qwen4-35B-A3B be compressed into a small student, and where do the returns stop?**
We distill the teacher's general next-token behaviour (not a tool-labelling task), then fine-tune on the real task (tool routing).

Sub-questions
1. Scaling: how do teacher-student KL, student perplexity and retained capability scale with student size N and distillation tokens D?
2. Architecture: NCA student vs a standard Transformer at equal non-embedding parameters (and at equal FLOPs).
3. Transfer: does distilled-then-fine-tuned beat the same architecture trained from scratch on the downstream tool task, in particular on held-out users?
4. Teacher size (optional axis): does a bigger teacher help a tiny student, or does the capacity gap hurt?

## 2. Size ladder and compression ratio

Student size = non-embedding parameters (reported separately: embedding table of a reduced 32,768-token vocabulary).
Compression ratio (CR) is reported against three teacher counts: 35B (transformer weights), 3B (active per token), 56.8B (all safetensors incl. N-gram embeddings and MTP).

| target | NCA nonemb | Transformer nonemb | CR vs 35B | CR vs 3B active | NCA GFLOP/tok fwd | Transf. GFLOP/tok fwd |
|---|---|---|---|---|---|---|
| 0.5M | 0.53M | 0.50M | 66k to 70k | 5.6k to 6.0k | 0.020 | 0.011 |
| 3M | 3.03M | 3.15M | 11.1k to 11.5k | 950 to 990 | 0.080 | 0.024 |
| 15M | 14.95M | 14.46M | 2.3k to 2.4k | 200 | 0.364 | 0.061 |
| 50M | 49.8M | 47.6M | 700 to 740 | 60 | 1.20 | 0.147 |
| 100M | 99.8M | 99.7M | 350 | 30 | 2.39 | 0.264 |

(`size_table.py`, exact counts from the code.) The NCA applies tied weights K=12 times, so it costs 3 to 9 times more FLOPs per token than a Transformer with the same parameter count. We therefore report both "equal params" and "equal FLOPs" comparisons (equal FLOPs means a larger Transformer, 2 to 3 extra points on the ladder).
The paper's tool-router GNCA (50.9k trained params) sits two orders of magnitude below the ladder's smallest rung. 0.5M is the first rung where a language model is even conceivable.

## 3. Method

**Tokenizer.** Qwen4 uses the Qwen3.5 BPE vocabulary (verified: identical ids for a code/text sample, vocab differs only by 7 special tokens, 248,077 vs 248,070). Student vocab = 32,768 most frequent teacher ids over the corpus, everything else maps to UNK, teacher probability mass of dropped ids is merged into UNK. Teacher ids stay aligned, so no re-tokenisation of teacher outputs.

**Student models** (`models.py`, causality unit-tested).
- CausalNCA: one cell per token, fixed observation from the embedding, hidden state updated K=12 times by one tied gated residual rule (W2 zero-init, as in the paper), perception = identity, causal local mean (radius 3), difference, causal cumulative mean. This is the sequence version of the paper's tree GNCA. A true graph variant (cells with learned or syntactic edges) is a P1 option, not P0.
- TransformerLM: pre-LN GPT, tied embeddings, learned positions.

**Stage 1 (general distillation).** Token-level KL on the teacher's top-16 logprobs plus one tail-mass outcome (`kd.py`, unit-tested to equal exact KL on full support). Data: broad permissive corpus (`corpus_manifest.json`): web, code, math, tool traces (train splits only), 30% teacher-generated instruction/response (sequence-level KD). Context 512.

**Stage 2 (task).** Fine-tune the whole student plus a 13-way head on gold tool decisions (API-Bank, Hermes/`curated`, later BFCL, ToolBench), early stopping on val, LR chosen per arm on val, 3 seeds. Test = official test split and `hermes_ood` (held-out users).

**Arms (all at the same architecture and size).**
- A: from scratch, stage 2 only.
- B: stage 1 with plain next-token CE on the same corpus (no teacher), then stage 2. Isolates what the teacher adds beyond more pretraining.
- C: stage 1 with KD, then stage 2. Primary arm.
- D: stage 1 with KD+CE mix (alpha 0.5), then stage 2 (P1 only).
- E: KD plus hidden-state matching (ablation), then stage 2.
- Extra baselines: MLP of equal size on the existing features, the paper's GBM baseline, the paper's 50.9k-param GNCA (reference points for Stage 2 only).

**Hidden-state matching (ablation, approved by Julian 2026-12-08).** Julian explicitly chose to add it for this study, which
overrides the 2026-11-23 default (logits only) here. The logits-only KD arm stays primary. Ablation arm E = KD plus
beta x (1 - cosine) between a learned linear projection of the student's final hidden state and the teacher's final-layer
hidden state, random-projected to 256 dimensions (fixed Gaussian matrix, seed 105, Johnson-Lindenstrauss) on the first
4,096 training sequences (2.1M tokens). Weights are never copied.

## 4. Measures

- Teacher-student KL on held-out text (top-16 plus tail), student perplexity, teacher perplexity from stored logprobs (teacher is the floor).
- Retained capability R = (student score - chance) / (teacher score - chance) on a cheap suite run for the teacher too: tool-call accuracy (stage 2 benchmarks), a 1,000-item MMLU subset, a HellaSwag subset, a small code-completion likelihood probe. Items are 13-gram filtered out of the corpus.
- Downstream: stage-2 top-1 with 95% CI by paired bootstrap over test rows (`compare_stage2.py`), also macro-F1 and held-out-user accuracy.
- Compression curve: R and KL against student size, against CR, against D, per architecture.

**Scaling fit.** L(N, D) = E + A/N^alpha + B/D^beta on held-out KL, fitted over the ladder x token budgets (25%, 50%, 100% of each size's budget gives D variation inside one run via checkpoints). Report alpha, beta, E, and the extrapolated size at which student KL reaches a chosen fraction of the gap. Cite distillation-scaling-law and capacity-gap literature (e.g. teacher-assistant distillation) only as context. We do not assume their exponents transfer to NCA.

**Teacher-size axis (optional, P1).** Qwen3.5-0.8B, 2B, 4B, 9B, 27B share the BPE, so they are drop-in teachers on the same corpus. Plot student KL-to-own-teacher and downstream score against teacher size at fixed student (3M and 15M). Tests the capacity gap hypothesis (H4).

## 4b. Corpus (P0) and licence review

Julian decided (2026-12-08) that the corpus also includes German text and tool traces. Every source was checked on its
dataset card at the pinned revision. We train on the data and do not redistribute it; only manifests, hashes and code are
published. Benchmarks used for evaluation are never in the corpus.

| Source (revision) | P0 tokens | Licence | Use and notes |
|---|---|---|---|
| HuggingFaceFW/fineweb-edu, sample-10BT (87f09149ef47) | 14.0M | ODC-By 1.0, Common Crawl terms of use | English web. Attribution in the paper |
| HuggingFaceFW/fineweb-2, deu_Latn (af9c13333eb9) | 7.5M | ODC-By 1.0, Common Crawl terms of use | German web |
| codeparrot/github-code-clean (c48d40f9e70f) | 6.0M | card Apache-2.0, files keep their own licence | only rows whose per-file licence is MIT, Apache-2.0, BSD-2/3 or ISC. GPL, LGPL, MPL, AGPL rows dropped |
| open-web-math/open-web-math (fde8ef8de230) | 3.5M | ODC-By 1.0 (README) | math web text |
| lambda/hermes-agent-reasoning-traces (b92885e4f016) | 4.0M | Apache-2.0 | agent tool traces generated with Kimi K2 (modified MIT) and GLM-5.1 (MIT). Neither forbids training on outputs. All sessions of the curated stage-2 split (DJLougen/hermes-agent-traces-filtered) excluded |
| glaiveai/glaive-function-calling-v2 (e7f4b6456019) | 2.0M | Apache-2.0 | function-calling dialogues |
| NousResearch/hermes-function-calling-v1 (dae3e1d28cfb) | 1.0M | Apache-2.0 | function-calling dialogues. Residual risk: parts may have been generated with closed models whose terms bind the dataset authors, not us. Recorded, kept |
| OpenAssistant/oasst2 prompts, en and de (179dd21fc551) | prompts only | Apache-2.0 | human-written prompts (incl. German) for teacher generation |
| HuggingFaceH4/ultrachat_200k prompts (8049631c405a) | prompts only | MIT | prompts only, the original ChatGPT answers are not used |
| Teacher generations (Qwen4-35B-A3B) | about 12M | Apache-2.0 model, no output restriction | sequence-level KD data |
| bigcode/self-oss-instruct-sc2-exec-filter-50k | 0 (dropped) | ODC-By 1.0, but generated by StarCoder2 under BigCode OpenRAIL-M | **excluded**: OpenRAIL-M counts models trained on its outputs to perform similarly ("distillation") as derivatives that inherit its use restrictions |
| Qwen/Qwen4-35B-A3B-FP8 and Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE | teacher | Apache-2.0 (the W4A16 build is a declared Apache-2.0 derivative) | teacher weights, used only for inference |
| cais/mmlu, Rowan/hellaswag | eval only | MIT, MIT | 1,000 items each, seed 105 |
| Stage 2: curated Hermes split, API-Bank | task data | Apache-2.0, MIT | as in the paper |
| hermes_ood | eval only | Julian's own sessions (private) | never in any corpus, never published |

The exact token counts and sha256 of the frozen files are in `corpus_manifest.json` (written by `build_corpus.py`).

## 5. Pre-registered hypotheses and go criteria

Frozen before any teacher shard exists.
- H1 Transfer: C beats A by at least +2.0 pp top-1 on held-out users (`hermes_ood`), 95% paired-bootstrap CI excluding 0, at 2 student sizes, for at least one architecture.
- H2 Scaling: held-out KL follows a power law in N and D with R^2 >= 0.9 on the fitted points; alpha > 0.
- H3 Architecture: Transformer reaches lower perplexity than NCA at equal non-embedding params. An NCA claim needs +2 pp downstream held-out-user advantage over the Transformer at equal FLOPs, otherwise we report NCA as not better.
- H4 Capacity gap: for the 3M and 15M students, the largest teacher (27B or 35B) does not beat the 4B to 9B teacher downstream by a margin whose 95% CI excludes 0 (so bigger is not automatically better for a tiny student).
- H5 Floor: students <= 15M retain below 10% (R) on MMLU and HellaSwag subsets. Their useful signal is perplexity, KL and tool tasks.
- H6 Attribution: C beats B by at least +1 pp (same CI rule). If only C > A holds but not C > B, the gain is pretraining, not the teacher.

Go for P1 when the pipeline is valid (teacher top-16 plus tail covers >= 90% mass on held-out text, KL decreases monotonically with tokens in all four P0 runs) AND H1 holds at P0's 15M or 3M rung for at least one architecture. "Partial go" (Transformer yes, NCA no): continue the scaling study with both and state the NCA result as negative. No-go: no arm C > A in P0 at either size, which means distillation does not help at this scale and the study becomes a negative-result note.
Stopping rule for P1: stop a rung when its KL curve improves less than 2% over the last 25% of its tokens.

## 6. Token budgets

| student | tokens D | note |
|---|---|---|
| 0.5M | 100M | |
| 3M | 300M | |
| 15M | 600M | |
| 50M | 1.0B | |
| 100M | 1.5B | |

One teacher corpus of 1.5B tokens is shared by prefix (smaller students use the first D tokens). P0 uses the first 50M. Storage: ~96 bytes/token at top-16 (about 48 with top-8), so 50M = 4.8 GB, 1.5B = 144 GB (engine external disk has 123 GB free, so P1 shards for the largest rungs go to Hetzner object storage or use top-8).

## 7. Teacher compute: what is feasible

Measured on munenori (Arno, 1 llama.cpp slot, GGUF Q4, context 131072): ~39 tok/s generation, ~1,050 tok/s prompt processing. The current server returns top-k logprobs only for generated tokens: I tested and `echo` returns no prompt logprobs (mainline lacks it, open llama.cpp PRs). So the cheap prompt-scoring route does not exist there.

| Route | Tokens/day | 1 day | 3 days | 7 days | Verdict |
|---|---|---|---|---|---|
| munenori as is, generation only (140k tok/h) | 3.4M | 3.4M | 10M | 24M | too small for P0 (needs 50M). Gives only sequence-level KD data |
| munenori second instance built from a prompt-logprob PR (est. 600 tok/s prompt, upper bound 1,050) | ~52M (up to 91M) | 52M | 156M | 363M | works only after Nemotron recompute ends (~11 to 12 Dec), needs Arno's machine to run a second process = his OK, config on his side. I will not do it unasked |
| rented H100/H200, vLLM FP8 prompt_logprobs (assumed 5k to 15k tok/s, UNVERIFIED) | 430M to 1.3B | 430M | 1.3B | n/a | P0 50M about 1 to 3 h, about $3 to 9 compute plus setup. Full 1.5B corpus about 28 to 83 h, about $55 to 250 |

Weights and licence: `Qwen/Qwen4-35B-A3B` and `-FP8`, Apache-2.0 (verified on the model card), safetensors 56.8 GB total, FP8 checkpoint 39.7 GB plus 20.5 GB N-gram table that lives in host RAM, so the rented machine needs at least 64 GB RAM and a vLLM >= 0.36 image (`vllm/vllm-openai:qwen4`), H100/H200/B200 class. Distilling from Apache-2.0 weights into our own student is permitted. Teacher-axis models (Qwen3.5 family) are also Apache-2.0 (check each card before use).

Cost per completed run, as Julian prefers: the H100 is chosen over an A100 or L40S when tokens per dollar is higher. This must be confirmed with one 10-minute benchmark on the rented box before the long job. Vast.ai is Julian's chosen provider, but there is no payment method on the account and no confirmed spend cap yet, so I cannot rent. Julian has to approve the cap (decision 1).

Conflict check with the electrochemistry research: I found no rented-GPU electrochem job in the journals. Electrochem, DenoiseOpt and BFCL work run on the engine 3060, which a rented GPU never touches. The engine GPU currently shows another job (33% utilisation, 704 MiB), so the student smoke tests ran on CPU and Stage 1/2 for P0 will queue behind that job (nice, no pre-emption). Please let the Researcher confirm no echem job is planned for a rented GPU before the first rental.

## 8. Student training compute (estimates, not measured)

FLOPs = 3 x forward x tokens, effective 5 TFLOP/s on the 3060, 150 TFLOP/s on an H100 (`budget.py`).

| student | tokens | NCA 3060 h | NCA H100 h | Transformer 3060 h | Transformer H100 h |
|---|---|---|---|---|---|
| 0.5M | 100M | 0.3 | 0.01 | 0.2 | 0.01 |
| 3M | 300M | 4.0 | 0.13 | 1.2 | 0.04 |
| 15M | 600M | 36 | 1.2 | 6.1 | 0.2 |
| 50M | 1.0B | 199 | 6.6 | 25 | 0.8 |
| 100M | 1.5B | 598 | 20 | 66 | 2.2 |
| total | | 35 d | 28 h | 4.1 d | 3.3 h |

Measured on the engine RTX 3060 (2026-12-08, bf16 autocast, micro-batch 8 x 4, 32k vocab, real shard format):
NCA 3M 29.0k tok/s, Transformer 3M 57.0k tok/s, NCA 15M 12.2k tok/s, Transformer 15M 41.4k tok/s. So 50M distillation
tokens take 29, 15, 68 and 20 minutes. That is 2 to 6 times faster than the FLOP estimate above.

The 3060 covers every rung up to 15M and all Transformers. NCA 50M and 100M need a rented GPU (about 27 H100-hours, about $60 to 80), or the 3060 for weeks. If the NCA is too slow per token at those sizes, a cheaper variant (K=6, wider) is the fallback.

## 9. Pilot P0 (running from 2026-12-08)

- Teacher: Qwen4-35B-A3B-FP8, 50M tokens of top-16 logprobs (45M train, 5M val), corpus mix from `corpus_manifest.json`, 30% teacher-generated.
- Students: 3M and 15M, each as NCA and Transformer (4 models), arms KD and CE-pretrain, plus scratch.
- Stage 2: API-Bank and Hermes (`curated`, plus `hermes_ood`), 3 seeds, paired bootstrap. Pre-registered budget: a seeded
  subsample of at most 6,000 training rows (seed 105, identical for every arm), the last 192 tokens of each decision
  context, LR chosen on val from {3e-4, 1e-3, 3e-3} with 2 epochs, then 4 epochs per seed, best val epoch kept.
- Cost: teacher about $3 to 9 on a rented H100 (or about 1 day of a PR-built munenori instance after 12 Dec), students about 12 engine-3060 hours for all four models and both pretraining modes, stage 2 minutes each.
- Launcher: `run_p0.sh` refuses to run without shards. Extraction: `extract_vllm.py` (written against the vLLM API, untested without a GPU host), `extract_llamacpp_gen.py` (scaffold, parser unit-tested, deliberately not wired up).
- Smoke tests done: models causal at 3M for both archs, KD loss equals exact KL, synthetic-teacher end to end on CPU (held-out KL 1.4 to 1.5 down to 2e-4 for both archs), stage 2 end to end on API-Bank with a from-scratch Transformer (val 58.4%, test 51.8%, one epoch, only to prove the path).

## 10. Honest assessment and risks

- Expect little general capability below 15M. A 3M model cannot "contain" a 35B model. H5 predicts near-chance on MMLU/HellaSwag for the small rungs, so the curve's information comes from KL and perplexity there. The compression story is about where retained capability starts to rise, likely at 50M to 100M or beyond, which may be outside what the 3060 reaches.
- NCA is a local, iterated map with a cumulative mean. Long-range and in-context behaviour is structurally limited. At equal params it is also 3 to 9 times more compute per token than a Transformer. A negative NCA result against the Transformer is plausible and would still be a valid finding.
- Top-16 plus tail truncates the teacher distribution, a known loss of dark knowledge. The tail mass term bounds it. Vocabulary reduction to 32k loses rare tokens and non-English text (German matters for Julian's use). German share of the corpus is a P1 decision.
- Quantised teacher: on munenori it is Q4, on vLLM FP8. KL to the FP8 teacher is not identical to the BF16 teacher. We report which one.
- Held-out-user generalisation of the downstream task was already hard (the paper's GBM and GNCA lose 11.8 to 14.4 pp OOD). The +2 pp criterion is deliberately demanding.
- Data leakage: 13-gram filter against evaluation items and exclusion of every stage-0 val/test and `hermes_ood` row from the corpus.

## 11. Side results from M0 (kept)

Qwen4 as a direct tool labeller is at or below the majority baseline on 3 of 4 benchmarks, and soft-label-only students match the teacher but not gold. This does not gate P0 any more. Held-out users (`hermes_ood`, 500 decisions, finished 2026-12-08): Qwen4 top-1 45.4% (always-terminal 49.8%, diff -4.4 pp, CI -10.0..+1.0), top-3 78.8%, option-order agreement 51.4%, ECE 27.0. Everything is in `distill_m0/results/`.

## 12. Decisions (taken by Julian 2026-12-08 06:06)

1. Teacher outputs are generated on Julian's prepaid Colab A100 (prepaid units only, nothing new paid). Method: Google's
   `colab` CLI with ADC auth, the same method the echem worker uses. The job queues while an echem runtime is active and
   never pre-empts or disconnects it. Checkpoint choice: on an 80 GB A100 the official FP8 checkpoint if vLLM's Ampere
   path loads it, otherwise (and always on 40 GB) Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE (INT4 routed experts, FP8 n-gram
   table, rest BF16). Recorded quality impact from its card: mean NLL 0.979 vs 0.987 for FP8 on 885 tokens, top-1
   next-token agreement with FP8 92.7%. We report which teacher produced which shards and measure top-16 mass coverage.
   Shards are downloaded to the box every few minutes, mirrored to the engine (~/nca_data_e1/gb105_teacher) and backed up
   offsite by the engine's restic job (two Hetzner repositories).
2. Hidden-state matching is added as ablation arm E (section 3). Logits-only KD stays primary.
3. The corpus includes German text and tool traces, with the licence review in section 4b.
