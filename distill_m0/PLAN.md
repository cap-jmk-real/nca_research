# GB-105: Distilling Qwen4 into a Graph NCA that generalizes

Experiment plan only. Nothing has been trained and no heavy job was started.
Status: draft for Julian's review, 2026-12-07 (Europe/Berlin).

Labels used below:
- **[paper]** taken from the NCA paper source (`cap-jmk-real/nca_research`, `paper/main.tex` and `paper/generated/*.tex`, branch `research/rigour-novelty-1110`, local checkout `/workspace/nca_rig`).
- **[measured]** checked today on munenori with two or three single, light requests.
- **[assumption]** my estimate, to be confirmed by the pilot.

---

## 0. Sources and a naming note

- aiXiv id `aixiv.261101.000002`. The title "Dual-System Graph Neural Cellular Automata for Autonomous Tool Dispatch and Schema Pruning" belongs to the early versions (v1.x, submitted 2026-11-01/02). "NCA v1.4" is aiXiv version 1.4 of the same paper, not a separate model. The public aiXiv page now shows the current title "Micro-Routing with Graph Neural Cellular Automata for Sub-Millisecond Agent Tool Selection". Zenodo v1.0.0: DOI 10.5281/zenodo.24708728.
- "Dual-System" means: the GNCA is a fast System-1 router, and uncertain turns are handed off (escalated) to a large LLM as System-2.
- The GitHub profile README still lists "68.07% Top-1" for this paper. That number does not appear in the current paper. The early versions reported a Hermes meta-topology number (65.33%) that the repo marks as "provenance only, not reproduced". The plan below uses only the current, 5-seed numbers. **The README number should be checked separately.**
- "Schema pruning" was part of the v1.x framing. The current architecture has no trained schema-pruning head. The PyTorch module contains an argument head and an abstain gate, but they get no gradient. So schema pruning is a new head in this plan, not something to reuse.

## 1. Which variant was best, and what it is

### 1.1 Result
The **tree-topology GNCA** (the paper's primary model, Algorithm 1) is the best NCA variant overall. Test top-1 accuracy in %, mean over 5 seeds, equal-budget HPO **[paper]**:

| Benchmark | tree GNCA | learned-topology GNCA ("meta") | HistGB | MLP | Transformer | majority |
|---|---|---|---|---|---|---|
| Hermes traces | 69.31 | 69.52 | 69.36 | 69.90 | 69.93 | 52.86 |
| BFCL | 77.17 | 76.27 | 78.70 | 78.50 | 76.85 | 56.07 |
| ToolBench | 76.35 | 75.59 | 75.97 | 74.50 | 75.59 | 36.26 |
| API-Bank | 87.16 | 86.38 | 85.47 | 85.88 | 85.42 | 33.54 |

To be honest about what this means: the paper shows the tree GNCA is **competitive, not more accurate**. Pooled against HistGradientBoosting the difference is +0.10 pp (95% CI −1.05 to +1.25). It is ahead of k-NN retrieval by +2.21 pp. On held-out private Hermes sessions **every model loses 11.8 to 14.4 pp** (GNCA: −12.7 pp). The ablations (gate, Laplacian block, weight tying, row normalisation) have no detectable effect on accuracy. Inference takes 0.56 ms per turn on one CPU thread. The featuriser adds 7.65 ms. In the BFCL v4 end-to-end check, using the GNCA as a respond gate did **not** help and lowered multi-turn accuracy. For escalation, predictive entropy works better than the step-norm score.

This matters for GB-105 because the current model does not generalize better than the baselines. The OOD gap (about 13 pp) is the thing a distillation project would have to shrink.

### 1.2 Architecture of the tree GNCA **[paper]**
- **Graph:** V = 5 cells. Cell 0 holds the goal. Cells 1 to 4 hold the last four tool steps (tool + result), right-aligned. The topology is a fixed call tree (cell i links to parent ⌊(i−1)/2⌋, plus self-loops). The operator is row-normalised: A = Q⁻¹S.
- **Observation per cell (D = 146):**
  - 128 TF-IDF/truncated-SVD channels, fitted per benchmark and seed on the training goals
  - 4 scalars (position or step count, log result length, error flag, active flag or goal length)
  - 13-way tool one-hot
  - 1 occupancy mask
- **Hidden state:** H = 16 per cell, zero-initialised. Full cell vector D_cell = 162.
- **Perception:** p_i = [x_i, (Ax)_i, ((A−I)x)_i], 486 dimensions. x_i = [o_i ; h_i + e_n]. The observation is re-read at every step, and e_n is a learned step embedding.
- **Update:** [δ; g] = W₂ ReLU(W₁ p + b₁) with W₁ of size 96×486 and W₂ of size 32×96, where W₂ is zero-initialised. Then h ← h + σ(g) ⊙ δ. The weights are tied across cells and steps. There is no stochastic masking and no halting.
- **Steps:** K = 4 (primary). A K = 8 variant also exists.
- **Readout:** softmax over the 13 tools, read from vec(h^(K)) (5×16 → 13).
- **Parameters:** 50,941 trained (W₁+b₁ 46,752, W₂ 3,072, step embeddings 64, tool head 1,053). With the untrained auxiliary heads the total is 59,182. The learned-topology variant has 59,207. Compute is about 2.0 MFLOPs per turn.
- **Loss:** cross-entropy on the hard next-tool label only. The task is a closed 13-class next-tool prediction. Arguments are left to the downstream LLM.

## 2. Distillation design

### 2.1 Teacher (**[measured]** unless marked)
- `Qwen4-35B-A3B`: MoE with 35B total and about 3B active parameters, 256 experts with 8 active. It runs as GGUF UD-Q4_K_XL in llama.cpp b13033 (HIP, gfx1151) on munenori `10.63.81.100:8084`.
- Server configuration: **1 slot** (`total_slots = 1`), n_ctx 131072.
- The OpenAI-style endpoint returns **`logprobs` + `top_logprobs`** (tested with top-5).
- Prompt processing runs at about **1,040 to 1,100 tok/s**, and prefix caching works (`cache_n` reuse). Generation runs at about 39 tok/s (serving journal). The PP figure was measured while other munenori jobs may have been running.
- Constraint from the nca_research workstream rules: **teacher logit or prediction distillation is allowed. Hidden-state or weight copying is not.** This rules out feature or attention-map distillation from Qwen4 internals. It also fits the llama.cpp setup, which only exposes top-k logprobs.

### 2.2 What "the whole model" can mean here
A model with about 3B active and 35B total parameters cannot be compressed into an NCA with 10⁴ to 10⁸ parameters and keep its general language and reasoning ability. Parameter-matched Transformers of that size don't manage it either. Distillation transfers the teacher's *function on the training distribution*. It does not transfer capacity. So the plan uses a testable definition of generalization in **four levels**, and all of them are measured:

- **G1, unseen tools:** tool names and schemas never seen in training.
- **G2, unseen benchmarks/domains:** leave-one-benchmark-out.
- **G3, unseen users/sessions:** the existing private Hermes OOD split.
- **G4, unseen decision types:** for example, train on tool choice and test on respond-vs-act or field pruning in new domains.

"Whole-model" general language ability is kept as an **optional exploratory track (Track B)** with a parameter-matched Transformer control. It is not the main goal.

### 2.3 Options

| Option | What is distilled | Fit with capacity gap | Fit with generalization goal | Verdict |
|---|---|---|---|---|
| (a) Sequence-level, many tasks | Qwen4's generated text, per-token top-k logprobs, into an NCA language model | Poor. A 10 to 100M parameter NCA-LM is data-starved on what munenori can generate (see §6) and would at best be a weak small LM. The gap is largest here | Tests "whole model" directly, but the most likely result is "worse than a same-size Transformer" | Track B only, small exploratory pilot |
| (b) Logit distillation over a fixed action space | Soft targets over the 13 tools (+ respond/escalate) | Good. The output space is small | Weak for G1. A closed 13-class head cannot represent new tools, so generalization stays limited to the trained vocabulary | Component of (c), not enough alone |
| (c) Hybrid: frozen small encoder + scaled GNCA core + open action space, distilled with soft targets | Qwen4's distributions over *candidate* actions given as cells (tools, schema fields, respond/escalate) | Good. The NCA does the relational reasoning over the trace and candidates, and the encoder supplies semantics the TF-IDF basis cannot | Strongest. Scoring candidate cells makes unseen tools representable (G1), and the shared encoder removes the per-benchmark TF-IDF basis, a likely cause of the G2/G3 drop | **Recommended** |

### 2.4 Recommendation: (c), with (b)-style soft targets over an open candidate set
Changes to the architecture, each one kept as an ablation:

1. **Encoder.** Replace the per-benchmark TF-IDF/SVD channels with a **frozen** small pretrained text encoder. Candidates: a ≤0.6B embedding model, or a small sentence encoder of about 30 to 100M parameters that runs on CPU. Embeddings are precomputed once. Nemotron-embed on :8085 stays untouched. **[assumption]** The specific model is chosen in the pilot by license and speed.
2. **Graph.** Extend the 5-cell trace graph with:
   - **tool cells**, one per candidate tool, holding the embedded name + description + schema
   - **field cells**, one per schema parameter, as children of their tool cell
   - an **action cell** for respond/escalate

   The trace part keeps the tree operator. Tool cells connect to the goal cell and the most recent step. Field cells connect to their tool. The operator stays row-normalised and fixed per graph.
3. **Heads.**
   - **Tool scoring:** a score per tool cell from its final hidden state, with a softmax over the candidates present. This makes the vocabulary open.
   - **Field keep/prune:** a sigmoid per field cell. This is the v1.x "schema pruning", now actually trained.
   - **Respond vs act** on the action cell.
   - **Escalation:** optional head trained to predict student-teacher disagreement. It is compared against plain entropy, which is the paper's current recommendation.
4. **Core unchanged in spirit:** tied gated residual update, re-injected observation, zero-init W₂. This keeps the NCA identity and the formal results (locality, receptive fields). A learned per-input attention operator would turn the model into a GAT. It appears only as a labelled control, not as "the NCA".

Why this choice: it puts the student's limited capacity on what the teacher can provide and the NCA can represent, namely *relational decisions over a structured context*. It keeps the hand-off to Qwen4 for everything else, which is the Dual-System idea. And it makes generalization to new tools structurally possible, which the current model cannot do at all.

## 3. Teacher data generation

### 3.1 Principle
Diversity of decisions matters more than volume of text. The splits are frozen **before** any teacher call, and held-out domains and tool families are never shown to the teacher during training-data generation.

### 3.2 Sources (license check before use)
- Existing four benchmarks, train splits only: Hermes traces (`DJLougen/hermes-agent-traces-filtered`), BFCL, ToolBench, API-Bank. These already have featurisers and manifests in `nca_research/stage0`.
- Additional public function-calling corpora for breadth. **License to be checked per dataset [assumption]**: xLAM/APIGen function-calling 60k, Glaive function-calling v2, ToolACE, τ-bench tasks, Nexus function-calling. Non-commercial datasets need Julian's OK.
- **Synthetic tasks from Qwen4 itself (self-instruct):** Qwen4 writes new tool schemas and multi-step goals across a domain grid (files/code, data/SQL, web/search, calendar/email, finance, devops, science, office docs, shopping, health admin, and so on). Held-out domains are excluded from this grid.
- **Perturbation augmentation, no teacher cost:** rename tools to random identifiers, paraphrase descriptions, shuffle candidate order, add distractor tools, drop fields. This forces the student to use schema semantics rather than memorised IDs.

### 3.3 Labelling procedure (per decision)
1. Build the decision context: goal, last ≤4 steps with results, and the candidate tools with schemas.
2. **Option scoring:** prompt Qwen4 with thinking disabled and lettered options, then read `top_logprobs` on the answer token and renormalise over the valid letters. Each decision is scored under **two option permutations** and averaged, to remove position bias. Disagreement between the permutations is logged as a teacher-uncertainty signal.
3. **Field pruning:** one extra scoring call per decision asks keep/drop per field (Yes/No logprobs, batched in one prompt where possible).
4. **Optional rollouts** for synthetic tasks: Qwen4 runs the task in a simulated tool environment, and its own steps become new trace contexts. This costs generation tokens (39 tok/s), so it is used sparingly.

### 3.4 Format
JSONL, one decision per line:
- `context` (goal, steps, candidates with schemas)
- `teacher_probs` (per candidate, per permutation and averaged)
- `teacher_argmax`
- `field_probs`
- `gold_label` (where the benchmark has one)
- `split`, `domain`, `tool_family`
- `prompt_template_sha`, `teacher_gguf_sha256`, `llama_build`, `seed`, `timestamp`

Raw teacher outputs are stored as written and never overwritten. Data goes to the research data root under engine's external disk (never the system disk), with the usual dual backup (local + encrypted Hetzner), and the scripts go to git. No secrets in the repo.

### 3.5 Volume
- Pilot: 10k to 20k decisions.
- Full: 100k to 200k decisions, about half from real benchmarks and public corpora and half synthetic, × the perturbation augmentation.

## 4. Training setup

### 4.1 Losses
- Tool choice: L_tool = α · τ² · KL(p_T^τ ‖ p_S^τ) + (1−α) · CE(y_gold). The CE term applies only where a gold label exists. α ∈ {0.5, 0.7, 0.9} and τ ∈ {1, 2, 4} are tuned on in-distribution validation only. Because llama.cpp returns only top-k logprobs, the teacher distribution is renormalised over the candidate letters, and candidates outside the top-k get a small floor ε.
- Field pruning: BCE with the teacher's soft keep probability as target.
- Respond/act: KL on the binary teacher distribution.
- Total: weighted sum. Weights fixed a priori (1, 0.5, 0.5) and only revisited if one task dominates.

### 4.2 How NCA steps interact with the target
- **Deep supervision ("anytime" readout):** the heads are applied at every step n ≥ K_min, with loss weights rising towards K. This gives a usable early exit and a principled step-wise confidence.
- **Random depth in training:** K ∼ U[K_min, K_max] (for example 4 to 16). The model is evaluated at fixed K and beyond K_max, to check stability. This follows growing-NCA practice. Because the weights are tied, parameters do not grow with K.
- Report accuracy vs K and the Jacobian/step-norm behaviour, so it ties back to the paper's formal section without claiming certification.

### 4.3 Optimisation
- AdamW, lr 1e-3 (small tiers) to 3e-4 (large tiers), weight decay 0.01 to 0.05
- cosine schedule with 3% warmup, grad-clip 1.0, batch 256 to 1024, mixed precision
- early stopping on in-distribution validation KL
- equal HPO budget for every student (Optuna, as in the paper), at least 3 seeds per configuration (workstream rule), and 5 seeds for the final comparison

### 4.4 Scaling the NCA (capacity tiers) **[assumption, sizes approximate]**

Sizes assume a ~384-dimensional frozen encoder plus ~20 scalar/flag channels per cell, so D_cell ≈ 400 + H. Most parameters sit in W₁ (D_mid × 3·D_cell).

| Tier | H (hidden/cell) | D_mid | K | Cells (typical) | Trainable NCA params | Notes |
|---|---|---|---|---|---|---|
| T0 (paper) | 16 | 96 | 4 | 5 | 51k | baseline, TF-IDF features |
| T1 | 64 | 256 | 8 | 5 + tools + fields (~20 to 60) | ~0.5M | + frozen encoder |
| T2 | 256 | 1024 | 8 to 16 | ~20 to 60 | ~2.5 to 3M | multi-channel perception |
| T3 | 512 | 4096 | 16 | ~20 to 60 | ~15M | only if T1→T2 shows held-out gains |

The frozen encoder's parameters are reported separately and are not counted as NCA capacity. Scaling stops as soon as held-out (G1/G2) accuracy stops improving from one tier to the next.

### 4.5 Students compared (same data, same distillation loss, matched parameters)
- GNCA (tree), GNCA (learned topology)
- untied GNN (same operator)
- MLP and small Transformer over the same cells
- HistGB on pooled features (hard labels and soft-label regression)
- "always terminal" baseline (Julian's rule), majority class, k-NN

## 5. Generalization evaluation

### 5.1 Held-out partitions, frozen before any teacher call
- **G1 unseen tools:** 20% of tool families (by name and schema cluster) are held out across all sources.
- **G2 leave-one-benchmark-out:** train on 3 of {Hermes, BFCL, ToolBench, API-Bank} + synthetic, test on the 4th. Rotate through all four.
- **G3 unseen users:** the paper's private Hermes OOD sessions, already used, so the comparison is direct.
- **G4 unseen domains:** domains excluded from the synthetic grid.
- **In-distribution test:** the paper's existing test splits, for continuity with Table 1.

### 5.2 Metrics
- top-1 vs gold (where present), macro-F1
- **teacher agreement** (top-1 match) and KL to the teacher
- field-pruning F1 and the resulting schema token reduction
- ECE, and escalation AUROC (entropy vs learned head)
- latency per turn (model only, featuriser and encoder reported separately)
- BFCL v4 end-to-end as the agent-level check, using the existing harness, without touching the running BFCL repeats

### 5.3 Real generalization vs fit to the training set
- The **primary claim** is the held-out gap: (in-distribution accuracy − held-out accuracy). It must shrink for distilled vs hard-label training at the same student size, with 95% CIs over seeds and Holm correction across benchmarks.
- The student must beat parameter-matched non-NCA students on held-out data, or at least match them, before any "NCA generalizes" claim.
- Leakage checks: n-gram and embedding near-duplicate filtering between train and held-out contexts and tool schemas. Teacher prompts for training data never contain held-out tool names.
- Learning curves over data size (10%, 30%, 100%) and over tiers. If held-out accuracy rises with size, that indicates generalization. Gains on in-distribution data alone do not.
- **Teacher ceiling:** Qwen4's own held-out accuracy. If the student matches the teacher on held-out data at a fraction of the latency, that is the realistic success case.

## 6. Size and compute estimate

### 6.1 Teacher data on munenori (1 slot, PP ≈ 1,050 tok/s **[measured]**)
- One scoring call: ≈ 1.5 to 3k prompt tokens + 1 output token, so ≈ 1.5 to 3 s. Prefix caching of shared schemas lowers this.
- Per decision: 2 permutations + 1 field call ≈ **3 to 8 s [assumption]**.

| Volume | Teacher wall time (1 slot) |
|---|---|
| Milestone 0: 2,000 test decisions | ~2 to 4.5 h |
| Pilot: 15k decisions | ~12 to 33 h |
| Full: 100k decisions | ~3.5 to 9 days |
| Full: 200k decisions | ~7 to 18 days |

- Synthetic schema/task generation (output tokens at 39 tok/s): 5k tasks × ~400 tokens ≈ 14 h.
- Raising server slots (`-np 2` to `4`) could improve throughput by maybe 1.5 to 2.5× **[assumption]**. That changes the qwen4 unit config and needs Julian's OK.
- Contention: the Nemotron recompute (dokstore) runs on munenori until about 11 to 12 Dec, and Qwen4 may also serve Hermes users. Teacher jobs should run niced, pause on contention, or start after the recompute.

### 6.2 Student training (RTX 3060 12 GB on engine, or munenori ROCm if free) **[assumption]**
- Rough cost: per example, forward ≈ 2 · N_upd · V · K FLOPs, and training ≈ 3× that.
- T2 (~3M, V ≈ 40, K = 8): ≈ 6 GFLOP per training example. 150k examples × 30 epochs ≈ 2.7×10¹⁶ FLOP. At ~3 to 4 TFLOP/s effective that is **~2 to 3 h per seed**.
- T1: minutes per seed. T3 (~15M, K = 16): **~1 day per seed**.
- Full comparison (≈ 7 students × 3 tiers × 5 seeds, mostly small) ≈ **4 to 8 GPU-days**, plus HPO. Engine's 3060 is shared with BFCL repeats and CI, so this is queued via the compute queue. If that is too slow, an on-demand GPU is cheaper per completed run (Julian's cost rule). That would need his OK.
- Encoder embedding precompute: ~100k contexts + candidates with a small encoder takes ~1 to 3 h on CPU or the 3060.

### 6.3 Track B (NCA-LM, exploratory)
- Token-level distillation needs Qwen4 generations with top-k logprobs. At 39 tok/s, 10M tokens ≈ 3 days and 50M ≈ 15 days.
- A 20 to 50M parameter LM would want on the order of 0.4 to 1B tokens (≈20 tokens/param), which is 10 to 100× more than munenori can produce in weeks. Track B would therefore have to pretrain on public text with hard labels and use Qwen4 data only for a distillation stage.
- Expected outcome: weaker than a same-size Transformer, unless the NCA prior helps. This is worth testing only as a small, clearly labelled side pilot.

## 7. Risks and honest assessment

1. **The teacher may be a poor labeller for these benchmarks.** The paper found zero-shot Qwen3.5-9B at 35% top-1 on Hermes, *below* majority (52.9%), because the next tool in a human trace is partly arbitrary. If Qwen4 is similar, distilling it harms in-distribution accuracy. **Milestone 0 measures this first.** The value of the teacher would then lie only in the generalization levels where no gold labels exist (G1/G4).
2. **The encoder, not the NCA, may account for most of the gain.** Replacing TF-IDF with a pretrained encoder may help MLP and Transformer students just as much. Ablations (encoder only, encoder + distillation, NCA vs others) will attribute any gain. A result like "the NCA is as good as an MLP and much cheaper" is likely and still useful, but it is not "the NCA generalizes better".
3. **NCA-specific components may stay neutral at larger scale too**, as in the paper's ablations.
4. **Capacity gap:** at best the student matches the teacher on *routing-type decisions* in new domains. It will not reproduce open-ended reasoning or argument filling. The Dual-System hand-off stays necessary.
5. **Teacher bias:** position and format bias in option scoring (mitigated by permutations) and quantisation effects (Q4 GGUF). The teacher's quant is logged, and a small subset is re-scored if a higher-precision run becomes available.
6. **Operational risks:** munenori contention (Nemotron, Hermes), engine GPU sharing, and data licenses.

**Realistic success:** a T1/T2 GNCA (0.5 to 3M) that, on unseen tools and benchmarks, does clearly better than hard-label training (≥ 2 pp, CI excluding 0) and within a few pp of Qwen4's own held-out accuracy, at under 1 ms model latency, with entropy-based escalation catching most of the remaining errors. Matching or slightly beating parameter-matched MLP/Transformer students would be a bonus, not the expected outcome.

### 7.1 Minimal pilot before any big run
- **Milestone 0, teacher sanity (~1 day, ~2 to 5 h teacher time):**
  - Qwen4 option-scores 500 test decisions per benchmark (2,000 total).
  - Measure top-1 vs gold, calibration, position bias between permutations, and real seconds per decision.
  - *Go* if the teacher is ≥ majority and useful on at least one held-out level. Otherwise re-scope to G1/G4-only distillation.
- **Milestone 1, pilot (~1 week):**
  - 15k teacher-labelled decisions (4 benchmarks + 2k synthetic) with the leave-one-benchmark-out split
  - students: T0 GNCA (paper) and T1 GNCA with a frozen encoder vs param-matched MLP and Transformer
  - hard-label vs distilled, 3 seeds each, all on the 3060
  - **Pre-registered go criterion:** distilled T1 GNCA beats hard-label T1 GNCA on the held-out benchmark by ≥ 2 pp top-1 (CI excluding 0) and is not more than 1 pp behind the param-matched Transformer.
  - If this fails, stop and re-plan before generating 100k+ decisions or scaling to T2/T3.

## 8. Open questions for Julian

1. **Which generalization do you mean?** New tools, domains and users in agent decisions (G1 to G4, feasible), or general language and reasoning ability like Qwen4 (not reachable at NCA size, only as the small Track B side pilot)?
2. Is it OK to use Qwen4 on munenori for **days** of teacher scoring (single slot, niced, after or alongside the Nemotron recompute)? May the qwen4 unit get more parallel slots (`-np`)?
3. Training on **engine's RTX 3060** via the compute queue (slow, shared), or an **on-demand GPU** for the bigger tiers?
4. Is a **frozen pretrained encoder** in front of the NCA acceptable? It weakens a "pure NCA" claim but is likely needed for unseen tools.
5. Which extra datasets may be used, including non-commercial-license ones?
6. Should Track B (NCA language model) be included as a side pilot?
7. Where does this live? A new branch or folder in `cap-jmk-real/nca_research`, or a new repo. Is it meant as a follow-up paper (paper-review ≥ 8.5 gate) or internal R&D?
8. Should the "68.07% Top-1" on your GitHub profile README be corrected to the current paper numbers?
