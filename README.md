# BuildFromScratch

I rebuilt SmolLM2-135M and Qwen3-0.6B in PyTorch, one file per model. I loaded the same weights into my code and the Hugging Face reference, then compared the scores for every possible next token.

[Run the checks](#quickstart) · [Training studies](#qwen3-training-studies) · [Qwen3 experiments](Qwen3-0.6B/README.md) · [Study PDF](research/papers/qwen3-0.6b-study/qwen3-0.6b-study.pdf)

## Model verification

On the prompt `The capital of France is`, the largest absolute difference between the two sets of logits was **0.0** for both models in FP32 on CPU.

| Model | Walk through the code | Check the result |
|---|---|---|
| [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) | [Model](SmolLM2-134%28base%29/model_full.py) · [CPU check](SmolLM2-134%28base%29/verify.py) | [CPU and GPU comparison](SmolLM2-134%28base%29/results/comparison_with_hf.md) |
| [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base) | [Model](Qwen3-0.6B/model.py) · [CPU check](Qwen3-0.6B/verify.py) | [Five-token check and next-token IDs](Qwen3-0.6B/builds/2026-06-08_reproduce-faithful_qwen3-0.6b/results/verify.json) |

**What changes on GPU?** For SmolLM2, the largest difference in the final logits
was `4.72e-05`. The largest difference in the intermediate hidden states was
`1.95e-03` at layer 14. The Qwen3 result above covers CPU only.

The verification scripts require a difference below `1e-3` and the same top token. This allows small numerical differences on other runs.

## Qwen3 training studies

I trained Qwen3 from random weights and changed the architecture, optimiser, data and post-training recipe. The table links to the public experiment files. Lower perplexity (PPL) and fewer bits per byte (BPB) indicate better predictions on the same evaluation data.

| Study | Main observation |
| --- | --- |
| [Reproduction](Qwen3-0.6B/experiments/2026-06-16_qwen3-0.6b_eval-faithful) | The faithful model reached 28.65 validation PPL after 1.19B tokens. The released model was evaluated on a different split. |
| [Architecture and optimiser](Qwen3-0.6B/experiments/2026-06-18_qwen3-0.6b_imu1-deconfound-p1/verdict.json) | The IMU-1 bundle lowered FineWeb-Edu PPL from 28.65 to 23.52 at matched compute. |
| [Data composition](Qwen3-0.6B/experiments/2026-06-26_qwen3-0.6b_data-mix-composition/verdict.json) | A 50/50 mix retained English performance and about 84% of the gain on code. |
| [Mid-training](Qwen3-0.6B/experiments/2026-06-30_qwen3-0.6b_midtrain-anneal/verdict.json) | Changing the data mix during learning-rate decay improved code BPB by 0.272 over the control. |
| [Supervised fine-tuning](Qwen3-0.6B/experiments/2026-06-27_qwen3-0.6b_sft-3seed/reasoning_verdict.json) | On a shared evaluation set, masked and unmasked training differed by only 0.009 PPL. |
| [Reasoning with GRPO](Qwen3-0.6B/experiments/2026-07-02_qwen3-0.6b_grpo-phase2/verdict.json) | After 300 steps, pass@1 showed no clear improvement over the fine-tuned baseline. |
| [NorMuon and AdamW](Qwen3-0.6B/experiments/2026-07-05_qwen3-0.6b_scaling-persistence) | From 42M to 420M tokens, the WikiText-2 gap fell from 0.474 to 0.072 BPB. The code gap levelled off. |

<details>
<summary>1. Reproduction and evaluation splits</summary>

The faithful Qwen3-0.6B model trained from scratch reaches val PPL
**28.65** at 1.19B tokens, against **13.40** for the released Base (our own eval of it)
using **~30,000× less data** (1.19B vs 36T tokens). The implied **2.14×** ratio is
**cross-cache** — 28.65 was scored on the 1.19B run's val tail, 13.40 on the 131M run's
tail, and no same-cache score for the released model exists on disk — so read it as
indicative, not as a measured gap. The earlier 131M-token probe *is* same-cache: 46.31
vs 13.40 = **3.46×** with ~275,000× less data.

</details>

<details>
<summary>2. Architecture and optimiser controls</summary>

A three-build
experiment (faithful baseline / modernized *IMU-1* bundle / exploratory
*partial-RoPE*) applies recent 2026 papers at matched compute. The modernized
**IMU-1 bundle beat the faithful baseline by 17.9%** (FineWeb-Edu PPL **23.52 vs
28.65**); exploratory partial-RoPE **lost** (0.25 = 29.54; the 0.10 variant died
incomplete). A two-phase, single-variable, **3-seed, iso-FLOP de-confound** then
**attributed** the win to **NorMuon** + the IMU-1 architecture modules
(value-residual / layernorm-scaling / head-gating — each individually significant
on canonical BPB), with learning-rate schedule and z-loss **not** significant.
The **NorMuon axis** of that attribution was isolated at a **42M-token** budget (the
schedule / z-loss / architecture axes ran at **131M tokens per cell**), and that NorMuon
strand **fades with budget** — the ladder in §7 returns `null`: the wikitext gap falls
0.474 → 0.072, and while every rung stays individually significant, the OLS-fitted edge at
the top rung (0.0297) lands inside the 0.0368 noise floor. On code the gap plateaus at
+0.177 and its fitted edge (0.1255 vs a 0.0463 floor) is still resolved.

</details>

<details>
<summary>3. Data composition</summary>

A pretraining data-mix curve found a **50/50
mix** to be best-of-both — it keeps English while capturing ~84% of the code win.

</details>

<details>
<summary>4. Mid-training and context length</summary>

The stage was fully planned (§C27) with
two arms. A step-0 effective-context diagnostic on the base **failed the gate** —
the faithful base collapses at its own trained window (passkey accuracy **0.08 at
length 4096**), so the **context-extension** arm is held **propose-only**. The
**anneal** arm ran on-box: a low-LR 1-sqrt cooldown (2.5e-4 → 2.5e-5, ~150M tok ≈
13% of pretrain) from the faithful base on the **premium 50/50 mix** vs an
**iso-token FineWeb-Edu control**, 3 seeds each. The matched-decay control ate the
"LR-decay + more tokens" confound (control ≈ base, +0.005 code BPB) — and the
residual **data effect is real: code BPB improves +0.272 vs control (CI [+0.264,
+0.279], significant, n=3)**, ~46% of the constant-LR data-mix effect retained
under the anneal. English also moved slightly (+0.016, significant — the plan had
pre-registered a null there). A same-night RULER passkey ladder (6 rungs ×
40 paired samples, all 7 checkpoints) completed the §C25 battery: **no rung
regresses**, both arms fix the base's anomalous trained-length dip (passkey
0.03 → 0.40 at 4096), and the mix anneal **quadruples short-rung retrieval**
(0.20 → 0.82 at 512). Verdict: **win** (§C25 HARD-complete + §C18
single-variable/iso-FLOP confound check recorded in the ledger). The
post-training SFT below predates this stage and ran on the *faithful* base.

</details>

<details>
<summary>5. Supervised fine-tuning and response masking</summary>

The faithful
base was fine-tuned on ~125M math-reasoning tokens with **response-masked SFT**
(3 seeds) against a **`--no_mask` continued-pretrain control** (3 seeds) on the
*same data, budget, and config* — isolating one variable: the masking.

- Held-out reasoning PPL improves **~18% over base** (14.13 → **11.57**), and the
  fine-tune shows **no catastrophic forgetting** (wikitext-2, code, and FineWeb-Edu
  all retained within the noise floor).
- **But response-masking does *not* separate from the iso-FLOP control**
  (SFT 11.573 vs control 11.582; masked +0.009 *sig* / full-sequence −0.006 *n.s.*
  → **directional, not a win**). The reasoning gain comes from the *extra
  in-domain tokens*, which the control gets too — not from the masking.
- A naive **in-loop** metric had reported a spurious **0.68-PPL "win"**; it was an
  eval-token confound (SFT scored response-only, the control scored all-tokens).
  Re-scoring both arms on **one fixed held-out response-masked set** collapsed the
  gap to **~0.01** — a clean negative result on the attribution question, and the
  reason the iso-FLOP control existed.

</details>

<details>
<summary>6. Reasoning with verifiable rewards</summary>

A §C27 method-research pass
**pre-registered a null**: RLVR only *sharpens* solutions a base can already sample,
and at ~1% native math accuracy there is nothing to sharpen. We built the missing
**decision metric** (`math-acc-v1`: exact-match **pass@1** with Wilson CI + **pass@k**
with the Chen-2021 estimator, on decontaminated GSM8K + MATH-500) and tested it.

- **Phase-1 go/no-go** — the SFT'd base is **near the floor** (GSM8K pass@1 **1.1%** /
  pass@8 7%; MATH-500-L1–3 pass@1 **1.5%** / pass@8 10%), barely clearing the
  pre-registered GO threshold.
- **Phase-2 GRPO** (Dr.GRPO, 300 steps) — training reward stayed **flat at ~0.9%
  correct with no learning trend** (first-50 mean 0.0091 vs last-50 0.0080); gradient
  did flow (~13.5/16 groups kept by DAPO dynamic sampling, mostly on the format
  reward), but correctness never moved. The **iso-compute rejection-sampling
  control** collected **352** verifier-correct completions (~0.9% of 38,400
  rollouts) — too few for its masked-SFT pass to separate from the floor
  (nominally above on pass@8, CIs overlap); a **random-reward control** trained
  at ~0.5 mean reward (proving the pipeline works).
- **Verdict: GRPO beats neither the SFT floor nor the random-reward gate** (pass@1
  Wilson CIs overlap on both corpora) → **directional null, exactly as predicted**. This run provides no clear evidence of a reasoning gain from GRPO at this scale.

</details>

<details>
<summary>7. Scaling the NorMuon comparison</summary>

Study #2 isolated
**NorMuon** (at 42M tokens) as one strand of the IMU-1 win — note its de-confound arms were
all AdamW, so no iso-budget NorMuon-vs-architecture comparison exists. This ladder asks
whether NorMuon's **+0.474 wikitext BPB** edge over AdamW **persists or converges with budget**. At fixed
N=596M it sweeps the token budget — 42M (reused) + **168M** + **420M**, each
×{NorMuon,AdamW}×**3 seeds** — varying only `--steps`. All **12 newly-trained** cells
completed (the six 42M cells are reused from `2026-06-16_qwen3_normuon-vs-adamw`, so 18 are
scored in total); re-scored at n=3 on 2026-07-28 after the third 420M seed (one cell per
arm) landed.

- **The gap shrinks with budget, and both corpora agree.** wikitext-2
  (AdamW − NorMuon, BPB): **+0.474** [+0.443, +0.505] at 42M → **+0.126**
  [+0.089, +0.163] at 168M → **+0.072** [+0.055, +0.088] at 420M. code_py:
  **+0.502** [+0.456, +0.547] → **+0.176** [+0.137, +0.215] → **+0.177**
  [+0.131, +0.223]. OLS over log10(tokens) gives slope **−0.417** (r² 0.92) on
  wikitext and **−0.342** (r² 0.84) on code → **CONVERGES** on both.
- **Verdict: `null`** (ledger `2026-07-05_qwen3-0.6b_scaling-persistence`) — an
  early-training speedup that converges away. Note the verdict was *also* capped by
  construction: the §C25 `scaling` HARD battery is incomplete (no `log_rmse_r2`,
  `holdout_extrapolation_pctdev`, `bootstrap_forecast_ci`), so `win` was unreachable
  regardless — though the CONVERGES trend independently maps to `null` anyway.
- **What is resolved, and what isn't.** The *slope* is resolved on both corpora; the
  *edge at the top rung* is resolved on **code** but not on **wikitext**. All six
  rungs remain **nominally significant** (every CI excludes 0) — "falls within the
  noise floor" refers to the *OLS-fitted* edge at the top rung, which on wikitext is
  0.0297 against a 0.0368 floor (`edge_resolved: false`), while on code it is 0.1255
  against 0.0463 (`edge_resolved: true`). The code_py gap also does not shrink
  **monotonically**: it falls 0.502 → 0.176, then ticks up to 0.177 — flat between the
  top two rungs, a **plateau**, even though the 3-point OLS still scores `CONVERGES`
  (a negative slope carried largely by the 42M point). A disclosed **inherited confound**
  cuts the same way: both learning rates were tuned at the 42M horizon and never
  re-tuned per budget, so part of the fade may be a mis-tuned-LR artifact rather than
  true convergence. Earning more needs an 840M rung and a per-horizon LR check. This
  is a **budget** null at fixed N=596M — it says nothing about larger N.
See the [experiment evidence](Qwen3-0.6B/experiments/2026-07-05_qwen3-0.6b_scaling-persistence/c5_evidence.json) and [scoring script](Qwen3-0.6B/experiments/2026-07-05_qwen3-0.6b_scaling-persistence/score_ladder.py).

</details>

<details>
<summary>Running long experiments on the NVIDIA GB10</summary>

During the 420M-token runs, I observed temperatures of 92–94 °C, GPU throttling and system lockups. Restarting from step zero could cost 16–18 hours of work.

I added checkpoints every 100 steps for the model, both optimisers, the step counter and random-number state. A watchdog stopped the run at 90 °C or a hardware throttle signal. After the system cooled, the launcher resumed from the latest checkpoint. That limited lost progress to roughly 15 minutes per interruption on this workload.

The [run script](Qwen3-0.6B/experiments/2026-07-05_qwen3-0.6b_scaling-persistence/run_ladder.sh) records how I ran the experiment. Some automation depends on my local environment.

</details>

Browse the [experiment directories](Qwen3-0.6B/experiments) and [run notes](research/ledger/runs) for methods and logs. The research automation and FastAPI showcase run locally.

## Quickstart

From the repository root on Linux x86-64, create a CPU environment with
the versions in the [SmolLM2 CI workflow](.github/workflows/parity.yml).
Each script downloads its tokenizer and official weights on the first run.
Run Python with assertions enabled.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu \
  'torch==2.11.0+cpu' 'transformers==5.8.0' 'safetensors==0.7.0' 'accelerate==1.13.0'

python "SmolLM2-134(base)/verify.py"
python Qwen3-0.6B/verify.py
```

Check the reported maximum difference and the next-token prediction for
each model. The CI workflow runs the SmolLM2 check.

### Optional SmolLM2 tests and experiments

Install the extra [project dependencies](SmolLM2-134%28base%29/pyproject.toml)
in the same environment, then switch to the SmolLM2 directory.

```bash
python -m pip install 'pytest==9.0.3' 'datasets==4.8.5' 'numpy==2.4.4'
cd "SmolLM2-134(base)"
python -m pytest tests/ -v
```

Choose an experiment below. Training and evaluation may download additional
data. The resume and trained-model commands require a saved checkpoint.

```bash
# Sample from the official weights via our class.
python generate.py "Once upon a time"

# A toy training run (random init, wikitext-103 demo) — proves the loop works.
python train.py --steps 100

# Continued pretraining on TinyStories from official weights.
python train_tinystories.py --token_budget 10_000_000     # ~10M tokens for a quick run

# Resume a run that stopped early.
python train_tinystories.py --resume checkpoint_tinystories.pt --token_budget 100_000_000

# Standardized benchmarks (lm-evaluation-harness wrapper).
python -m pip install 'lm-eval>=0.4.4'
bash scripts/run_lm_eval.sh                          # base only
bash scripts/run_lm_eval.sh checkpoint_tinystories.pt # base + trained
```

For implementation notes and training recipes, see
[SmolLM2](SmolLM2-134%28base%29/README.md) and [Qwen3](Qwen3-0.6B/README.md).

## Repository layout

```
BuildFromScratch/
├── README.md                      # this file
├── .gitignore
├── SmolLM2-134(base)/             # the SmolLM2-135M reproduction (see its README)
│   ├── model_full.py              # the architecture, one file
│   ├── verify.py                  # parity gate vs HF reference
│   ├── compare_with_hf.py         # 6-axis diagnostic suite
│   ├── train.py                   # from-scratch training (random init)
│   ├── train_tinystories.py       # continued pretraining on TinyStories
│   ├── eval_after_vs_base.py      # in-domain + OOD ppl comparison
│   ├── generate.py                # CLI sampler
│   ├── tests/test_parity.py       # pytest gate
│   ├── scripts/                   # lm-eval wrapper + checkpoint export
│   ├── proof.ipynb / results.ipynb
│   └── README.md                  # the long-form architecture/recipe doc
├── Qwen3-0.6B/                    # the Qwen3-0.6B reproduction + lifecycle studies
│   ├── model.py                  # single-file architecture, checked in FP32 on CPU
│   ├── verify.py                 # parity gate
│   ├── builds/                   # faithful / modernized (IMU-1) / exploratory (partial-RoPE)
│   ├── experiments/              # single-variable studies (arch / optimizer / data / post-training)
│   └── README.md                 # the long-form study writeup
├── safe_cuda.py                   # GB10 unified-memory guard (caps the CUDA process)
├── sentinel.py                    # resource watchdog — preflight / watch (memory + thermal kill-switch) / liveness
├── jax_safe_env.py                # JAX preallocation guard for the shared-memory box
├── mfu_meter.py                   # MFU / HFU + achieved-TFLOPS (honest, GB10 peak flagged estimated)
└── flop_accounting.py             # FLOP-per-token (6N + 12·L·H·Q·T) — feeds the iso-FLOP gate
```
