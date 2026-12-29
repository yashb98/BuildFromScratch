# BuildFromScratch

I rebuilt SmolLM2-135M and Qwen3-0.6B in PyTorch, one file per model. To check inference correctness, I loaded the same weights into my code and the Hugging Face reference, then compared the scores for every possible next token.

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

Both scripts require a maximum logit difference below `1e-3` and the same top token. That threshold applies to final logits. The intermediate values above come from a separate layer-by-layer comparison.

## Qwen3 training studies

I trained Qwen3 from random weights and changed the architecture, optimiser, data and post-training recipe. The table links to the public experiment files. Lower perplexity (PPL) and fewer bits per byte (BPB) indicate better predictions on the same evaluation data.

| Study | Main observation |
| --- | --- |
| [Reproduction](Qwen3-0.6B/experiments/2026-06-16_qwen3-0.6b_eval-faithful) | The faithful model reached 28.65 validation PPL after 1.19B tokens. The released model was evaluated on a different split. |
| [Architecture and optimiser](Qwen3-0.6B/builds/comparison/README.md) | In a single-seed comparison at 1.19B tokens per run, the baseline scored 28.65 PPL and IMU-1 scored 23.52 on the same FineWeb-Edu split. |
| [Data composition](Qwen3-0.6B/experiments/2026-06-26_qwen3-0.6b_data-mix-composition/verdict.json) | A 50/50 mix of FineWeb-Edu and DCLM-Edu retained WikiText-2 performance and about 84% of the code improvement from switching fully to DCLM-Edu. |
| [Mid-training](Qwen3-0.6B/experiments/2026-06-30_qwen3-0.6b_midtrain-anneal/verdict.json) | Changing the data mix during learning-rate decay improved code BPB by 0.272 over the control. |
| [Supervised fine-tuning](Qwen3-0.6B/experiments/2026-06-27_qwen3-0.6b_sft-3seed/reasoning_verdict.json) | Masked and unmasked training differed by 0.009 PPL when scored on the same response tokens. |
| [Reasoning with GRPO](Qwen3-0.6B/experiments/2026-07-02_qwen3-0.6b_grpo-phase2/verdict.json) | After 300 steps, pass@1 showed no clear improvement over the fine-tuned baseline. |
| [NorMuon and AdamW](Qwen3-0.6B/experiments/2026-07-05_qwen3-0.6b_scaling-persistence) | From 42M to 420M tokens, the WikiText-2 gap fell from 0.474 to 0.072 BPB. The code gap levelled off. |

<details>
<summary>1. Reproduction and evaluation splits</summary>

The faithful model reached **28.65 PPL** after 1.19B tokens. I evaluated the
released Qwen3-0.6B-Base checkpoint at **13.40 PPL** on the validation split
from my earlier 131M-token run. Only that earlier run (**46.31 PPL**) used the
same validation examples as the released checkpoint. Use [the evaluation
splits](Qwen3-0.6B/README.md#results-so-far) to decide which comparisons are fair.

</details>

<details>
<summary>2. Architecture and optimiser controls</summary>

**Full training runs.** At 18,150 steps and roughly 1.19B tokens each, the
[three completed builds](Qwen3-0.6B/builds/comparison/README.md)
scored 28.65 (faithful), 23.52 (IMU-1) and 29.54 (partial RoPE, 0.25).
The **17.9% lower perplexity** for IMU-1 is a single-seed observation.
The run changed the optimiser, schedule, loss and architecture together.
The partial-RoPE 0.10 run stopped early and has no final score.
[Compare the training curves](Qwen3-0.6B/builds/comparison/phaseB_ppl_curves.png).

**Separate ablations.** I then varied individual components and evaluated
WikiText-2 and Python code in bits per byte. In the [three-seed AdamW study](Qwen3-0.6B/experiments/2026-06-18_qwen3-0.6b_imu1-deconfound-p1/verdict.json)
at 131M tokens per run, the architecture changes improved both scores. Neither
the learning-rate schedule nor the extra loss term produced a clear gain.
The separate [NorMuon comparison](Qwen3-0.6B/experiments/2026-06-16_qwen3_normuon-vs-adamw)
started at 42M tokens. The two experiments used different training budgets,
so they cannot assign a percentage of the full-run gain to each component.

</details>

<details>
<summary>3. Data composition</summary>

I compared FineWeb-Edu, DCLM-Edu and an equal mix. Relative to FineWeb-Edu,
the mix lowered code BPB by about 0.59 while keeping WikiText-2 performance
close to baseline. The [composition curve](Qwen3-0.6B/experiments/2026-06-26_qwen3-0.6b_data-mix-composition/plots/composition_curve.png)
shows the trade-off across the three training sets.

</details>

<details>
<summary>4. Mid-training and context length</summary>

I continued training from the same base on either FineWeb-Edu or the 50/50
mix. Both arms used the same learning-rate decay, roughly 150M additional
tokens and three seeds. The mix reduced code BPB by **0.272** relative to the
control (95% CI 0.264–0.279). This comparison holds additional training and
the schedule constant.

An initial passkey test showed poor retrieval at the existing 4,096-token
limit, so I deferred context extension. In a follow-up across six context
lengths and 40 paired samples per length, 4,096-token passkey accuracy rose
from 0.03 to 0.40 in both arms. With the mix, 512-token accuracy rose from
0.20 to 0.82. [Run records](Qwen3-0.6B/experiments/2026-06-30_qwen3-0.6b_midtrain-anneal)

</details>

<details>
<summary>5. Supervised fine-tuning and response masking</summary>

I fine-tuned the original faithful base on roughly 125M math reasoning tokens
using either a response-only loss or a full-sequence loss. Each condition
used the same data and training budget across three seeds.

An initial 0.68 PPL gap came from scoring different tokens. On the same
held-out responses, PPL was **11.573 vs 11.582**, compared with 14.13
for the base. Scoring the full sequence changed the direction of the small
difference. Both runs improved on the base, and the [comparison](Qwen3-0.6B/experiments/2026-06-27_qwen3-0.6b_sft-3seed/reasoning_verdict.json)
doesn't establish a consistent benefit from masking.

</details>

<details>
<summary>6. Reasoning with verifiable rewards</summary>

I measured whether GRPO could improve exact-match accuracy after supervised
fine-tuning. Initial pass@1 was 1.1% on GSM8K and 1.5% on levels 1–3 of
MATH-500. With eight attempts the estimates rose to 7% and 10%, respectively.

During [300 steps of GRPO](Qwen3-0.6B/experiments/2026-07-02_qwen3-0.6b_grpo-phase2/verdict.json),
the fraction of correct training responses stayed around 0.9%. A matched
rejection-sampling control yielded 352 correct completions in 38,400 attempts.
The pass@1 confidence intervals overlapped those of the fine-tuned baseline
and random-reward control. This run gave no clear evidence of improved
reasoning at this scale.

</details>

<details>
<summary>7. Scaling the NorMuon comparison</summary>

I compared NorMuon and AdamW at a fixed model size of 596M parameters.
Each budget used three seeds per optimiser, for 18 runs including the
original six at 42M tokens. A positive gap means NorMuon used fewer bits
per byte. Intervals are 95% confidence intervals.

| Corpus | 42M tokens | 168M tokens | 420M tokens |
| --- | --- | --- | --- |
| WikiText-2 | 0.474 [0.443, 0.505] | 0.126 [0.089, 0.163] | 0.072 [0.055, 0.088] |
| Python code | 0.502 [0.456, 0.547] | 0.176 [0.137, 0.215] | 0.177 [0.131, 0.223] |

The observed WikiText-2 gap shrank with the training budget. The code
gap levelled off after 168M tokens. All six observed intervals exclude zero.
At 420M tokens, the fitted WikiText-2 gap (0.0297) fell below the study's
noise floor (0.0368), while the fitted code gap (0.1255) stayed above its
floor (0.0463). Those fitted values differ from the observed values in the
table.

The scoring script recorded a `null` result for persistence. Both learning
rates were tuned at 42M tokens, and the study lacked some planned checks
for extrapolation. These runs leave open what happens with retuned rates,
a larger training budget or a larger model.
[Experiment evidence](Qwen3-0.6B/experiments/2026-07-05_qwen3-0.6b_scaling-persistence/c5_evidence.json) · [Scoring script](Qwen3-0.6B/experiments/2026-07-05_qwen3-0.6b_scaling-persistence/score_ladder.py)

</details>

<details>
<summary>Running long experiments on the NVIDIA GB10</summary>

During the 420M-token runs, I observed temperatures of 92–94 °C, GPU throttling and system lockups. Restarting from step zero could cost 16–18 hours of work.

I added checkpoints every 100 steps for the model, both optimisers, the step counter and random-number state. A watchdog stopped the run at 90 °C or a hardware throttle signal. After the system cooled, the launcher resumed from the latest checkpoint. That limited lost progress to roughly 15 minutes per interruption on this workload.

The [run script](Qwen3-0.6B/experiments/2026-07-05_qwen3-0.6b_scaling-persistence/run_ladder.sh) records how I ran the experiment. Some automation depends on my local environment.

</details>

Browse the [experiment directories](Qwen3-0.6B/experiments) and [run notes](research/ledger/runs) for methods and logs. The research automation and FastAPI showcase run locally.

## Quickstart

### Check the saved results without a GPU

From the repository root, this Python 3 check reads the Qwen3 comparison
and recomputes the mid-training result from each arm's three recorded scores.
It uses the standard library and downloads nothing.

```bash
python3 - <<'PY'
import json
from pathlib import Path
from statistics import mean

root = Path('Qwen3-0.6B')
check = json.loads((root / 'builds/2026-06-08_reproduce-faithful_qwen3-0.6b/results/verify.json').read_text())
assert check['max_abs_error'] < check['tolerance']
assert check['hf_next_token_id'] == check['our_next_token_id']
print("Matching next token", check['our_next_token_text'].strip())

study = root / 'experiments/2026-06-30_qwen3-0.6b_midtrain-anneal/verdict.json'
scores = json.loads(study.read_text())['corpora']['code_py']
gain = mean(scores['control_bpb']) - mean(scores['treatment_bpb'])
print(f"Reduction in code BPB {gain:.3f}")
PY
```

Expect `Paris` and `0.272`. To run both models on your own machine, use the next section.

### Run the models on CPU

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
each model. Both scripts print `Architecture parity verified.` on success. CI runs the SmolLM2 check.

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

# Start a short WikiText-103 training run from random weights.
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
