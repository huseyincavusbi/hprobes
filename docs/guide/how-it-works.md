# How It Works

hprobes implements the H-Neuron discovery pipeline from [arXiv:2512.01797](https://arxiv.org/abs/2512.01797). This page explains the core concepts.

## The CETT Metric

**CETT** (Contribution to rEsidual sTream norm of Token t) measures how much each individual FFN neuron contributes to the model's hidden state at a given token position.

For neuron `j` at token position `t`:

```
CETT(j, t) = |z_{j,t}| * ||W_down[:, j]||_2 / ||h_t||_2
```

Where:

- `z_{j,t}` — SwiGLU activation of neuron `j` at token `t` (input to `W_down`)
- `W_down[:, j]` — the `j`-th column of the down-projection weight matrix
- `h_t = W_down * z_t` — FFN output vector at token `t`

The column norms `||W_down[:, j]||_2` are precomputed once and reused across all samples.

### Model Support

hprobes reads each layer's FFN down-projection (`down_proj`, `c_proj`, `fc2`). Two architecture variations are handled explicitly:

- **Heterogeneous FFN dims** — models whose intermediate size differs per layer (e.g. Gemma 4 E-series double-wide MLPs) are supported: dims are tracked per layer and flat CETT indices map through per-layer offsets.
- **MoE layers** — two capture paths exist. Dense extraction reads the layer's FFN down-projection, which for MoE models with a dense shared expert (e.g. Qwen2MoE / Qwen3.5 MoE) is `shared_expert.down_proj`; flattened 2D `(tokens, dim)` activations from the shared expert are handled by the hooks. Routed experts are covered by the MoE pipeline (`fit_moe`), which replays the experts loop and captures active-only per-expert CETT. When a shared expert is present, `fit_moe` also captures it read-only and fuses it into the same probe design (`L{layer}:S:N{neuron}` features, gate-weighted by `sigmoid(shared_expert_gate)` when available).

## H-Neuron Discovery

The discovery pipeline has four steps:

### 1. Feature Extraction

For each MCQ sample, the model predicts an answer letter by reading logits at the last token of the prompt (the answer cue, when used, is part of the prompt). CETT is extracted and the prediction is compared against the ground truth.

### 2. Labeling

**Contrastive mode** (default, `contrastive=True`):

- Appends the predicted answer token to the prompt and captures CETT at that position
- If the model is **wrong**: label = 1 (hallucination)
- If the model is **correct**: label = 0
- Also captures CETT at the last **prompt** token and always labels it 0 (negative example)
- This 3-vs-1 scheme gives the classifier both "where the model decides" and "where it hallucinates"

**Non-contrastive mode** (`contrastive=False`):

- Captures CETT at the last prompt token only
- Incorrect answers → label 1, correct → label 0

### 3. Sparse Selection

1. **Variance pre-selection**: Top 5,000 features by variance (Welford's online algorithm)
2. **Standardization**: Zero-mean, unit-variance normalization
3. **L1 logistic regression**: `LogisticRegression(solver=..., l1_ratio=1, alpha=1/l1_C, max_iter=1000)` — the public `l1_C` API is translated to scikit-learn >= 1.10's `alpha = 1/C` parameterization.
4. **H-Neuron extraction**: Neurons with positive coefficients in the trained classifier

The `l1_C` parameter controls sparsity — lower values yield fewer, more confident H-Neurons.

#### Optional 4-bit (NF4) models

On CPU/MPS/CUDA/ROCm, `run`, `extract`, `validate`, `responses`, and `transfer` can load
bitsandbytes NF4 4-bit weights with `--load-in-4bit` (optional extra:
`pip install 'hprobes[quant]'`, bitsandbytes>=0.50). CETT column norms are computed from the
**dequantized effective `down_proj` weight** layer by layer — never from packed uint8 storage —
and quantization metadata is persisted in row and probe JSON (`config.quantization`).
Quantized runs are an experimental low-VRAM option and are not bit-identical to bf16/fp16.

#### Solver default and legacy paths (#96)

With `solver="auto"` (the default), the probe uses **`newton-cd`**, scikit-learn
1.10's Newton coordinate-descent L1 solver (requires scikit-learn >= 1.10). It
is the recommended replacement for deprecated `liblinear`, handles all
`l1_ratio` values, and avoids liblinear's 32-bit element ceiling; it is also
the right regime for H-Neuron matrices where `n_features >> n_samples`.
`newton-cd-gram` is not selected automatically because it constructs a full
Gram/Hessian matrix with quadratic feature-memory cost.

Explicit solver options remain available:

- `solver="liblinear"`: **legacy / paper-reproduction baseline only**. It is
  deprecated in scikit-learn 1.10 and removed in 1.12; hprobes does not fork or
  vendor liblinear. If liblinear raises `OverflowError` on very large matrices
  (more than `2**31 - 1` element units, e.g. 27B+ models at all features), the
  fit retries once with `newton-cd` and records `solver_used="newton-cd"`.
  Explicit `newton-cd`/`saga` overflow errors propagate.
- `solver="saga"`: explicit stochastic-average-gradient comparison solver.
  It is not used by `auto` and is not an overflow fallback.
- `solver="newton-cd"`: explicit newton-cd.

##### Reproducing liblinear-era probes

For new work use the default `newton-cd`. To reproduce published probes that
were fitted with liblinear, pin a compatible environment instead of relying on
future scikit-learn versions:

```bash
# example pinned legacy reproduction environment
uv venv legacy-env --python 3.12
uv pip install --python legacy-env "scikit-learn==1.10.0" \
  "git+https://github.com/huseyincavusbi/hprobes.git@<hprobes-commit>"
legacy-env/bin/hprobes fit --solver liblinear --features features ...
```

Pin the hprobes release/commit, `scikit-learn<1.12` (1.10.x/1.11), model and
tokenizer revisions, and dataset snapshot. Provenance records (see below) make
those versions explicit. On scikit-learn versions where liblinear is
unavailable, explicit `--solver liblinear` fails with a clear migration error
pointing to this pinned setup. Saved probe JSONs with
`config.solver_used="liblinear"` remain loadable and scoreable from their
stored coefficients; only new fits require an available solver.

**Sparsity/result caveats**: at equal `C`, different solvers can select
different margin neurons and densities (saga is substantially denser than
liblinear/newton-cd on dense high-dimensional matrices; liblinear and
newton-cd agree closely at moderate C but can diverge at high C or tiny
samples). **Never mix solvers within one comparison** (grid/table/claim) — use
one explicit solver (or keep `auto`, which resolves to `newton-cd`) for all
cells, and record the effective solver in saved metadata
(`config.solver_used`). Stability bootstrap refits use the same effective
solver as the main fit (with the one-shot liblinear→newton-cd fallback); the
stability result records `solver`, `solver_used`, and `solvers_used_per_run`.
At the default tolerance (`tol=1e-4`), saga may exhaust `max_iter=1000` and
emit a `ConvergenceWarning` while still returning an approximate solution —
a budget limit of the optimizer, not a failure.

### 4. Causal Validation

To confirm that H-Neurons causally influence hallucination (not just correlate with it), `causal_validate()` scales their activations during inference:

| Alpha | Effect |
|-------|--------|
| 0.0 | Full suppression (zero out H-Neurons) |
| 0.5 | Partial suppression |
| 1.0 | Baseline (no intervention) |
| 1.5 | Mild amplification |
| 2.0 | Strong amplification |

If H-Neurons are truly causal, suppressing them should change accuracy on the validation set.

## Contrastive vs Non-Contrastive

| | Contrastive (default) | Non-Contrastive |
|---|---|---|
| **CETT position** | Predicted answer token | Last prompt token |
| **Forward passes** | 2 per sample | 1 per sample |
| **Labeling** | 3-vs-1 (answer + prompt rows) | Binary (correct/incorrect) |
| **Captures** | Where hallucination manifests | Where the model makes the decision |

Contrastive mode is recommended for most use cases. It produces more discriminative features because it captures the model's representation specifically at the point of answer generation.

## Experiment Provenance

Cached rows and saved probes embed a machine-readable provenance record so a
result can be reproduced from its exact code, environment, model, and settings.

- Rows JSON: `meta.provenance` (role `extract`) records the hprobes version, git
  commit/branch/dirty state, Python/platform, installed package versions, model
  name/revision/fingerprint, dtype/quantization/device, and extraction settings
  (layer stride, batch/max-token limits, aggregation, key mappings, seed).
- Probe JSON: top-level `provenance` (role `fit`) records solver requested and
  effective (`solver_used`), `l1_C`/derived `alpha`, `l1_ratio`, `max_iter`,
  `tol`, seed, validation split, top-k resolution, diagnostics flags, neuron
  count, iteration counts, and a parent rows summary (including the extraction
  provenance digest and, for `hprobes fit`, the rows path).
- Causal validation: `validation_provenance` (role `validate`) records the
  validation model/tokenizer and settings (alphas, samples, seeds, random
  baseline, readout).

Provenance dictionaries contain core and optional ML dependency versions plus
the full installed-package snapshot; command-line values that look like tokens,
secrets, passwords, or API keys are redacted. Old artifacts without provenance
remain loadable and scoreable.

## Extract Once, Refit Many

`fit()` couples the expensive forward phase (CETT extraction) with the cheap
selection+fitting phase. For sweeps over multiple variants on the same samples
(different `top_k`, control labels, bootstraps), split the two:

```python
rows = probe.extract_features(samples)          # forwards run once
probe.fit_on_features(rows)                     # variant 1: defaults
probe.fit_on_features(rows, top_k=1000)          # variant 2: reselect only
```

`extract_features_from_responses()` / `fit_on_response_features()` are the
same split for pre-generated responses. Artifacts persist with
`save_rows()` / `load_rows()` (arrays + JSON sidecar); `rows_key()` binds
cached rows to exact weights, samples and extraction config, so stale rows
can never be silently reused. Selection always stays downstream of the cache.

On the command line the same split is exposed as three stages:

```bash
# GPU machine: generation + CETT extraction
hprobes extract --model google/gemma-3-27b-it --data triviaqa.parquet \
  --samples 2000 --chat-template --output features/triviaqa_2k
# CPU machine: selection, fit, and optional diagnostics (no model/GPU load)
hprobes fit --features features/triviaqa_2k \
  --stability --stability-n-jobs auto --correlation --l2 \
  --output results/triviaqa_2k
# GPU machine: causal validation after the neuron set is fixed
hprobes validate --probe results/triviaqa_2k --model google/gemma-3-27b-it
```

`extract` records the model fingerprint, layer layout, hprobes version,
answer/chat-template context, and generation budgets in the row metadata.
`fit` rejects artifacts whose layout metadata is missing or inconsistent and
reports a memory estimate before fitting. `validate` restores the model,
uses the fitted neuron set, and updates the probe JSON; `hprobes run` remains
the one-shot workflow.

For a sweep over L1 regularization strengths, use the parallel C-grid
(issue #84):

```bash
hprobes fit --features features/triviaqa_2k \
  --l1-c-grid 0.1,0.5,1.0 --l1-jobs 4 --output results/triviaqa_2k
```

The preparation (feature matrix, variance pre-selection, split) happens once;
each `C` is fitted in a worker process with `joblib` memmapping for the shared
float32 matrix and one BLAS thread per worker. The same API is available in
Python via `fit_on_features_grid()` / `fit_grid()` (and the response-row
equivalents `fit_on_response_features_grid()` / `fit_from_responses_grid()`).
`FitGridResult` behaves as a list of fitted probes and exposes `.summary`;
`selected_probe` follows validation AUROC then balanced accuracy. Per-C files
are named `<base>.C<value>.json/.safetensors` and the summary is
`<base>.grid.json`. Diagnostics run after the parallel fits to avoid nested
parallelism.

## Consistency Filtering

When `n_consistency > 1`, the probe draws `n` samples from the restricted letter distribution (softmax over A–J logits) before committing to a prediction. If the draws disagree, the sample is skipped entirely.

This matches the paper's methodology of filtering out ambiguous samples where the model is uncertain between multiple letters.

## Threshold Calibration

After `score()`, the probe computes an optimal decision threshold using **Youden's J statistic**:

```
J = TPR - FPR
threshold = argmax(J)
```

This is stored as `probe.threshold_` and persisted through `save()`/`load()`. The threshold is used in production when you need a binary hallucination/not-hallucination decision rather than a continuous score.

## Performance Optimizations and Numerical Equivalence

hprobes batches the deterministic CETT extraction loops (`fit_from_responses`, `score_on_responses`, `causal_validate`) when `batch_size > 1`, and uses `torch.inference_mode()` (numerically identical to `no_grad`, just faster). The batched paths are verified equivalent to the single-sample paths by `tests/test_equivalence.py` and `tests/test_attn_equivalence.py`.

### Attention implementations are approximately-equal, not bit-identical

`eager` attention is the reference used for published results. `sdpa` and `flash_attention_2` (opt-in via `--attn-implementation`) are faster but only approximately numerically equal — fused kernels reorder floating-point accumulation. On MPS we measured eager-vs-sdpa logits differing by up to ~0.5 (argmax stable on test samples); activations at `down_proj` shift by ~1e-2–1e-1 relative. This can flip borderline predictions. **Do not use sdpa/flash to produce or reproduce published paper numbers unless you run and record an equivalence check** (the harness in `tests/test_attn_equivalence.py`).

### Why the hooked probing paths do not use `torch.compile`

CETT extraction and α-scaling read/modify activations through forward hooks that write to Python dicts. `torch.compile` with `fullgraph=True` is incompatible with this pattern: the hook logic gets baked into the compiled graph at trace time and never executes during the forward pass, so no activations are captured (see pytorch/pytorch#173452, open as of 2026). The `fullgraph=False` workaround loses ~30–50% of the CUDA-graph speedup. Consequently the probing paths intentionally stay eager. `torch.compile` is only safe for hook-free, fixed-shape forward passes (e.g. plain generation).
