# CLI Reference

hprobes provides nine CLI subcommands: `run`, `extract`, `fit`, `validate`, `moe`, `responses`, `transfer`, `compare`, and `edit`.

```bash
hprobes --help
hprobes --version
```

## `hprobes run`

Fit, score, and causally validate a probe on an MCQ dataset.

```bash
hprobes run \
  --model google/gemma-3-4b-it \
  --data dataset.jsonl \
  --samples 500 \
  --l1-c 0.01 \
  --batch-size 8
```

### Required Arguments

| Argument | Description |
|----------|-------------|
| `--model` | HuggingFace model ID (e.g. `google/gemma-3-4b-it`) |
| `--data` | Path to `.jsonl`, `.json`, or `.parquet` dataset file |

### Optional Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--format` | `auto` | Dataset format: `auto`, `mmlu`, `medqa`, `medmcqa` |
| `--samples` | `-1` (all) | Number of samples to use |
| `--no-contrastive` | — | Disable contrastive labeling (use binary mode) |
| `--output` | auto-named | Base path for output files (`.json` + `.pkl`) |
| `--device` | `auto` | Device: `auto`, `cpu`, `mps`, `cuda` |
| `--dtype` | `auto` | Precision: `auto`, `float16`, `bfloat16`, `float32` |
| `--load-in-4bit` | off | Load weights in bitsandbytes NF4 4-bit (CPU/MPS/CUDA/ROCm; experimental) |
| `--bnb-compute-dtype` | `auto` | Compute dtype for `--load-in-4bit`: `auto`, `float16`, `bfloat16` |
| `--attn-implementation` | `auto` | Attention implementation: `auto`, `eager`, `sdpa`, `flash_attention_2` |
| `--l1-c` | `0.5` | Inverse L1 regularisation strength (Python API default is `0.01`) |
| `--solver` | `auto` | L1 fit solver: `auto` (uses `newton-cd`), `liblinear` (legacy/paper-reproduction only; removed in scikit-learn 1.12 — pin `scikit-learn<1.12` to reproduce), `saga`, `newton-cd` (`newton-cd` requires scikit-learn >= 1.10; explicit `liblinear` overflow retries with `newton-cd`) |
| `--l1-c-grid` | — | Comma-separated positive C values to fit in parallel; reports all C results and runs causal validation only on the selected C |
| `--l1-jobs` | `1` | Parallel CPU jobs for `--l1-c-grid` (memmapped features, one BLAS thread per worker) |
| `--seed` | `42` | Random seed |
| `--layer-stride` | `1` | Sample every Nth layer |
| `--validation-split` | `0.2` | Fraction held out for validation |
| `--max-tokens` | `1024` | Max input tokens before truncation |
| `--top-k` | `0` (all features) | Variance pre-selection: keep top-K features. `0` = all features (published pipeline); `auto` = largest K that safely fits available RAM; a positive int is an explicit cap |
| `--auto-safety` | `0.8` | RAM safety factor for `--top-k auto` |
| `--no-predictions` | off (predictions are written) | Skip the per-sample predictions sidecar |
| `--readout` | `both` | MCQ answer readout: `logits` (top letter token; legacy), `generate` (greedy generation + parse), `both` (default; generation is the primary label, both recorded). Causal validation uses the same readout |
| `--alphas` | `0.0,0.5,1.0,1.5,2.0` | Comma-separated alpha values for causal validation |
| `--batch-size` | `1` | Batch size for CETT extraction |

> **Auto top-k (`--top-k auto`).** Resolves the largest feature count that safely fits the
> machine's available RAM at fit time (Linux `/proc/meminfo`, macOS `vm_stat`, `psutil` when
> installed, `os.sysconf` fallback). The fit peak is linear in `top_k` — `8·n_rows·k·(1+n_fits)`
> bytes per the analytic model, corrected by a measured calibration factor for the solver's real
> internals — so it is inverted as
> `k = (safety·available − cett_bytes − overhead) // (calibration · 8·n_rows·(1+n_fits))`,
> capped at all features. If even a minimal `k` cannot fit, the run raises `MemoryError`
> with the maximum sample count instead of an OOM kill. The resolved value and reasoning
> are recorded in the results JSON (`top_k`, `top_k_auto`, `top_k_reason`).

> **Numerical-equivalence warning (research integrity).** `eager` attention is the
> reference used for published results. `sdpa` and `flash_attention_2` are faster
> but only *approximately* numerically equal to eager — they can shift activations
> and flip borderline predictions. They must **not** be used to produce or
> reproduce published paper numbers unless you run and record an equivalence
> check (see `tests/test_attn_equivalence.py`). The default `auto` keeps the
> model's native path unchanged.

### Output

Produces:

- `<output>.json` — Human-readable results (H-Neurons, AUROC, accuracy, causal validation)
- `<output>.pkl` — Serialized classifier for later loading
- `<output>.predictions.jsonl` — Per-sample predictions (written by default)

The predictions sidecar has one JSON object per sample. For MCQ, `--readout` controls the
primary label (`predicted` / `is_correct`): `logits` uses the top letter token (legacy),
`generate` parses the greedy generation, and `both` (default) makes the **generation** the
primary label while recording both readouts:

```json
{"index": 0, "prompt": "...exact model input...", "ground_truth": "B",
 "predicted": "B", "is_correct": true,
 "letter_logits": {"A": 10.42, "B": 17.88, "C": 9.15, "D": 12.03},
 "logits_letter": "B", "logits_is_correct": true,
 "generated": "B. proteins.", "generated_letter": "B", "generated_is_correct": true}
```

Open-ended runs record `{"index", "prompt", "is_correct"}` (raw response text is saved
separately by the response pipeline). Disable with `--no-predictions`.

Causal validation follows the same readout: with `generate`/`both`, each alpha's accuracy is
measured on generated answers, and unparseable generations count as **incorrect** so the
denominator stays fixed across alphas.

### Optional 4-bit NF4 loading (experimental)

`run`, `extract`, `validate`, `responses`, and `transfer` accept:

```bash
--load-in-4bit
--bnb-compute-dtype {auto,float16,bfloat16}
```

Install the optional dependency with `pip install 'hprobes[quant]'` (requires `bitsandbytes>=0.50`). The flag:
- works on CUDA (NVIDIA/ROCm), MPS, and CPU; explicit unavailable devices are rejected with a clear error;
- loads NF4 weights with double quantization (`bnb_4bit_quant_type="nf4"`, `bnb_4bit_use_double_quant=True`);
- uses `--bnb-compute-dtype` for compute (`auto` picks `bfloat16` on CUDA when supported, `float16` on MPS, `bfloat16` on CPU);
- cannot be combined with an explicit `--dtype` (use `--bnb-compute-dtype` instead);
- is not available on `moe`, `steer`, or `edit` in this initial scope.

CETT column norms are computed from each layer's **dequantized effective `down_proj` weight**, never from packed uint8 storage. Quantization provenance is recorded in rows metadata (`meta.quantization`) and probe JSON (`config.quantization`); `validate --load-in-4bit` also records `validation_quantization`. Quantized runs are for low-VRAM CUDA workflows and are not bit-identical to bf16/fp16 runs.

## `hprobes extract`

GPU stage: generate responses (open-ended) or run the live extraction path (`--mcq`), then save cached CETT rows for a later CPU fit.

```bash
hprobes extract \
  --model google/gemma-3-27b-it \
  --data triviaqa_train.parquet \
  --samples 2000 \
  --batch-size 16 \
  --chat-template \
  --output features/triviaqa_2k
```

Writes `<output>.npz` (rows, labels, Welford stats) and `<output>.json` (prompts, ground truth, samples, metadata). Open-ended runs also write response sidecars (`<output>.faithful.responses.jsonl`, etc.). The rows JSON includes a `meta.provenance` record (code/environment/model/data/extraction settings) for reproducibility; see [How It Works](how-it-works.md#experiment-provenance).

Key arguments: `--mcq` / `--format` for live-path extraction, `--consistency-samples`, `--max-new-tokens`, `--judge`, `--chat-template`, `--layer-stride`, `--batch-size`, `--gen-batch-size`, `--seed`, and model-loading options including `--load-in-4bit` / `--bnb-compute-dtype`. Row metadata records the model, dataset, layer layout, answer key, chat-template flag, generation budget, and quantization config (`meta.quantization`) when applicable.

## `hprobes fit`

CPU stage: fit and score a probe from cached rows. No model or GPU is loaded.

```bash
hprobes fit \
  --features features/triviaqa_2k \
  --l1-c 1.0 \
  --stability --stability-n-jobs auto \
  --output results/triviaqa_2k
```

Supports `--l1-c`, `--top-k`, `--validation-split`, `--seed`, `--solver` (`auto` → `newton-cd`, `liblinear` legacy/paper reproduction, `saga`, `newton-cd`), `--l2`, `--stability`, `--stability-n-jobs`, `--correlation`, `--cluster`, and `--no-predictions`. Dense fits standardize selected feature columns with training-split mean/std before L1 and persist the scaling stats in `<output>.safetensors` so loaded/scoring paths apply the same transform. Writes `<output>.json`, `<output>.safetensors`, and `<output>.predictions.jsonl`. The probe JSON includes a top-level `provenance` record (fit settings, solver, dependency versions, and parent rows provenance summary).

> **Legacy liblinear reproductions.** `--solver liblinear` is kept for reproducing published liblinear-era probes; scikit-learn removed liblinear in 1.12, so pin `scikit-learn<1.12` plus the matching hprobes commit/release in a dedicated environment. On versions without liblinear, explicit `--solver liblinear` fails with a migration message; old saved liblinear probes still load and score from stored coefficients.

### Parallel L1 C-grid

Pass `--l1-c-grid` (with optional `--l1-jobs N`) to fit several L1 `C` values on the same cached rows. The feature matrix and train/validation split are built once; full-feature `C` grids use joblib memmapping and one BLAS thread per worker, so `--l1-jobs 4` does not duplicate the feature matrix across workers.

```bash
hprobes fit \
  --features features/triviaqa_2k \
  --l1-c-grid 0.1,0.5,1.0 \
  --l1-jobs 4 \
  --output results/triviaqa_2k
```

Each `C` is saved separately (`<output>.C0.1.json`, `<output>.C0.1.safetensors`, ..., `<output>.C1.0.json`), and `<output>.grid.json` records every `C`'s validation AUROC, balanced accuracy, neuron count, layer distribution, selected neuron list, fit time, and peak-memory estimate. The selected `C` is chosen by held-out validation AUROC (balanced accuracy tie-break) and recorded as `selected_C`; selection is never made on the evaluation set. Diagnostics such as `--stability` and `--correlation` run per `C` after the parallel fits, avoiding nested parallelism.

`hprobes run --l1-c-grid ... --l1-jobs ...` accepts the same flags; it extracts once, fits the grid, saves every `C`, and runs causal validation only on the selected `C`. Single `--l1-c` behavior is unchanged.

## `hprobes validate`

GPU stage: run causal validation for a fitted probe after the CPU fit.

```bash
hprobes validate \
  --probe results/triviaqa_2k \
  --model google/gemma-3-27b-it \
  --causal-samples 100
```

Uses the validation samples and generation budget saved in the probe metadata. Supports `--alphas`, `--causal-samples`, `--causal-seeds`, `--random-baseline`, `--max-new-tokens`, and optional `--load-in-4bit` / `--bnb-compute-dtype` (CPU/MPS/CUDA/ROCm). Updates `<probe>.json` with the `causal_validation` results (plus `validation_quantization` when validated on a quantized model, and `validation_provenance` with the validation model/environment/settings).

## `hprobes moe`

Fit H-Neurons on **Mixture-of-Experts** models (issue #41). Routed experts are replayed
read-only with active-only per-expert CETT, always-on shared experts (Qwen2MoE / Qwen3.5 MoE
style) are captured and fused into the same design, and correctness labels come from the
same forward's decision-token logits.

```bash
hprobes moe \
  --model allenai/OLMoE-1B-7B-0924 \
  --data medqa.parquet \
  --samples 400 \
  --score variance \
  --per-expert-top-n 64 \
  --min-active 2 \
  --top-k 2000 \
  --experts-implementation eager
```

> **Eager experts protocol (research integrity).** `transformers >= 5.20` dispatches MoE
> experts through fast kernels (`grouped_mm` / `batched_mm`) by default. The capture replays
> the layer's `eager` expert loop, so `fit_moe` raises a guard error on models loaded with a
> fast dispatch. Pass `--experts-implementation eager` to load the model exactly like the
> published protocol (recommended). The default `auto` keeps the model's native dispatch.

### Required Arguments

| Argument | Description |
|----------|-------------|
| `--model` | HuggingFace model ID (e.g. `allenai/OLMoE-1B-7B-0924`) |
| `--data` | Path to `.jsonl`, `.json`, or `.parquet` dataset file |

### Optional Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--format` | `auto` | Dataset format: `auto`, `mmlu`, `medqa`, `medmcqa` |
| `--samples` | `-1` (all) | Number of samples to use |
| `--question-key` | `question` | Key for question text |
| `--options-key` | from `--format` | Options field override |
| `--answer-key` | from `--format` | Answer field override |
| `--score` | `mean_abs` | Per-expert neuron ranking: `variance` (active-row variance), `mean_abs` (`sum\|z\|/n_samples`, structural zeros; historical default), `conditional` (active-row mean `\|z\|`), `expected` (gate-weighted `sum\|z\|*gate/n_samples`) |
| `--per-expert-top-n` | `64` | Neurons kept per `(layer, expert)` before the global cap |
| `--min-active` | `2` | Minimum active rows for a neuron to be scorable |
| `--top-k` | `2000` | Global cap after per-expert ranking. `0` = all candidates. `auto` is dense-only |
| `--layers` | all layers | Comma-separated layer indices (default: every layer selected by `--layer-stride`) |
| `--fusion` | `concat` | `concat` = neuron features + routing indicators; `neuron` = neuron features only |
| `--no-routing-baseline` | off | Skip the routing-only control probe fitted alongside the main probe |
| `--normalize-write` | off | Divide features by the layer's total FFN write norm at the decision token, mirroring dense CETT |
| `--stability` | off | Full-pipeline bootstrap: resample samples, rebuild the MoE design, refit L1, report named-feature stability |
| `--stability-n-jobs` | legacy heuristic | Bootstrap concurrency: int, `auto`, or omit for the legacy heuristic |
| `--l2` | off | L2 regression alongside L1 to check collinearity on the MoE design matrix |
| `--correlation` | off | Max feature-feature correlation for each selected MoE H-Neuron |
| `--cluster` | off | Hierarchical clustering to pick one representative per correlated feature group before L1 (changes the MoE design matrix; also applied per stability replicate) |
| `--routing-analysis` | off | After fitting: routing-vs-correctness analysis — per-layer usage deltas with permutation nulls, gate entropy, routing churn, and the CETT × routing cross-check (one extra forward per sample) |
| `--n-perm` | `200` | Permutations for the `--routing-analysis` nulls |
| `--counterfactual` | off | After fitting: counterfactual routing — matched-donor rescue/corruption, frequency-matched random control, self-swap no-op gate (many extra forwards; bound the sweep with `--doses`) |
| `--doses` | `1,2,5` (capped at k) | Expert-slot doses for `--counterfactual` |
| `--experts-implementation` | `auto` | `eager` loads the published capture protocol; `auto` keeps the model default |
| `--output` | auto-named | Base path for the results JSON |
| `--device` / `--dtype` / `--attn-implementation` / `--trust-remote-code` | as `run` | Model-loading options |
| `--l1-c` / `--solver` / `--seed` / `--layer-stride` / `--validation-split` / `--max-tokens` / `--batch-size` | as `run` | Probe options |
| `--readout` | `logits` | `fit_moe` labels from the decision-token logits; any other value is rejected |
| `--no-predictions` | off (predictions are written) | Skip the per-sample predictions sidecar |

Dense-only validation options (`--alphas`, `--random-baseline`) are accepted for CLI
parity but do not run in MoE mode; passing one prints a note and the flag is ignored.

`--l2`, `--correlation`, and `--cluster` are supported in MoE mode on the MoE design matrix
(neuron features plus routing columns when `--fusion concat`). `--cluster` selects one
representative per correlated feature group before L1 (including inside each stability
replicate) and maps selected names back to the original MoE feature names; it clusters the
full design width up to 8192 columns (the default `concat` design is 5840 columns), and
larger designs use deterministic uniform subsampling over the full feature range
(`cluster.n_features_clustered` records the clustered count alongside
`cluster.n_features_raw`). `--l2` and `--correlation` run on the final fit design and
selection. MoE fits use the full design matrix (`--validation-split` is recorded for parity
but not used to split).

`--stability` runs a full-pipeline MoE bootstrap: each replicate resamples samples with
replacement, rebuilds the two-stage design (per-expert scoring + top-n + global top-k),
refits the same L1, and records the selected feature names. The result includes
`neurons_per_run`, `neurons_consistent_all_runs`, Jaccard min/max/mean, and
`per_run_feature_sets`.

### Output

`<output>.json` — MoE probe results:

```json
{
  "mode": "moe",
  "config": {"score": "variance", "top_k": 2000, "min_active": 2, "normalize_write": false},
  "moe": {"n_samples": 400, "n_candidates": 11648, "n_selected": 25, "llr": 137.4,
           "perm_p": 0.408, "feature_names": ["L5:E12:N1023"],
           "routing_baseline": {"llr": 91.2, "perm_p": 0.537}}
}
```

Feature names use `L{layer}:E{expert}:N{neuron}` for routed experts and
`L{layer}:S:N{neuron}` for shared experts.

With `--routing-analysis` the JSON additionally carries `routing_analysis` (per-layer usage
deltas with permutation p-values, gate entropy, Jaccard churn, and `cett_cross_check` against
the fitted probe); with `--counterfactual` it carries `counterfactual` (`rescue`,
`corruption`, `random` rows per dose, `self_swap` gate, donor matching).

## `hprobes moe-extract`, `moe-fit`, `moe-validate`

Split GPU → CPU → GPU workflow for MoE models (issue #103). Mirrors the dense
`extract` → `fit` → `validate` stages: open-ended datasets use the consistency
response protocol and dual-span answer/other rows; `--mcq` uses decision-token
logits. MoE model loading should use `--experts-implementation eager`.

```bash
# GPU: freeze MoE rows (open-ended BioASQ; omit --mcq)
hprobes moe-extract --model google/gemma-4-26B-A4B-it --data bioasq/train.parquet \
  --samples 2000 --output features/gemma4_26b_bioasq --chat-template \
  --dtype bfloat16 --attn-implementation eager --experts-implementation eager

# or MCQ (MedQA)
hprobes moe-extract --model google/gemma-4-26B-A4B-it --data medqa/test.jsonl \
  --mcq --format medqa --output features/gemma4_26b_medqa \
  --dtype bfloat16 --attn-implementation eager --experts-implementation eager

# CPU: fit from frozen rows (no model loaded; auto -> newton-cd)
hprobes moe-fit --features features/gemma4_26b_bioasq \
  --output results/gemma4_26b_bioasq --solver auto --l1-c 1.0

# GPU: causal alpha-scaling validation (active-only expert interventions)
hprobes moe-validate --probe results/gemma4_26b_bioasq \
  --model google/gemma-4-26B-A4B-it --alphas 0,1,2 --causal-samples 100 \
  --random-baseline --dtype bfloat16 --attn-implementation eager --experts-implementation eager
```

- `moe-extract` writes frozen rows as `<output>.npz` + `<output>.json` with
  `meta.provenance`; `moe-fit` writes a probe JSON with `provenance` and
  records `solver_used`; `moe-validate` adds `causal_validation` and
  `validation_provenance` to the probe JSON.
- `moe-fit` supports `--score`, `--per-expert-top-n`, `--top-k`, `--min-active`,
  `--normalize-write`, `--fusion`, `--stability`, `--stability-n-jobs`, `--l2`,
  `--correlation`, `--cluster`, and the standard `--solver` choices (`auto` → `newton-cd`).
- Causal validation scales selected routed/shared neuron features only while
  their expert is active; routing-only columns are skipped and random controls
  match layer/expert slots. Open-ended mode uses saved samples and generation
  budgets; MCQ mode uses decision-token letter logits.
- Existing one-shot `hprobes moe` remains for MCQ; use the staged commands for
  open-ended or split-machine/CPU-fit workflows.

## `hprobes steer`

Apply one inference-time steering intervention and print baseline vs steered
generation.

```bash
hprobes steer \
  --model gpt2 \
  --prompt "The capital of France is" \
  --kind neuron_write \
  --layer 6 \
  --neuron 123 \
  --dose 0.5 \
  --max-new-tokens 16
```

```bash
hprobes steer \
  --model gpt2 \
  --prompt "..." \
  --kind direction \
  --layer 6 \
  --vector direction.npy \
  --dose 1.0 \
  --positions last
```

| Argument | Default | Description |
|----------|---------|-------------|
| `--prompt` | required | Prompt text |
| `--kind` | `neuron_write` | `neuron_write`, `direction`, `alpha_scale`, `ablation` |
| `--layer` | required | Target layer index |
| `--neuron` | — | Neuron index for neuron kinds |
| `--expert` | — | Routed expert index or `shared` for MoE neuron_write |
| `--vector` | — | 1-D `.npy`/JSON direction for `direction` |
| `--dose` | `1.0` | Dose |
| `--sign` | `1` | `+1` or `-1` |
| `--positions` | `all` | `all` or `last` |
| `--normalize` | `unit` | Direction normalization: `unit` or `none` |
| `--scale` | auto | Residual norm; auto-calibrated for `neuron_write` |
| `--chat-template` | off | Wrap prompt in the tokenizer chat template |
| `--max-new-tokens` | `32` | Generated tokens |
| `--output` | — | Optional JSON result path |

For `neuron_write`, the auto scale is the median residual norm leaving the
target layer, excluding token 0.

## `hprobes responses`

Fit from pre-generated responses with judge labels (open-ended / free-text mode).

```bash
hprobes responses \
  --model google/gemma-3-4b-it \
  --data responses.jsonl \
  --question-key question \
  --response-key response \
  --answer-tokens-key answer_tokens \
  --label-key judge
```

### Required Arguments

| Argument | Description |
|----------|-------------|
| `--model` | HuggingFace model ID |
| `--data` | Path to dataset file |

### Additional Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--question-key` | `question` | Key for question text |
| `--response-key` | `response` | Key for generated response |
| `--answer-tokens-key` | `answer_tokens` | Key for answer token list |
| `--label-key` | `judge` | Key for correctness label (`true`/`false` or `1`/`0`) |
| `--aggregation` | `mean` | How to aggregate CETT over the answer span: `mean` or `max` |

All shared arguments (`--device`, `--dtype`, `--l1-c`, etc.) are the same as `hprobes run`.

On macOS, MPS loads go through CPU first and are then moved to the device (`model.to("mps")`). Loading directly with `device_map="mps"` can hang when the load forces a dtype conversion (concurrent async materialization onto MPS, [transformers#48029](https://github.com/huggingface/transformers/issues/48029)); `HF_DEACTIVATE_ASYNC_LOAD=1` is the equivalent escape hatch.

## `hprobes transfer`

Score a saved probe on a different model (transfer experiment).

```bash
hprobes transfer \
  --probe results/gemma_medqa \
  --model google/medgemma-27b-text-it \
  --data dataset.jsonl
```

### Required Arguments

| Argument | Description |
|----------|-------------|
| `--probe` | Base path of saved probe (e.g. `results/gemma_medqa`) |
| `--model` | HuggingFace model ID for the target model |
| `--data` | Path to dataset file |

### Optional Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--format` | `auto` | Dataset format |
| `--samples` | `-1` (all) | Number of samples |
| `--output` | auto-named | Output path |
| `--device` | `auto` | Device |
| `--dtype` | `auto` | Precision |
| `--max-tokens` | `1024` | Max input tokens |

### What Transfer Does

1. Loads the saved classifier (`.pkl`) and attaches it to the target model
2. Extracts CETT from the **new** model using the **original** layer/neuron mapping
3. Normalizes features using the **original** training statistics
4. Scores with the **original** classifier
5. Computes AUROC and random baseline on the new data
