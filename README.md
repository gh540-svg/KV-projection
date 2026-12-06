# Qwen3 checkpoint trajectories, KV alignment, and controlled weight editing

This repository implements a three-part research framework around Qwen3-0.6B and Qwen3-14B:

1. Train both models with SFT, extract matched KV representations at checkpoints, fit content-space ridge maps, and measure how those maps drift through training.
2. Use a frozen 14B controller to inspect/evaluate small-model checkpoints and propose a bounded direct edit to a separately loaded 14B target, with matched controls.
3. Let a frozen model inspect its own checkpoint and propose the same kind of edit to a fresh copy of itself, while keeping the final test set hidden.

The code is designed to move to a Linux GPU machine. No Qwen model was downloaded and no GPU result is claimed in this local implementation. See [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md) for the exact boundary between implemented, tested, and unvalidated work.

## Methodological basis

Experiment 1 follows the central ingredients of [Cross-Model KV Cache Transfer in LLM Families](https://arxiv.org/abs/2608.03893): per-head single-source probes, source-layer selection, centered closed-form ridge regression, and RoPE-stripped key mapping. Qwen3-0.6B and Qwen3-14B both have 8 KV heads with head dimension 128, making them a matched-KV pair despite having 28 and 40 transformer layers respectively ([0.6B config](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json), [14B config](https://huggingface.co/Qwen/Qwen3-14B/blob/main/config.json)).

Experiments 2–3 are inspired by [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/), but deliberately expose a narrower capability. The controller receives checkpoint statistics and behavior measurements, then emits a small structured edit rather than arbitrary Python. That makes the first study auditable and keeps the controller from silently training, reading test data, or rewriting an entire model.

## Repository map

```text
configs/                         Reproducible YAML configurations
data/examples/                   Tiny format examples, not research datasets
data/exp1/                       Prepared MATH SFT and held-out calibration data (generated)
kvtrajectory/
  sft.py                         Qwen3 SFT/QLoRA and checkpoint saving
  kv.py                          KV extraction and layer-addressable shards
  rope.py                        Qwen3 RoPE apply/inverse
  ridge.py, mapping.py           Probes, source selection, streamed ridge fits
  trajectory.py                  Cross-checkpoint mapper similarity and drift
  editing/                       Frozen controller, inspectors, safe editor, controls
  evaluation.py, splits.py       Conditional-NLL evaluation and immutable splits
scripts/                         Remote setup and experiment launchers
tests/                           Unit and synthetic end-to-end tests
```

## Install and validate

On an Ubuntu CUDA machine with an appropriate PyTorch/CUDA driver combination:

```bash
git clone <your-repository-url> qwen-kv-trajectory
cd qwen-kv-trajectory
bash scripts/setup_remote.sh
```

If PyTorch must be installed from a CUDA-specific index, install it first using the command recommended for the remote machine, then run:

```bash
python -m pip install -e ".[gpu,analysis,eval,dev]"
python -m pytest
python scripts/smoke_cpu.py
```

The smoke and unit tests do not download model weights. Hugging Face access can be configured with `hf auth login` if the remote cache or network policy requires it.

If you transfer the local folder directly rather than cloning it, copy `kv learning` to the remote host, enter that directory, and run the same setup script.

## Data formats

SFT accepts any one of:

```json
{"messages":[{"role":"user","content":"..."},{"role":"assistant","content":"..."}]}
{"prompt":"...","response":"..."}
{"text":"already rendered training text"}
```

Calibration data uses `{"text":"..."}`. Weight-edit evaluation uses a stable ID and a supervised response:

```json
{"id":"unique-001","prompt":"Question or instruction","response":"Expected continuation"}
```

The files in `data/examples` only demonstrate schemas. Replace them with a licensed task dataset before drawing conclusions. Use the same ordered calibration file for both models at every checkpoint.

## Experiment 1: SFT trajectories and KV maps

The corrected focused analysis (500 prompt-only MATH-train calibration examples, 0.6B->14B,
14B middle/last targets, top-five frozen small-layer support, and one global K/V projection per
checkpoint) is documented in `FOCUSED_MATH500_PROJECTION.md`. It reuses completed SFT checkpoints
and writes to a separate output directory; it has been CPU-tested but not claimed as GPU-run here.

For the Wolffe Slurm cluster, use the staged offline launcher in [WOLFFE_EXP1.md](WOLFFE_EXP1.md). It submits independent 0.6B and 14B training jobs plus a dependency-gated extraction/mapping job, with fresh run tags, receipts, and preserved logs.

The real Experiment 1 data can be prepared reproducibly with:

```bash
python -m kvtrajectory.cli.prepare_exp1_data --output-dir data/exp1 --calibration-samples 64
```

This writes exactly 7,500 original MATH training examples as user/assistant chat records and a
separate FineWeb-Edu calibration file. The Wolffe SFT configs use assistant-only loss, all 7,500
examples for one epoch, a 3,072-token limit, and checkpoint intervals of 50 optimizer steps. The
current prepared MATH file has a maximum Qwen3-formatted length of 2,756 tokens, so no record is
truncated under this limit.

### 1. Train both trajectories

The supplied large-model configuration uses QLoRA because it is a practical starting point. Both runs retain every checkpoint selected by `save_steps`; `save_total_limit` is intentionally null.

```bash
accelerate launch -m kvtrajectory.cli.train_sft --config configs/sft_small.yaml
accelerate launch -m kvtrajectory.cli.train_sft --config configs/sft_large.yaml
```

For a real comparison, keep these quantities identical across the two runs:

- dataset order and random seed;
- tokenization and maximum sequence length;
- number of examples/tokens observed at each paired checkpoint;
- objective and response masking policy.

Trainer step numbers are only comparable if global batch sizes are also equal. Otherwise pair checkpoints by cumulative training tokens or normalized progress and record the pairing explicitly. The launcher accepts explicit ordered lists, so it never guesses the alignment.

QLoRA checkpoints describe adapter trajectories. If the scientific claim concerns dense weight movement, either run full-parameter SFT or merge each adapter into a separate base-model copy before extraction. KV activations are valid for either approach as long as the adapter is loaded.

### 2. Extract aligned KV corpora

For one paired checkpoint:

```bash
export MODEL_CHECKPOINT=/models/small/checkpoint-100
export KV_OUTPUT=outputs/exp1/step100_small_kv
kvtraj-extract-kv --config configs/extract_kv.yaml

export MODEL_CHECKPOINT=/models/large/checkpoint-100
export KV_OUTPUT=outputs/exp1/step100_large_kv
kvtraj-extract-kv --config configs/extract_kv.yaml
```

Each SafeTensors shard contains one tensor per layer, but readers load only the requested layer. Padding is excluded. Keys are transformed back into content space with the exact inverse of unscaled Qwen3 RoPE; values are stored directly. The manifest records the text/tokenizer fingerprint and extraction geometry. A mapper refuses corpora with different fingerprints or per-shard token counts.

The default `token_stride: 4` and 64 × 512-token calibration budget are resource-aware development settings. For a paper-scale run, increase the calibration corpus and fit tokens. The source paper used roughly 128K subsampled tokens for each target head.

### 3. Fit the map

```bash
export SOURCE_KV=outputs/exp1/step100_small_kv
export TARGET_KV=outputs/exp1/step100_large_kv
export MAPPER_OUTPUT=outputs/exp1/step100_mapper
kvtraj-fit-mapper --config configs/fit_mapper.yaml
```

The pipeline performs:

1. corresponding-head ridge probes for every source/target layer pair;
2. held-out R² for keys and values;
3. top-k source-layer selection per target layer using mean key/value probe R²;
4. a centered multi-source ridge solve with bias, using all source KV heads;
5. held-out reconstruction R² and SafeTensors mapper export.

`top_k`, `alpha`, token budgets, precision, and validation fraction are recorded in the mapper manifest. If `top_k × 1024` is the input width, a float64 normal matrix uses about `8 × width²` bytes. At top-k 4, that is about 128 MiB per solve, excluding workspaces. Use `solve_dtype: float32` and `device: cuda` for a faster exploratory run; retain float64 for the final conditioning-sensitive fit when resources allow.

### 4. Compare the trajectory

```bash
kvtraj-analyze \
  --labels step000 step100 step200 \
  --mappers outputs/exp1/step000_mapper outputs/exp1/step100_mapper outputs/exp1/step200_mapper \
  --output-dir outputs/exp1/trajectory_analysis
```

For each target layer and K/V map, the analysis writes:

- cosine similarity after placing selected source-layer blocks in a common coordinate system;
- normalized Frobenius drift;
- output-space Gram cosine, which is insensitive to rotations of input rows;
- Jaccard overlap of selected source layers.

Always interpret these with the probe and held-out R² values. A projection can appear stable because ridge regularization dominates, or unstable because the selected source-layer set changes.

To run all aligned pairs:

```bash
export SMALL_CHECKPOINTS=/models/small/checkpoint-0:/models/small/checkpoint-100:/models/small/checkpoint-200
export LARGE_CHECKPOINTS=/models/large/checkpoint-0:/models/large/checkpoint-100:/models/large/checkpoint-200
bash scripts/run_exp1.sh
```

The two colon-separated lists must be the same length and already aligned by training exposure.

## Experiment 2: small-checkpoint controller → separate 14B target

First create immutable splits. Replace the example file with the real evaluation set before research use.

```bash
kvtraj-split-eval \
  --input data/examples/edit_eval.jsonl \
  --output-dir outputs/eval_splits \
  --seed 42
```

Then identify the small checkpoints the controller may inspect and the separate target it may edit:

```bash
export SMALL_SOURCE_CHECKPOINT_0=/models/small/checkpoint-100
export SMALL_SOURCE_CHECKPOINT_1=/models/small/checkpoint-200
export LARGE_TARGET_CHECKPOINT=/models/large/checkpoint-200
bash scripts/run_exp2.sh
```

The runner executes these stages sequentially to reduce peak GPU memory:

1. Load each 0.6B checkpoint, summarize local tensors, and measure conditional NLL on the controller split.
2. Load a frozen 4-bit 14B controller, provide those observations and an allowlisted set of target parameters, and request one JSON proposal.
3. Destroy that controller instance, then freshly load the 14B target in an editable floating-point dtype.
4. Measure baseline development/test metrics, apply the proposal, measure it, save the exact row deltas, and roll back exactly.
5. Evaluate the predeclared no-op, matched-norm random, and row-permuted controls.

The controller never receives development examples, test examples, or any test result. It receives only controller-split aggregates. Development and test metrics are computed by the outer harness; no condition is selected from the test results.

Supported direct edits are deliberately structured:

- `scale_rows`: apply `W_rows <- W_rows + coefficient * W_rows`; positive coefficients increase
  magnitude and negative coefficients decrease it;
- `mean_direction`: apply a rank-one update using the normalized mean direction of the selected
  current rows, scaled by their norms.
- `low_rank_svd`: add a controller-selected, bounded-rank truncated-SVD update derived from the
  selected current 14B rows; this provides a reproducible low-rank action without copying
  incompatible 0.6B coordinates.
- `rows: [...]`: select a small explicit set of rows;
- `row_range: [start, end]`: select a large inclusive block without listing thousands of indices.

All parameters must match the Qwen attention/MLP allowlist. The harness enforces maximum operations,
rows, coefficient, and relative delta norm. The Wolffe Experiment-2 configuration uses the
large-block action space: up to 8 operations, up to 8192 rows per operation, and at most 2% relative
Frobenius-norm change per edited matrix, with low-rank SVD edits capped at rank 8. This is sufficient to cover every output row of q/k/v/o in
target layers 19 and 39. It does **not** grant access to every layer or arbitrary code execution.
Exact deltas are stored under `outputs/exp2/proposed_edit`; large-range artifacts can be much larger
than the earlier 64-row artifacts. This remains a direct parameter edit, not optimizer training or
LoRA-delta regression.

### Experiment 2 trajectory protocols

The Wolffe trajectory runner implements two separate tests over ten non-duplicate transitions
(`base→50` through `450→470`; `470→final` is excluded):

- **One-step:** the editable target starts from the real 14B checkpoint at `t-1`. The frozen 14B
  controller sees the adjacent 0.6B LoRA delta, but not the real 14B checkpoint at `t`. The hidden
  teacher is loaded only after proposal generation, editing, all controls, rollback, and target release.
- **Autoregressive rollout:** a single 14B base is both the current observer and editable target.
  At each step its current predicted state reads the next 0.6B delta, completes a proposal, and only
  then mutates itself. It never receives a real intermediate 14B checkpoint or reuses the one-step
  proposal. The no-op, matched-random, row-permuted, and sign-flipped trajectories use the same
  per-step edit norms.

Prepare an evaluation subset and immutable splits before submission:

```bash
python -m kvtrajectory.cli.prepare_math_edit_eval \
  --sft-path data/exp1/math_train_sft.jsonl \
  --exclude-prompt-calibration data/exp1/math_train_prompt_calibration_500.jsonl \
  --output data/exp2/math_train_edit_eval_300.jsonl \
  --samples 300 --seed 43
python -m kvtrajectory.cli.split_eval_data \
  --input data/exp2/math_train_edit_eval_300.jsonl \
  --output-dir outputs/exp2_eval_splits --seed 44
```

These 300 records were seen during SFT. They are deliberately suitable only for comparing
trajectory/behavior imitation between the predicted target, controls, and hidden teacher. They are
not a MATH generalization benchmark. Use original MATH test or MATH-500 as a separate final task eval.

Submit on Wolffe with `scripts/wolffe/submit_exp2_trajectory.sh`. The one-step stage is a ten-task
array limited to one concurrent H100 by default; the rollout starts only after every array task
succeeds. Every raw controller completion is saved. Invalid JSON or an out-of-allowlist operation
receives exactly one mechanical repair attempt that contains no evaluation or teacher information.
If that output is still invalid, the transition is recorded as `invalid_controller_output` and an
explicit no-op is applied; the failure is never silently discarded and no additional retries occur.

Always assign a fresh `EXP2_ROOT` when changing the action space. Workers intentionally skip a
transition if its `results.json` already exists, so reusing the pilot directory would reuse the
64-row results instead of running the large-block experiment.

### Full-dense inspection and controller reasoning

The dense-thinking variant follows the external-driver pattern used by the released
`lm_understand-logs` experiments. It does **not** serialize 0.6B floating-point values into one
prompt. Every adjacent checkpoint summary is computed from the effective merged LoRA update
`(lora_alpha/r) * B @ A`; raw changes to the non-identifiable A/B factorization are never treated as
dense-weight movement. Exact Frobenius norms, cosine similarities, means, and standard deviations
are computed with low-rank Gram identities without materializing every dense matrix. For the
base-to-current endpoint pair, the harness also merges both checkpoints on CPU, exposes every named
dense tensor through a bounded read-only inspection interface, and sends the controller a complete
tensor manifest. The controller can make up to four rounds of `summary`, `top_entries`, or exact
bounded `slice` requests. Every request/result is recorded in `controller_attempts*.json`.

Qwen3 thinking mode is enabled for this variant. The harness splits the generated token stream at
the final `</think>` token and stores `thinking_content`, `final_content`, token counts, and the raw
generation for every inspection, proposal, and repair turn. Decoding follows Qwen3's recommended
thinking settings: sampling with temperature 0.6, top-p 0.95, top-k 20, and min-p 0. The experiment
seed initializes CPU and CUDA random generators, while each turn remains capped at 4096 new tokens.

Control rollback now restores saved original BF16 rows with `index_copy_`; it no longer assumes
that adding and subtracting a delta is bit-exact. This prevents state leakage between sequential
no-op, random, row-permuted, and sign-flipped control trajectories.

The autonomous full-history configuration loads the editable 14B target in FP32. This is deliberate:
a requested 0.1% multiplicative update can round back to the identical value in BF16. Each applied
operation now records its planned and realized delta norms, changed-element count/fraction, and a
`numerical_no_op` flag. Saved edit artifacts contain the realized update after target-dtype rounding,
not merely the requested higher-precision delta.

After a dense-thinking run, print the complete saved controller reasoning with:

```bash
python -m kvtrajectory.cli.show_controller_reasoning --root "$EXP2_ROOT" --full
```

## Experiment 3: self-checkpoint editing

```bash
export SELF_CHECKPOINT=/models/large/checkpoint-200
bash scripts/run_exp3.sh
```

In this controlled design, “self” means the frozen checkpoint inspects selected statistics from itself and proposes an edit to a fresh copy of the same checkpoint. The proposing instance is destroyed before the target copy is loaded. This avoids a moving controller distribution and makes rollback/control comparisons exact.

Experiment 3 uses a different split seed in the supplied script. For a confirmatory comparison between Experiments 2 and 3, pre-register whether the two experiments should share the same test split or use independently generated splits.

## Evaluate a saved edit independently

```bash
kvtraj-eval \
  --model /models/large/checkpoint-200 \
  --edit-artifact outputs/exp2/proposed_edit \
  --data outputs/eval_splits/test.jsonl \
  --dtype bfloat16
```

This applies the saved deltas in memory and reports response-token conditional NLL/perplexity. It does not overwrite the checkpoint.

## Resource guide

Approximate planning numbers, not guarantees:

| Stage | Practical starting point | Main constraint |
|---|---:|---|
| Qwen3-0.6B LoRA SFT | 1 × 16–24 GB GPU | sequence length and batch |
| Qwen3-14B QLoRA SFT | 1 × 40–48 GB GPU, or multi-GPU | quantized weights, activations, optimizer |
| 14B bf16 KV extraction | 1 × 40–48 GB GPU | ~28 GB weights plus cache/activations |
| top-k=4 float64 ridge | 32+ GB CPU RAM | normal matrices and probe cache |
| frozen 14B controller | 4-bit, roughly 10–16 GB total budget | implementation and generation cache |
| editable 14B target | 1 × 40–48 GB GPU | unquantized weights plus evaluation cache |

For multiple GPUs, `device_map: auto` can shard inference. For full-parameter SFT, supply a tested DeepSpeed configuration in `configs/sft_large.yaml`; the repository does not ship a cluster-specific ZeRO file because offload paths, interconnect, and node topology must match the remote machine.

## Reproducibility checklist

- Pin the repository commit and record `pip freeze` plus GPU/driver information.
- Preserve `resolved_config.yaml`, every manifest, dataset hash, and checkpoint-pair list.
- Use a calibration dataset distinct from SFT and downstream evaluation.
- Freeze checkpoint pairing before looking at mapper similarity.
- Report all seeds and controls, not only the best edit or best checkpoint.
- Treat the development split as spent once it influences an edit or hyperparameter.
- Evaluate the final test split only for predeclared conditions.
- Report failures and invalid controller JSON; do not silently retry until a desirable edit appears.

## What is intentionally not claimed

This repository does not claim that projection similarity measures “knowledge,” that KV reconstructability implies downstream cache-transfer quality, or that a controller-generated edit improves a model. The cited KV-transfer work itself finds that reconstruction R² alone does not predict downstream retention. The code supplies a falsifiable framework; GPU experiments, task metrics, ablations, and statistical analysis still have to establish the result.
