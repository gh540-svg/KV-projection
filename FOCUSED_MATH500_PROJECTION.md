# Focused 500-sample MATH-train projection trajectory

This is the corrected primary Experiment 1 analysis. It does **not** overwrite the completed
64-sample FineWeb analysis, which remains a reverse-control/pilot artifact.

## Scientific definition

- Direction: Qwen3-0.6B KV -> Qwen3-14B KV.
- Calibration: 500 deterministic prompt-only examples selected without replacement from the
  same 7,500-row MATH training JSONL used for SFT (`seed=42`). Assistant solutions are excluded.
- Mapper fit/validation: prompt-level 80/20 split (400/100 prompts), identical at every checkpoint.
- Target layers: the one-based middle and last Qwen3-14B layers (zero-based `(L-1)//2` and
  `L-1`; for 40 layers these are 19 and 39).
- Source selection: each selected 14B target layer chooses the top five Qwen3-0.6B source layers
  by the mean of held-out, head-averaged key and value single-source R2.
- The top-five sets are discovered at the base checkpoint and frozen for every later checkpoint,
  keeping projection coordinates comparable across training time.
- Keys are RoPE-stripped; values are mapped directly. Ridge uses `alpha=0.01` in float64.
- Each checkpoint saves one zero-aligned global key projection and one global value projection.
  With 12 labels, trajectory analysis writes 66 checkpoint pairs x 2 kinds = 132 rows.

The calibration data reuses the SFT training distribution by explicit design. It must not be
presented as a generalization evaluation. Use MATH test/MATH-500 separately for mapped-cache
downstream evaluation.

## Implementation status

- Implemented and CPU-tested locally.
- Existing SFT checkpoints are reused; no SFT retraining is required.
- GPU extraction and focused fitting have not been run by the repository authoring environment.
- The focused run writes to `exp1_math500_focused_small_to_large/` under the existing run root.

## Prepare the fixed 500-prompt calibration file on Wolffe

```bash
export PROJECT_DIR="/bigdata/users/22173342/experiments/EvoStrategy/qwen3_continual_baselines/kv_learning_math_exp1_7500_20261103_173614"
export PYTHON_ENV="$HOME/conda-envs/esdgrpo310"
cd "$PROJECT_DIR"

"$PYTHON_ENV/bin/python" -m kvtrajectory.cli.prepare_math_calibration \
  --sft-path "$PROJECT_DIR/data/exp1/math_train_sft.jsonl" \
  --output "$PROJECT_DIR/data/exp1/math_train_prompt_calibration_500.jsonl" \
  --samples 500 \
  --seed 42

wc -l "$PROJECT_DIR/data/exp1/math_train_prompt_calibration_500.jsonl"
```

## Submit analysis only on an H100

```bash
export PROJECT_DIR="/bigdata/users/22173342/experiments/EvoStrategy/qwen3_continual_baselines/kv_learning_math_exp1_7500_20261103_173614"
export RUN_ROOT="$PROJECT_DIR/outputs/exp1_math_2epoch_scratch_20261105_201004"
export PYTHON_ENV="$HOME/conda-envs/esdgrpo310"
export QWEN_SMALL_MODEL="$PROJECT_DIR/models/Qwen3-0.6B"
export QWEN_LARGE_MODEL="$PROJECT_DIR/models/Qwen3-14B"
export CALIBRATION_DATA_PATH="$PROJECT_DIR/data/exp1/math_train_prompt_calibration_500.jsonl"

cd "$PROJECT_DIR"
bash scripts/wolffe/submit_exp1_math500_focused.sh
```

The worker is resumable at completed-manifest boundaries. Never point `FOCUSED_OUTPUT_ROOT` at
the older `exp1/` directory.
