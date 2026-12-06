# Implementation status

Date: 2026-12-01

## Experiment 1 — implemented and CPU-tested at synthetic scale

- Qwen3 SFT/QLoRA with step checkpoints, resumability, and resolved configs.
- Layer-addressable sharded KV extraction from Transformers caches.
- Exact inverse for the unscaled Qwen3 RoPE used by Qwen3-0.6B and Qwen3-14B.
- Corresponding-head, single-source-layer held-out R² probes.
- Top-k source-layer selection from the mean key/value probe score.
- Centered, streamed, closed-form per-output ridge mapping with a bias term.
- Held-out key/value reconstruction R².
- Projection-weight cosine, normalized drift, output-Gram cosine, and selected-layer Jaccard across checkpoints.
- Synthetic end-to-end tests. No real Qwen checkpoint was downloaded or run locally.

Differences from arXiv:2608.03893 are explicit: this repository studies checkpoint trajectories rather than serving-time cache transfer; its default calibration set is small; and its mapper stores one joint multi-output solve, mathematically equivalent to independent target-output solves with shared X. Downstream transferred-cache decoding is not implemented in this version.

## Experiment 2 — three GPU variants complete; autonomous trajectory v4 implemented locally

- Frozen 14B controller generation with structured JSON proposals.
- Exact adjacent small-model LoRA-delta summaries and controller-split conditional-NLL measurements.
- A separately loaded, editable 14B target.
- `scale_rows` and `mean_direction` edits over either explicit rows or inclusive large row ranges.
- Regex allowlist, coefficient/row/operation/norm limits, exact rollback, compact delta artifacts.
- Ten one-step transitions from base→50 through 450→470. Each starts from the real previous
  14B checkpoint and loads the hidden next 14B checkpoint only after proposal/edit/control completion.
- Strict autoregressive rollout from the 14B base. At each step the current predicted 14B state
  observes the next 0.6B delta, finishes a proposal, and then edits itself; real 14B intermediate
  checkpoints and one-step proposals are not used to choose rollout edits.
- Predeclared no-op, random matched-norm, row-permuted, and sign-flipped controls.
- Immutable controller/development/test splits with hashes; test examples/results are never sent to the controller.
- Every raw controller completion is retained. Mechanical JSON/candidate validation permits exactly
  one repair call containing only the original completion, validation errors, legal candidates, and
  safety bounds. A second failure is recorded as `invalid_controller_output` and becomes an explicit
  no-op instead of blocking the remaining trajectory.

The completed 64-row pilot ran all ten one-step transitions and the strict rollout on the remote
14B GPU target. It produced essentially no trajectory imitation: most one-step edits were no-ops or
negligible, and the rollout stayed at the base-model NLL while the hidden teacher improved. These are
negative pilot results, not evidence that cross-model trajectory prediction is impossible.

The completed large-block v2 action space allowed up to eight operations and 8192 rows per operation, with
an inclusive `row_range` representation and a 2% per-matrix relative delta-norm cap. It can cover all
output rows of q/k/v/o in target layers 19 and 39. Its GPU run edited as many as 24,576 rows per
transition but produced only two negligible one-step improvements and zero rollout improvement.
This demonstrates that action-space coverage was not the primary bottleneck. It still does not
regress the complete 14B LoRA delta or report full
parameter-delta cosine. The included MATH edit-evaluation builder uses
SFT-training-distribution examples, so its scores measure trajectory imitation rather than generalization.

Dense-thinking v3 completed all ten one-step jobs and its strict rollout on GPU. It merges both 0.6B
endpoints into float32 dense CPU models, gives the controller a complete parameter manifest and up
to four bounded full-tensor inspection rounds, enables Qwen3 thinking, and uses Qwen3's recommended
thinking-mode sampling parameters. Every reasoning trace, final JSON, inspection
query, and tool result is persisted. It also replaces additive BF16 rollback with exact saved-row
restoration to prevent control-condition contamination. Six of ten one-step edits improved NLL, but
the mean gain was only 0.000246. The rollout moved from 0.996809 to 0.997381 while the hidden final
teacher reached 0.381958. Nine of ten rollout steps requested no dense inspection; the only inspected
step worsened NLL.

Autonomous trajectory v4 is implemented and locally tested but has not been run on GPU. The 14B
controller receives the visible 0.6B SFT history through the current step and may inspect the current
dense transition. Its prompt contains no projection result or cross-model layer mapping. All 40 target
layers and q/k/v/o/gate/up/down modules are legal candidates, so target-layer and module selection are
controller decisions. Hidden future 14B checkpoints and evaluation results remain inaccessible during
proposal generation. The candidate catalog is represented compactly to fit the expanded search space.

The current focused design is `exp2_base_full_history`. One unquantized bf16 original Qwen3-14B
controller observes the complete 0.6B SFT history from base through step 470 and the original 14B's
controller-split behavior. It proposes one edit to a separately loaded, initially identical original
14B target. No 14B SFT checkpoint or hidden 14B teacher is loaded. Development/test metrics and
predeclared controls are computed only after the proposal. This focused design is locally tested and
has not been submitted to the GPU cluster.

## Experiment 3 — runnable self-edit variant, not empirically validated

- The controller inspects selected parameters and controller-split behavior from its own frozen snapshot.
- The proposing instance is discarded before a fresh target copy is loaded and edited.
- The same safety, control, rollback, and leakage rules as Experiment 2 apply.

“Self-edit” therefore means an immutable snapshot proposes edits to a separate fresh copy of the same checkpoint. The live inference instance never mutates itself while generating the proposal; this is deliberate to keep the causal comparison auditable.

## Known research limitations

- Conditional NLL is a cheap first-pass evaluator, not a substitute for task-specific accuracy, generation-quality, or safety benchmarks.
- QLoRA checkpoints contain adapter trajectories. For claims about dense weight trajectories, merge adapters or run full-parameter SFT and record that choice.
- Mapper similarity can be dominated by ridge conditioning and selected source layers; always report probe R², held-out R², and the random/control baselines alongside similarity.
- A 14B editable bf16 target needs roughly 28 GB just for weights; controller, activations, cache, and evaluation add substantial memory. Sequential loading reduces peak memory but increases runtime.
- Experiment 2's 64-row, large-block, and dense-thinking variants have GPU results; autonomous v4
  and Experiment 3 remain unvalidated on GPU. Do not generalize from the MATH-training-distribution
  evaluation subset.
