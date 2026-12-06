from __future__ import annotations

import json
from types import SimpleNamespace

import torch
from safetensors.torch import save_file

from kvtrajectory.data_prep import prepare_math_edit_eval
from kvtrajectory.editing import experiment
from kvtrajectory.editing.inspect import inspect_adapter_transition


def _save_lora_checkpoint(path, a, b, *, rank=2, alpha=2):
    path.mkdir(parents=True, exist_ok=True)
    path.joinpath("adapter_config.json").write_text(
        json.dumps({"r": rank, "lora_alpha": alpha, "use_rslora": False}),
        encoding="utf-8",
    )
    save_file(
        {
            "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": a,
            "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": b,
        },
        path / "adapter_model.safetensors",
    )


def test_adapter_transition_treats_dense_base_as_zero(tmp_path):
    base = tmp_path / "base"
    current = tmp_path / "checkpoint-50"
    base.mkdir()
    a = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    b = torch.arange(6, dtype=torch.float32).reshape(3, 2)
    _save_lora_checkpoint(
        current,
        a,
        b,
    )

    summary = inspect_adapter_transition(str(base), str(current), max_tensors=4)

    assert summary["previous_is_dense_base"] is True
    assert summary["tensor_count"] == 1
    assert summary["global_delta_l2"] == summary["global_current_l2"]
    assert summary["representation"].startswith("effective_merged_lora_update")
    entry = summary["top_tensor_deltas"][
        "base_model.model.layers.0.self_attn.q_proj"
    ]
    assert entry["previous_l2"] == 0.0
    assert entry["delta_l2"] > 0
    expected = b @ a
    assert abs(entry["delta_l2"] - torch.linalg.vector_norm(expected).item()) < 1e-5


def test_adapter_transition_uses_effective_ba_not_factor_norms(tmp_path):
    previous = tmp_path / "checkpoint-50"
    current = tmp_path / "checkpoint-100"
    a = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    b = torch.eye(2)
    _save_lora_checkpoint(previous, a, b)
    # This reparameterization changes both factors but keeps B@A identical.
    _save_lora_checkpoint(current, 2.0 * a, 0.5 * b)

    summary = inspect_adapter_transition(str(previous), str(current), max_tensors=4)

    assert summary["global_delta_l2"] < 1e-10
    entry = next(iter(summary["top_tensor_deltas"].values()))
    assert entry["endpoint_cosine"] > 0.999999


def test_math_edit_eval_excludes_projection_calibration(tmp_path):
    sft = tmp_path / "sft.jsonl"
    calibration = tmp_path / "calibration.jsonl"
    output = tmp_path / "eval.jsonl"
    rows = [
        {
            "id": f"row-{index}",
            "messages": [
                {"role": "user", "content": f"prompt {index}"},
                {"role": "assistant", "content": f"answer {index}"},
            ],
        }
        for index in range(6)
    ]
    sft.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    calibration.write_text(
        json.dumps({"metadata": {"source_id": "row-2"}}) + "\n",
        encoding="utf-8",
    )

    manifest = prepare_math_edit_eval(
        sft,
        output,
        samples=5,
        seed=3,
        exclude_prompt_calibration=calibration,
    )

    selected = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert manifest["rows"] == 5
    assert all(row["metadata"]["source_id"] != "row-2" for row in selected)
    assert all(row["prompt"].startswith("prompt") for row in selected)


def test_all_layer_candidate_space_includes_attention_and_mlp(monkeypatch):
    monkeypatch.setattr(
        experiment.AutoConfig,
        "from_pretrained",
        lambda _: SimpleNamespace(
            num_hidden_layers=3,
            hidden_size=16,
            intermediate_size=32,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
        ),
    )
    config = SimpleNamespace(
        target_model="unused",
        target_base_model_override="unused",
        candidate_layers="all",
        candidate_modules=["self_attn.q_proj", "mlp.gate_proj", "mlp.down_proj"],
    )

    candidates = experiment._candidate_parameters(config)

    assert len(candidates) == 9
    assert {item["parameter"].split(".")[2] for item in candidates} == {"0", "1", "2"}
    assert any(item["parameter"].endswith("mlp.gate_proj.weight") for item in candidates)


def test_source_observations_include_only_visible_trajectory_history(monkeypatch, tmp_path):
    base = tmp_path / "base"
    trajectory_dir = tmp_path / "trajectory"
    checkpoint_50 = trajectory_dir / "checkpoint-50"
    checkpoint_100 = trajectory_dir / "checkpoint-100"
    checkpoint_150 = trajectory_dir / "checkpoint-150"
    for path in (base, checkpoint_50, checkpoint_100, checkpoint_150):
        path.mkdir(parents=True)
    for index, checkpoint in enumerate(
        (checkpoint_50, checkpoint_100, checkpoint_150), start=1
    ):
        _save_lora_checkpoint(
            checkpoint,
            torch.full((2, 2), float(index)),
            torch.eye(2),
        )
    monkeypatch.setattr(
        experiment,
        "load_model",
        lambda *args, **kwargs: SimpleNamespace(model=object(), tokenizer=object()),
    )
    monkeypatch.setattr(
        experiment,
        "evaluate_file",
        lambda *args, **kwargs: {"mean_nll": 1.0},
    )
    config = SimpleNamespace(
        source_checkpoints=[str(checkpoint_50), str(checkpoint_100)],
        source_trajectory_dir=str(trajectory_dir),
        source_trajectory_steps=[50, 100, 150],
        source_base_model_override=str(base),
        source_tokenizer_source=str(base),
        target_dtype="float32",
        target_device_map="cpu",
        attn_implementation="sdpa",
        max_eval_length=32,
        max_source_eval_samples=1,
        inspect_max_tensors=4,
    )

    observations = experiment._source_observations(config, tmp_path / "unused.jsonl")

    history = observations[0]
    assert history["kind"] == "small_model_sft_trajectory_visible_so_far"
    assert [item["to"] for item in history["transitions"]] == [
        "checkpoint-50",
        "checkpoint-100",
    ]
    assert "projection" not in str(history).lower()


def test_base_full_history_config_uses_only_original_14b(monkeypatch):
    monkeypatch.setenv("QWEN_LARGE_MODEL", "/models/qwen3-14b-base")
    monkeypatch.setenv("QWEN_SMALL_MODEL", "/models/qwen3-0.6b-base")
    monkeypatch.setenv("RUN_ROOT", "/runs/exp1")
    monkeypatch.setenv("EXP2_FULL_HISTORY_OUTPUT", "/runs/exp2/base_full_history")
    monkeypatch.setenv("EXP2_SPLIT_DIR", "/runs/exp2/splits")

    config = experiment.EditExperimentConfig.from_yaml(
        "configs/wolffe/exp2_base_full_history.yaml"
    )

    assert config.controller_model == config.target_model == "/models/qwen3-14b-base"
    assert config.teacher_model is None
    assert config.controller_quantization_bits is None
    assert config.target_dtype == "float32"
    assert config.candidate_layers == "all"
    assert config.controller_observe_target_behavior is True
    assert config.controller_autonomous_self_improvement is True
    assert all("qwen3-14b" not in checkpoint for checkpoint in config.source_checkpoints)
