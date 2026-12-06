"""Measure the test NLL contribution of the eight editable attention projections."""

import argparse
import math
from contextlib import contextmanager
from pathlib import Path

import torch
from peft.tuners.lora.layer import LoraLayer

from kvtrajectory.editing.experiment import _validate_splits
from kvtrajectory.evaluation import evaluate_file
from kvtrajectory.io import atomic_json_dump, sha256_file
from kvtrajectory.modeling import load_model


@contextmanager
def restricted_teacher(model):
    """Keep the real step-50 adapter active only on the v3 allowlist."""
    if list(model.peft_config) != ["default"]:
        raise ValueError("Expected exactly one adapter named default")
    config = model.peft_config["default"]
    if config.bias != "none" or config.modules_to_save or getattr(config, "use_dora", False):
        raise ValueError("Expected the experiment's bias-free LoRA adapter")

    expected = {
        f"layers.{layer}.self_attn.{projection}_proj"
        for layer in (19, 39)
        for projection in ("q", "k", "v", "o")
    }
    selected = []
    other = []
    for name, module in model.named_modules():
        if not isinstance(module, LoraLayer):
            continue
        if module.merged or module.disable_adapters or list(module.active_adapters) != ["default"]:
            raise ValueError(f"Expected an active, unmerged adapter at {name}")
        if any(name == suffix or name.endswith("." + suffix) for suffix in expected):
            selected.append(name)
        else:
            other.append(module)
    for suffix in expected:
        if sum(name == suffix or name.endswith("." + suffix) for name in selected) != 1:
            raise ValueError(f"Expected exactly one step-50 LoRA module for {suffix}")
    if not other:
        raise ValueError("The full teacher has no additional LoRA modules")
    try:
        for module in other:
            module.enable_adapters(False)
        yield sorted(selected)
    finally:
        for module in other:
            module.enable_adapters(True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not (args.adapter / "adapter_config.json").is_file():
        parser.error(f"Missing adapter_config.json under {args.adapter}")
    if not (args.base / "config.json").is_file():
        parser.error(f"Missing config.json under {args.base}")
    test = _validate_splits(args.splits)["test"]
    if not torch.cuda.is_available():
        raise RuntimeError("Run this worker inside a GPU allocation")
    print(f"Loading {args.adapter} on {torch.cuda.get_device_name(0)}", flush=True)
    loaded = load_model(
        str(args.adapter), base_model_override=str(args.base), tokenizer_source=str(args.base),
        dtype="bfloat16", device_map={"": 0}, attn_implementation="sdpa",
    )

    def score(label):
        result = evaluate_file(
            loaded.model, loaded.tokenizer, test, max_length=1024, max_samples=32,
        )
        if not math.isfinite(result["mean_nll"]):
            raise ValueError(f"Non-finite NLL for {label}")
        print(f"{label:22} NLL={result['mean_nll']:.8f} tokens={result['tokens']}", flush=True)
        return result

    with loaded.model.disable_adapter():
        base = score("base")
    with restricted_teacher(loaded.model) as selected:
        restricted = score("restricted_teacher")
    full = score("full_teacher")
    if len({(r["tokens"], r["samples"]) for r in (base, restricted, full)}) != 1:
        raise ValueError("The three conditions scored different numbers of tokens or samples")
    restricted_gain = base["mean_nll"] - restricted["mean_nll"]
    full_gain = base["mean_nll"] - full["mean_nll"]
    fraction = restricted_gain / full_gain if full_gain > 0 else None
    atomic_json_dump({
        "transition": "base_to_step_50", "base_path": str(args.base),
        "adapter_path": str(args.adapter), "test_file": str(test), "test_sha256": sha256_file(test),
        "max_samples": 32, "max_length": 1024, "selected_modules": selected,
        "base": base, "restricted_teacher": restricted, "full_teacher": full,
        "restricted_gain": restricted_gain, "full_gain": full_gain,
        "fraction_of_full_gain": fraction,
    }, args.output)
    print("fraction_of_full_gain =", fraction, flush=True)
    print("results =", args.output, flush=True)


if __name__ == "__main__":
    main()
