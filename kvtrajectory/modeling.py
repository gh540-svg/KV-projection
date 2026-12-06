from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


@dataclass
class LoadedModel:
    model: Any
    tokenizer: Any
    model_id: str
    adapter_path: str | None


def torch_dtype(name: str) -> torch.dtype:
    aliases = {
        "auto": torch.float32,
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    if name not in aliases:
        raise ValueError(f"Unsupported dtype: {name}")
    return aliases[name]


def resolve_base_and_adapter(model_or_checkpoint: str) -> tuple[str, str | None]:
    checkpoint = Path(model_or_checkpoint)
    adapter_config = checkpoint / "adapter_config.json"
    if adapter_config.exists():
        with adapter_config.open("r", encoding="utf-8") as handle:
            base = json.load(handle)["base_model_name_or_path"]
        return base, str(checkpoint)
    return model_or_checkpoint, None


def make_quantization_config(bits: int | None, compute_dtype: str) -> BitsAndBytesConfig | None:
    if bits is None:
        return None
    if bits not in {4, 8}:
        raise ValueError("quantization_bits must be 4, 8, or null")
    if not torch.cuda.is_available():
        raise RuntimeError("bitsandbytes quantization requires a CUDA environment")
    kwargs: dict[str, Any] = {
        "load_in_4bit": bits == 4,
        "load_in_8bit": bits == 8,
    }
    if bits == 4:
        kwargs.update(
            bnb_4bit_compute_dtype=torch_dtype(compute_dtype),
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
    return BitsAndBytesConfig(**kwargs)


def load_model(
    model_or_checkpoint: str,
    *,
    dtype: str = "bfloat16",
    quantization_bits: int | None = None,
    device_map: str | dict[str, Any] | None = "auto",
    attn_implementation: str = "sdpa",
    trust_remote_code: bool = False,
    trainable_adapter: bool = False,
    base_model_override: str | None = None,
    tokenizer_source: str | None = None,
) -> LoadedModel:
    resolved_base, adapter = resolve_base_and_adapter(model_or_checkpoint)
    base = base_model_override or resolved_base
    quantization = make_quantization_config(quantization_bits, dtype)
    model = AutoModelForCausalLM.from_pretrained(
        base,
        torch_dtype=torch_dtype(dtype) if dtype != "auto" else "auto",
        quantization_config=quantization,
        device_map=device_map,
        attn_implementation=attn_implementation,
        trust_remote_code=trust_remote_code,
        low_cpu_mem_usage=True,
    )
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter, is_trainable=trainable_adapter)
    resolved_tokenizer_source = tokenizer_source or adapter or base
    tokenizer = AutoTokenizer.from_pretrained(
        resolved_tokenizer_source, trust_remote_code=trust_remote_code
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return LoadedModel(model=model, tokenizer=tokenizer, model_id=base, adapter_path=adapter)


def validate_qwen_kv_compatibility(source_config: Any, target_config: Any) -> dict[str, int]:
    source_heads = int(source_config.num_key_value_heads)
    target_heads = int(target_config.num_key_value_heads)
    source_dim = int(getattr(source_config, "head_dim", source_config.hidden_size // source_config.num_attention_heads))
    target_dim = int(getattr(target_config, "head_dim", target_config.hidden_size // target_config.num_attention_heads))
    if source_heads != target_heads or source_dim != target_dim:
        raise ValueError(
            "The configured production mapper requires matched KV: "
            f"source={source_heads}x{source_dim}, target={target_heads}x{target_dim}"
        )
    return {
        "num_key_value_heads": source_heads,
        "head_dim": source_dim,
        "source_layers": int(source_config.num_hidden_layers),
        "target_layers": int(target_config.num_hidden_layers),
    }

