from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

from kvtrajectory.config import load_yaml, save_resolved_config
from kvtrajectory.data import load_records, tokenize_sft_dataset
from kvtrajectory.io import seed_everything
from kvtrajectory.modeling import make_quantization_config, torch_dtype


@dataclass
class SFTDataConfig:
    path: str | None = None
    dataset_name: str | None = None
    dataset_config: str | None = None
    split: str = "train"
    text_field: str = "text"
    max_samples: int | None = None
    validation_fraction: float = 0.02
    num_proc: int | None = None
    assistant_only_loss: bool = False


@dataclass
class SFTModelConfig:
    model_id: str = "Qwen/Qwen3-0.6B"
    dtype: str = "bfloat16"
    quantization_bits: int | None = None
    device_map: str | None = None
    attn_implementation: str = "sdpa"
    trust_remote_code: bool = False
    gradient_checkpointing: bool = True
    use_lora: bool = True
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    lora_target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )


@dataclass
class SFTRunConfig:
    output_dir: str = "outputs/sft/qwen3-0.6b"
    seed: int = 42
    max_length: int = 1024
    epochs: float = 1.0
    learning_rate: float = 2e-4
    weight_decay: float = 0.0
    warmup_ratio: float = 0.03
    per_device_train_batch_size: int = 2
    per_device_eval_batch_size: int = 2
    gradient_accumulation_steps: int = 8
    save_steps: int = 100
    eval_steps: int = 100
    logging_steps: int = 10
    save_total_limit: int | None = None
    deepspeed: str | None = None
    report_to: list[str] = field(default_factory=list)
    resume_from_checkpoint: str | None = None


@dataclass
class SFTExperimentConfig:
    data: SFTDataConfig
    model: SFTModelConfig
    run: SFTRunConfig

    @classmethod
    def from_yaml(cls, path: str) -> "SFTExperimentConfig":
        raw = load_yaml(path)
        return cls(
            data=SFTDataConfig(**raw.get("data", {})),
            model=SFTModelConfig(**raw.get("model", {})),
            run=SFTRunConfig(**raw.get("run", {})),
        )


def run_sft(config: SFTExperimentConfig) -> None:
    seed_everything(config.run.seed)
    output_dir = Path(config.run.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_resolved_config(config, output_dir / "resolved_config.yaml")

    # Keep data preparation ahead of model/CUDA initialization.  In particular,
    # Dataset.map(num_proc=N) may fork worker processes; forking after CUDA has
    # been initialized is unsafe and can leave a Slurm job alive but idle.
    print(f"[sft] loading tokenizer: {config.model.model_id}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(
        config.model.model_id, trust_remote_code=config.model.trust_remote_code
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    print(f"[sft] loading records: {config.data.path or config.data.dataset_name}", flush=True)
    raw = load_records(
        path=config.data.path,
        dataset_name=config.data.dataset_name,
        dataset_config=config.data.dataset_config,
        split=config.data.split,
        max_samples=config.data.max_samples,
        seed=config.run.seed,
    )
    if not 0 <= config.data.validation_fraction < 1:
        raise ValueError("validation_fraction must be in [0, 1)")
    if config.data.validation_fraction > 0 and len(raw) > 1:
        split = raw.train_test_split(
            test_size=config.data.validation_fraction, seed=config.run.seed
        )
        raw_train, raw_eval = split["train"], split["test"]
    else:
        raw_train, raw_eval = raw, None
    print(
        f"[sft] tokenizing train={len(raw_train)} "
        f"eval={len(raw_eval) if raw_eval is not None else 0} "
        f"workers={config.data.num_proc or 1}",
        flush=True,
    )
    train_dataset = tokenize_sft_dataset(
        raw_train,
        tokenizer,
        max_length=config.run.max_length,
        text_field=config.data.text_field,
        num_proc=config.data.num_proc,
        assistant_only_loss=config.data.assistant_only_loss,
    )
    eval_dataset = (
        tokenize_sft_dataset(
            raw_eval,
            tokenizer,
            max_length=config.run.max_length,
            text_field=config.data.text_field,
            num_proc=config.data.num_proc,
            assistant_only_loss=config.data.assistant_only_loss,
        )
        if raw_eval is not None
        else None
    )
    print("[sft] tokenization complete", flush=True)

    print(f"[sft] loading model: {config.model.model_id}", flush=True)
    quantization = make_quantization_config(
        config.model.quantization_bits, config.model.dtype
    )
    model = AutoModelForCausalLM.from_pretrained(
        config.model.model_id,
        torch_dtype=torch_dtype(config.model.dtype),
        quantization_config=quantization,
        device_map=config.model.device_map,
        attn_implementation=config.model.attn_implementation,
        trust_remote_code=config.model.trust_remote_code,
        low_cpu_mem_usage=True,
    )
    print("[sft] model load complete", flush=True)
    model.config.use_cache = False
    if config.model.gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    if config.model.use_lora:
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

        if quantization is not None:
            model = prepare_model_for_kbit_training(
                model, use_gradient_checkpointing=config.model.gradient_checkpointing
            )
        lora = LoraConfig(
            r=config.model.lora_r,
            lora_alpha=config.model.lora_alpha,
            lora_dropout=config.model.lora_dropout,
            target_modules=config.model.lora_target_modules,
            task_type="CAUSAL_LM",
            bias="none",
        )
        model = get_peft_model(model, lora)
        model.print_trainable_parameters()
        print("[sft] LoRA preparation complete", flush=True)

    arguments = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=config.run.epochs,
        learning_rate=config.run.learning_rate,
        weight_decay=config.run.weight_decay,
        warmup_ratio=config.run.warmup_ratio,
        per_device_train_batch_size=config.run.per_device_train_batch_size,
        per_device_eval_batch_size=config.run.per_device_eval_batch_size,
        gradient_accumulation_steps=config.run.gradient_accumulation_steps,
        save_strategy="steps",
        save_steps=config.run.save_steps,
        eval_strategy="steps" if eval_dataset is not None else "no",
        eval_steps=config.run.eval_steps,
        logging_steps=config.run.logging_steps,
        save_total_limit=config.run.save_total_limit,
        bf16=config.model.dtype in {"bf16", "bfloat16"} and torch.cuda.is_available(),
        fp16=config.model.dtype in {"fp16", "float16"} and torch.cuda.is_available(),
        deepspeed=config.run.deepspeed,
        report_to=config.run.report_to,
        remove_unused_columns=False,
        seed=config.run.seed,
        data_seed=config.run.seed,
    )
    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer, padding=True, label_pad_token_id=-100, return_tensors="pt"
    )
    trainer = Trainer(
        model=model,
        args=arguments,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
        processing_class=tokenizer,
    )
    print(
        f"[sft] starting Trainer: examples={len(train_dataset)} "
        f"epochs={config.run.epochs}",
        flush=True,
    )
    trainer.train(resume_from_checkpoint=config.run.resume_from_checkpoint)
    print("[sft] training complete; writing final adapter", flush=True)
    trainer.save_model(str(output_dir / "final"))
    tokenizer.save_pretrained(str(output_dir / "final"))
    trainer.save_state()
    print(f"[sft] final adapter written: {output_dir / 'final'}", flush=True)

