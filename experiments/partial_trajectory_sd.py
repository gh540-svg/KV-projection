"""Partial-trajectory self-distillation for Qwen2.5-0.5B-Instruct.

The base model generates one response per training prompt without KV hooks.  The
same cached response is then truncated to 75% and 50% of its completion-token
length.  A fresh LoRA adapter is trained for every (domain, ratio) pair and is
evaluated on the same paired datasets used by the existing SPD experiments.

This runner is intentionally resumable: generated completions, adapters,
per-run metrics, and a machine-readable progress file are written incrementally.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import torch

# The local worker's ``physrl`` environment has the healthy CUDA build, while
# the base Anaconda environment has the Transformers/PEFT versions used by the
# original SPD runs.  Import torch first from physrl, then use the compatible
# pure-Python HF stack from base without importing base's broken torch DLLs.
COMPAT_SITE_PACKAGES = Path(
    r"C:\Users\Scail.WINDOWS-4FTU4OO\Documents\ChatGPT\KV learning"
    r"\vendor\hf_compat"
)
if COMPAT_SITE_PACKAGES.is_dir():
    sys.path.insert(0, str(COMPAT_SITE_PACKAGES))

from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)


DEFAULT_SPD_DIR = Path(
    r"C:\Users\Scail.WINDOWS-4FTU4OO\Desktop\distillation\AutoProf\projects"
    r"\capability-selective-distillation\scripts\gradkv"
)
LOCAL_GSM8K_DIR = Path(
    r"C:\Users\Scail.WINDOWS-4FTU4OO\Desktop\distillation\AutoProf\projects"
    r"\capability-selective-distillation\repos\methods\icot\data\gsm8k"
)


@dataclass
class RunConfig:
    model: str
    tasks: list[str]
    ratios: list[float]
    n_train: int
    n_eval: int
    epochs: int
    learning_rate: float
    lora_rank: int
    seed: int
    generation_batch_size: int
    training_batch_size: int
    max_prompt_tokens: int
    max_new_tokens: int
    max_train_tokens: int
    temperature: float
    top_p: float
    output_dir: str


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)
    os.replace(temporary, path)


class Progress:
    def __init__(self, path: Path, config: RunConfig) -> None:
        self.path = path
        self.state: dict[str, Any] = {
            "status": "starting",
            "pid": os.getpid(),
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "config": asdict(config),
            "current": {},
            "completed_runs": [],
            "error": None,
        }
        if path.exists():
            try:
                previous = json.loads(path.read_text(encoding="utf-8"))
                self.state["started_at"] = previous.get(
                    "started_at", self.state["started_at"]
                )
                self.state["completed_runs"] = previous.get("completed_runs", [])
            except (OSError, json.JSONDecodeError):
                pass
        self.update(status="running", pid=os.getpid())

    def update(self, **values: Any) -> None:
        self.state.update(values)
        self.state["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        atomic_json(self.path, self.state)

    def current(self, **values: Any) -> None:
        current = dict(self.state.get("current", {}))
        current.update(values)
        self.update(current=current)

    def complete_run(self, task: str, ratio: float, metrics_path: Path) -> None:
        key = f"{task}:partial_sd_{int(ratio * 100)}"
        done = list(self.state.get("completed_runs", []))
        if key not in done:
            done.append(key)
        self.update(completed_runs=done)
        self.current(
            task=task,
            variant=f"partial_sd_{int(ratio * 100)}",
            stage="completed",
            metrics_path=str(metrics_path),
        )


def import_spd_helpers(spd_dir: Path):
    if not (spd_dir / "ssd_subspace.py").is_file():
        raise FileNotFoundError(f"Cannot find SPD implementation in {spd_dir}")
    sys.path.insert(0, str(spd_dir))
    import ssd_subspace as spd  # type: ignore

    return spd


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_completion_ids(
    token_ids: Iterable[int], eos_token_id: int | None, pad_token_id: int | None
) -> list[int]:
    result: list[int] = []
    for token_id in token_ids:
        token_id = int(token_id)
        if pad_token_id is not None and token_id == pad_token_id:
            break
        if eos_token_id is not None and token_id == eos_token_id:
            break
        result.append(token_id)
    return result


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and isinstance(row.get("completion_ids"), list):
                rows.append(row)
    return rows


def generate_or_resume(
    model,
    tokenizer,
    prompts: Sequence[str],
    cache_path: Path,
    device: str,
    config: RunConfig,
    task: str,
    progress: Progress,
) -> list[dict[str, Any]]:
    rows = load_jsonl(cache_path)
    valid_prefix = 0
    for row, prompt in zip(rows, prompts):
        if row.get("prompt") != prompt:
            break
        valid_prefix += 1
    rows = rows[:valid_prefix]
    if cache_path.exists() and valid_prefix == 0:
        cache_path.unlink()
    if len(rows) >= len(prompts):
        print(f"[{task}] Reusing {len(prompts)} cached base-model completions", flush=True)
        return rows[: len(prompts)]

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.padding_side = "left"
    model.eval()
    start = len(rows)
    mode = "a" if start else "w"
    with cache_path.open(mode, encoding="utf-8", buffering=1) as handle:
        for offset in tqdm(
            range(start, len(prompts), config.generation_batch_size),
            desc=f"{task}: generate",
        ):
            batch_prompts = list(prompts[offset : offset + config.generation_batch_size])
            inputs = tokenizer(
                batch_prompts,
                return_tensors="pt",
                truncation=True,
                max_length=config.max_prompt_tokens,
                padding=True,
            ).to(device)
            prompt_width = int(inputs["input_ids"].shape[1])
            with torch.inference_mode():
                output = model.generate(
                    **inputs,
                    max_new_tokens=config.max_new_tokens,
                    do_sample=True,
                    temperature=config.temperature,
                    top_p=config.top_p,
                    use_cache=True,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            for index, sequence in enumerate(output):
                completion_ids = normalize_completion_ids(
                    sequence[prompt_width:].tolist(),
                    tokenizer.eos_token_id,
                    tokenizer.pad_token_id,
                )
                row = {
                    "index": offset + index,
                    "prompt": batch_prompts[index],
                    "completion_ids": completion_ids,
                    "completion": tokenizer.decode(
                        completion_ids, skip_special_tokens=True
                    ).replace("\x00", ""),
                }
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                rows.append(row)
            progress.current(
                task=task,
                variant=None,
                stage="generation",
                generated=min(offset + len(batch_prompts), len(prompts)),
                generation_total=len(prompts),
                sample_cache=str(cache_path),
            )
    tokenizer.padding_side = "right"
    return rows


class CompletionOnlyDataset(Dataset):
    def __init__(
        self,
        rows: Sequence[dict[str, Any]],
        tokenizer,
        ratio: float,
        max_prompt_tokens: int,
        max_train_tokens: int,
    ) -> None:
        self.examples: list[dict[str, torch.Tensor]] = []
        self.original_lengths: list[int] = []
        self.retained_lengths: list[int] = []
        pad_id = tokenizer.pad_token_id
        if pad_id is None:
            raise ValueError("Tokenizer must define pad_token_id")

        for row in rows:
            completion = [int(value) for value in row["completion_ids"]]
            if not completion:
                continue
            retained_count = max(1, math.floor(len(completion) * ratio))
            retained = completion[:retained_count]
            prompt_ids = tokenizer(
                row["prompt"],
                add_special_tokens=True,
                truncation=True,
                max_length=max_prompt_tokens,
            )["input_ids"]

            # Always preserve the retained trajectory.  When the combined
            # sequence exceeds the original 256-token training limit, trim the
            # left side of the prompt and keep its task marker/answer suffix.
            retained = retained[:max_train_tokens]
            prompt_budget = max_train_tokens - len(retained)
            prompt_ids = prompt_ids[-prompt_budget:] if prompt_budget > 0 else []
            input_ids = prompt_ids + retained
            labels = [-100] * len(prompt_ids) + retained.copy()
            attention_mask = [1] * len(input_ids)
            padding = max_train_tokens - len(input_ids)
            input_ids.extend([pad_id] * padding)
            labels.extend([-100] * padding)
            attention_mask.extend([0] * padding)

            self.examples.append(
                {
                    "input_ids": torch.tensor(input_ids, dtype=torch.long),
                    "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
                    "labels": torch.tensor(labels, dtype=torch.long),
                }
            )
            self.original_lengths.append(len(completion))
            self.retained_lengths.append(len(retained))

        if not self.examples:
            raise RuntimeError("No non-empty generated completions are available for training")

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return self.examples[index]

    def statistics(self) -> dict[str, float | int]:
        return {
            "num_examples": len(self.examples),
            "mean_original_completion_tokens": float(np.mean(self.original_lengths)),
            "mean_retained_completion_tokens": float(np.mean(self.retained_lengths)),
            "min_retained_completion_tokens": int(min(self.retained_lengths)),
            "max_retained_completion_tokens": int(max(self.retained_lengths)),
        }


def train_adapter(
    model_name: str,
    tokenizer,
    rows: Sequence[dict[str, Any]],
    ratio: float,
    config: RunConfig,
    device: str,
    task: str,
    adapter_dir: Path,
    progress: Progress,
    base_model=None,
):
    set_seed(config.seed)
    dataset = CompletionOnlyDataset(
        rows,
        tokenizer,
        ratio,
        config.max_prompt_tokens,
        config.max_train_tokens,
    )
    generator = torch.Generator().manual_seed(config.seed)
    loader = DataLoader(
        dataset,
        batch_size=config.training_batch_size,
        shuffle=True,
        generator=generator,
    )

    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    if base_model is None:
        student = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=dtype,
            local_files_only=True,
        ).to(device)
    else:
        student = base_model
    student.config.use_cache = False
    lora_config = LoraConfig(
        r=config.lora_rank,
        lora_alpha=config.lora_rank,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM",
    )
    student = get_peft_model(student, lora_config)
    trainable = [parameter for parameter in student.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable, lr=config.learning_rate, weight_decay=0.01
    )
    steps_per_epoch = len(loader)
    total_steps = max(1, steps_per_epoch * config.epochs)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(steps_per_epoch // 2, 1),
        num_training_steps=total_steps,
    )

    losses: list[float] = []
    best_loss = float("inf")
    best_epoch = 0
    best_trainable: dict[str, torch.Tensor] | None = None
    no_improvement = 0
    global_step = 0
    student.train()
    for epoch in range(config.epochs):
        total_loss = 0.0
        batches = 0
        for batch in tqdm(loader, desc=f"{task}: {ratio:.2f} ep{epoch + 1}", leave=False):
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            loss = student(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += float(loss.detach().cpu())
            batches += 1
            global_step += 1
        average = total_loss / max(batches, 1)
        losses.append(average)
        print(
            f"[{task} partial_sd_{int(ratio * 100)}] "
            f"epoch {epoch + 1}/{config.epochs} loss={average:.6f}",
            flush=True,
        )
        progress.current(
            task=task,
            variant=f"partial_sd_{int(ratio * 100)}",
            stage="training",
            epoch=epoch + 1,
            epochs=config.epochs,
            loss=average,
            global_step=global_step,
        )
        if average < best_loss - 1e-4:
            best_loss = average
            best_epoch = epoch + 1
            best_trainable = {
                name: parameter.detach().cpu().clone()
                for name, parameter in student.named_parameters()
                if parameter.requires_grad
            }
            no_improvement = 0
        else:
            no_improvement += 1
        torch.cuda.empty_cache()
        if no_improvement >= 1:
            print(f"[{task}] early stop after epoch {epoch + 1}", flush=True)
            break

    if best_trainable is not None:
        with torch.no_grad():
            for name, parameter in student.named_parameters():
                if name in best_trainable:
                    parameter.copy_(best_trainable[name].to(parameter.device))
    student.config.use_cache = True
    adapter_dir.mkdir(parents=True, exist_ok=True)
    student.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    stats: dict[str, Any] = {
        **dataset.statistics(),
        "train_losses": losses,
        "best_loss": best_loss,
        "best_epoch": best_epoch,
        "training_steps": global_step,
    }
    return student, stats


def build_task(
    task: str, n_train: int, n_eval: int, spd
) -> tuple[list[str], Callable[[Any, Any, str], dict[str, Any]], dict[str, int]]:
    if task == "math":
        try:
            train = load_dataset("openai/gsm8k", "main", split="train")
            train = train.select(range(min(n_train, len(train))))
            prompts = [f"Question: {row['question']}\nAnswer:" for row in train]

            test = load_dataset("openai/gsm8k", "main", split="test")
            test = test.select(range(min(n_eval, len(test))))
            raw_test = [dict(row) for row in test]
        except Exception as error:
            train_path = LOCAL_GSM8K_DIR / "valid.txt"
            test_path = LOCAL_GSM8K_DIR / "test.txt"
            if not train_path.is_file() or not test_path.is_file():
                raise RuntimeError(
                    "GSM8K is unavailable through both Hugging Face and the local copy"
                ) from error
            train_rows = []
            for line in train_path.read_text(encoding="utf-8").splitlines():
                if "||" in line:
                    question, answer = line.split("||", 1)
                    train_rows.append({"question": question, "answer": answer})
            prompts = [
                f"Question: {row['question']}\nAnswer:"
                for row in train_rows[:n_train]
            ]
            raw_test = []
            for line in test_path.read_text(encoding="utf-8").splitlines()[:n_eval]:
                if "||" in line:
                    question, answer = line.split("||", 1)
                    raw_test.append({"question": question, "answer": answer})
            print(
                f"[math] Hugging Face cache unavailable; using local GSM8K files "
                f"from {LOCAL_GSM8K_DIR}",
                flush=True,
            )

        gsm8k_records = []
        for row in raw_test:
            match = re.search(r"####\s*([\d,.-]+)", row["answer"])
            answer = match.group(1).replace(",", "") if match else row["answer"]
            gsm8k_records.append({"question": row["question"], "answer": str(answer)})
        try:
            svamp_records = spd.load_svamp(n_eval)
        except Exception:
            svamp_records = []
            print(
                "[math] SVAMP is not locally accessible; deferring SVAMP evaluation",
                flush=True,
            )

        def evaluate(model, tokenizer, device):
            gsm8k = spd.eval_svamp(
                model, tokenizer, gsm8k_records, device, label="gsm8k"
            )
            result = {
                "gsm8k_accuracy": gsm8k["accuracy"],
                "gsm8k_correct": gsm8k["correct"],
                "gsm8k_total": gsm8k["total"],
            }
            if svamp_records:
                svamp = spd.eval_svamp(
                    model, tokenizer, svamp_records, device, label="svamp"
                )
                result.update(
                    {
                        "svamp_accuracy": svamp["accuracy"],
                        "svamp_correct": svamp["correct"],
                        "svamp_total": svamp["total"],
                    }
                )
            else:
                result.update(
                    {
                        "svamp_accuracy": None,
                        "svamp_correct": 0,
                        "svamp_total": 0,
                        "svamp_status": "deferred_missing_local_data",
                    }
                )
            return result

        sizes = {"train": len(prompts), "gsm8k": len(gsm8k_records), "svamp": len(svamp_records)}
        return prompts, evaluate, sizes

    if task == "code":
        prompts: list[str] = []
        for split in ["train", "validation"]:
            dataset = load_dataset("mbpp", "full", split=split)
            for row in dataset:
                prompt = (
                    f"{row['text']}\nYour code should pass these tests:\n"
                    + "\n".join(row["test_list"])
                )
                prompts.append(f"Instruction: {prompt}\nCode:")
        prompts = prompts[:n_train]
        mbpp_records = spd.load_mbpp_sanitized_test()[:n_eval]
        codealpaca_records = spd.load_codealpaca_eval(n_eval)

        def evaluate(model, tokenizer, device):
            mbpp = spd.eval_mbpp(model, tokenizer, mbpp_records, device, label="mbpp")
            codealpaca = spd.eval_codealpaca(
                model, tokenizer, codealpaca_records, device, label="codealpaca"
            )
            return {
                "mbpp_pass@1": mbpp["pass@1"],
                "mbpp_correct": mbpp["correct"],
                "mbpp_total": mbpp["total"],
                "codealpaca_nll": codealpaca["nll"],
                "codealpaca_ppl": codealpaca["ppl"],
                "codealpaca_ast_parse_rate": codealpaca["ast_parse_rate"],
                "codealpaca_parses": codealpaca["parses"],
                "codealpaca_total": codealpaca["total"],
            }

        sizes = {
            "train": len(prompts),
            "mbpp": len(mbpp_records),
            "codealpaca": len(codealpaca_records),
        }
        return prompts, evaluate, sizes

    if task == "mmlu":
        records = spd.load_mmlu_for_training(n_train)
        prompts = [spd.format_mc_prompt(row["question"], row["choices"]) for row in records]
        mmlu_records = spd.load_mmlu(n_eval, split="test")
        bbh_records = spd.load_bbh(n_per_task=max(1, n_eval // len(spd.BBH_SUBTASKS)))

        def evaluate(model, tokenizer, device):
            mmlu = spd.eval_mmlu(model, tokenizer, mmlu_records, device, label="mmlu")
            bbh = spd.eval_bbh(model, tokenizer, bbh_records, device, label="bbh")
            return {
                "mmlu_accuracy": mmlu["accuracy"],
                "mmlu_correct": mmlu["correct"],
                "mmlu_total": mmlu["total"],
                "bbh_accuracy": bbh["accuracy"],
                "bbh_correct": bbh["correct"],
                "bbh_total": bbh["total"],
                "bbh_per_task_accuracy": bbh["per_task_accuracy"],
            }

        sizes = {"train": len(prompts), "mmlu": len(mmlu_records), "bbh": len(bbh_records)}
        return prompts, evaluate, sizes

    raise ValueError(f"Unsupported task: {task}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--tasks", nargs="+", default=["math", "code", "mmlu"])
    parser.add_argument("--ratios", nargs="+", type=float, default=[0.75, 0.50])
    parser.add_argument("--n-train", type=int, default=500)
    parser.add_argument("--n-eval", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--generation-batch-size", type=int, default=8)
    parser.add_argument("--training-batch-size", type=int, default=4)
    parser.add_argument("--max-prompt-tokens", type=int, default=384)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--max-train-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--spd-dir", type=Path, default=DEFAULT_SPD_DIR)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/partial_trajectory_sd")
    )
    args = parser.parse_args()

    if any(task not in {"math", "code", "mmlu"} for task in args.tasks):
        parser.error("--tasks may contain only math, code, and mmlu")
    if any(ratio <= 0.0 or ratio >= 1.0 for ratio in args.ratios):
        parser.error("Every truncation ratio must be strictly between 0 and 1")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")

    output_dir: Path = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    config = RunConfig(
        model=args.model,
        tasks=list(args.tasks),
        ratios=list(args.ratios),
        n_train=args.n_train,
        n_eval=args.n_eval,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        lora_rank=args.lora_rank,
        seed=args.seed,
        generation_batch_size=args.generation_batch_size,
        training_batch_size=args.training_batch_size,
        max_prompt_tokens=args.max_prompt_tokens,
        max_new_tokens=args.max_new_tokens,
        max_train_tokens=args.max_train_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        output_dir=str(output_dir),
    )
    atomic_json(output_dir / "config.json", asdict(config))
    progress = Progress(output_dir / "progress.json", config)
    spd = import_spd_helpers(args.spd_dir)

    print(json.dumps(asdict(config), indent=2), flush=True)
    print(
        f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}",
        flush=True,
    )
    set_seed(config.seed)
    tokenizer = AutoTokenizer.from_pretrained(
        config.model, local_files_only=True, use_fast=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    aggregate: dict[str, Any] = {}
    try:
        for task in config.tasks:
            progress.current(task=task, variant=None, stage="loading_data")
            prompts, evaluate, dataset_sizes = build_task(
                task, config.n_train, config.n_eval, spd
            )
            print(f"[{task}] dataset sizes: {dataset_sizes}", flush=True)
            task_dir = output_dir / task
            task_dir.mkdir(parents=True, exist_ok=True)
            cache_path = task_dir / f"base_completions_seed{config.seed}.jsonl"

            dtype = torch.float16 if args.device.startswith("cuda") else torch.float32
            base_model = AutoModelForCausalLM.from_pretrained(
                config.model,
                dtype=dtype,
                local_files_only=True,
            ).to(args.device)
            completions = generate_or_resume(
                base_model,
                tokenizer,
                prompts,
                cache_path,
                args.device,
                config,
                task,
                progress,
            )
            aggregate.setdefault(task, {})
            for ratio in config.ratios:
                variant = f"partial_sd_{int(ratio * 100)}"
                variant_dir = task_dir / variant
                metrics_path = variant_dir / "metrics.json"
                if metrics_path.exists():
                    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
                    aggregate[task][variant] = metrics
                    progress.complete_run(task, ratio, metrics_path)
                    print(f"[{task} {variant}] reusing completed metrics", flush=True)
                    continue

                progress.current(task=task, variant=variant, stage="training", epoch=0)
                adapter_dir = variant_dir / f"adapter_seed{config.seed}"
                model, train_stats = train_adapter(
                    config.model,
                    tokenizer,
                    completions,
                    ratio,
                    config,
                    args.device,
                    task,
                    adapter_dir,
                    progress,
                    base_model=base_model,
                )
                progress.current(task=task, variant=variant, stage="evaluation")
                model.eval()
                evaluation = evaluate(model, tokenizer, args.device)
                metrics = {
                    "task": task,
                    "variant": variant,
                    "ratio": ratio,
                    "seed": config.seed,
                    "dataset_sizes": dataset_sizes,
                    "training": train_stats,
                    "evaluation": evaluation,
                    "adapter_dir": str(adapter_dir),
                }
                atomic_json(metrics_path, metrics)
                aggregate[task][variant] = metrics
                atomic_json(output_dir / "results.json", aggregate)
                progress.complete_run(task, ratio, metrics_path)
                print(
                    f"[{task} {variant}] evaluation={json.dumps(evaluation)}",
                    flush=True,
                )
                # LoRA only changes adapter weights.  Unload the evaluated
                # adapter without merging it so the unchanged base model can
                # be reused for the next truncation ratio.  This also avoids a
                # second Transformers/PyTorch model-load path that is unstable
                # in the local worker's mixed compatibility environment.
                base_model = model.unload()
                del model
                torch.cuda.empty_cache()

            del base_model
            torch.cuda.empty_cache()

        atomic_json(output_dir / "results.json", aggregate)
        progress.update(status="completed", current={"stage": "completed"}, error=None)
        print("All partial-trajectory experiments completed.", flush=True)
    except BaseException as error:
        progress.update(status="failed", error=repr(error))
        raise


if __name__ == "__main__":
    main()
