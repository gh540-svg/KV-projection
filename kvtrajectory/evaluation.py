from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch

from kvtrajectory.io import read_jsonl


def _record_texts(record: dict[str, Any], tokenizer: Any) -> tuple[str, str]:
    prompt = str(record.get("prompt", record.get("input", "")))
    response = str(record.get("response", record.get("reference", record.get("output", ""))))
    if not prompt or not response:
        raise ValueError("Evaluation records require prompt/input and response/reference/output")
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        prefix = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        full = tokenizer.apply_chat_template(
            [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": response},
            ],
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )
        return prefix, full
    return prompt, prompt + response


def evaluate_conditional_nll(
    model: Any,
    tokenizer: Any,
    records: list[dict[str, Any]],
    *,
    max_length: int = 1024,
    max_samples: int | None = None,
) -> dict[str, float | int]:
    if max_samples is not None:
        records = records[:max_samples]
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    device = next(model.parameters()).device
    with torch.inference_mode():
        for record in records:
            prefix, full = _record_texts(record, tokenizer)
            encoded = tokenizer(
                full, return_tensors="pt", truncation=True, max_length=max_length, add_special_tokens=False
            )
            prefix_ids = tokenizer(
                prefix, return_tensors="pt", truncation=True, max_length=max_length, add_special_tokens=False
            )["input_ids"]
            input_ids = encoded["input_ids"].to(device)
            attention_mask = encoded["attention_mask"].to(device)
            labels = input_ids.clone()
            prefix_length = min(prefix_ids.shape[1], labels.shape[1] - 1)
            labels[:, :prefix_length] = -100
            supervised = int((labels[:, 1:] != -100).sum().item())
            if supervised <= 0:
                continue
            output = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            total_loss += float(output.loss.item()) * supervised
            total_tokens += supervised
    if not total_tokens:
        raise ValueError("Evaluation contains no supervised response tokens")
    mean_nll = total_loss / total_tokens
    return {
        "mean_nll": mean_nll,
        "perplexity": math.exp(min(mean_nll, 20.0)),
        "tokens": total_tokens,
        "samples": len(records),
    }


def evaluate_file(
    model: Any,
    tokenizer: Any,
    path: str | Path,
    *,
    max_length: int = 1024,
    max_samples: int | None = None,
) -> dict[str, float | int]:
    return evaluate_conditional_nll(
        model,
        tokenizer,
        read_jsonl(path),
        max_length=max_length,
        max_samples=max_samples,
    )
