from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from datasets import Dataset, DatasetDict, load_dataset


def load_records(
    *,
    path: str | None = None,
    dataset_name: str | None = None,
    dataset_config: str | None = None,
    split: str = "train",
    max_samples: int | None = None,
    seed: int = 42,
) -> Dataset:
    if bool(path) == bool(dataset_name):
        raise ValueError("Set exactly one of path or dataset_name")
    if path:
        suffix = Path(path).suffix.lower()
        if suffix in {".json", ".jsonl"}:
            loaded = load_dataset("json", data_files=path, split="train")
        elif suffix == ".parquet":
            loaded = load_dataset("parquet", data_files=path, split="train")
        else:
            raise ValueError(f"Unsupported local dataset suffix: {suffix}")
    else:
        loaded = load_dataset(dataset_name, dataset_config, split=split)
    if isinstance(loaded, DatasetDict):
        loaded = loaded[split]
    if max_samples is not None and len(loaded) > max_samples:
        loaded = loaded.shuffle(seed=seed).select(range(max_samples))
    return loaded


def render_record(record: dict[str, Any], tokenizer: Any, text_field: str = "text") -> str:
    if "messages" in record and record["messages"] is not None:
        messages = record["messages"]
        if isinstance(messages, str):
            messages = json.loads(messages)
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False, enable_thinking=False
        )
    if text_field in record:
        return str(record[text_field])
    if "prompt" in record and "response" in record:
        messages = [
            {"role": "user", "content": str(record["prompt"])},
            {"role": "assistant", "content": str(record["response"])},
        ]
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False, enable_thinking=False
        )
    raise KeyError("Record needs messages, the configured text field, or prompt/response")


def render_record_with_assistant_prefix(
    record: dict[str, Any], tokenizer: Any, text_field: str = "text"
) -> tuple[str, str | None]:
    """Render an SFT record and, when known, the prompt-only prefix.

    The prefix ends at the assistant generation marker. Masking its tokens makes
    the loss train on the reference solution rather than teaching the model to
    reproduce the user prompt. Plain ``text`` records do not expose a reliable
    prompt/answer boundary, so their prefix is ``None``.
    """
    if "messages" in record and record["messages"] is not None:
        messages = record["messages"]
        if isinstance(messages, str):
            messages = json.loads(messages)
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a non-empty list")
        full_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False, enable_thinking=False
        )
        if messages[-1].get("role") != "assistant":
            return full_text, None
        prefix = tokenizer.apply_chat_template(
            messages[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        return full_text, prefix
    if "prompt" in record and "response" in record:
        prompt_messages = [{"role": "user", "content": str(record["prompt"])}]
        full_messages = [
            *prompt_messages,
            {"role": "assistant", "content": str(record["response"])},
        ]
        full_text = tokenizer.apply_chat_template(
            full_messages, tokenize=False, add_generation_prompt=False, enable_thinking=False
        )
        prefix = tokenizer.apply_chat_template(
            prompt_messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        return full_text, prefix
    if text_field in record:
        return str(record[text_field]), None
    raise KeyError("Record needs messages, the configured text field, or prompt/response")


def tokenize_sft_dataset(
    dataset: Dataset,
    tokenizer: Any,
    *,
    max_length: int,
    text_field: str = "text",
    num_proc: int | None = None,
    assistant_only_loss: bool = False,
) -> Dataset:
    def tokenize(record: dict[str, Any]) -> dict[str, Any]:
        text, prefix = render_record_with_assistant_prefix(
            record, tokenizer, text_field=text_field
        )
        tokens = tokenizer(text, truncation=True, max_length=max_length, add_special_tokens=False)
        labels = list(tokens["input_ids"])
        if assistant_only_loss:
            if prefix is None:
                raise ValueError(
                    "assistant_only_loss requires messages ending in an assistant turn "
                    "or prompt/response records"
                )
            prefix_tokens = tokenizer(
                prefix, truncation=True, max_length=max_length, add_special_tokens=False
            )
            prefix_length = min(len(prefix_tokens["input_ids"]), len(labels))
            labels[:prefix_length] = [-100] * prefix_length
        tokens["labels"] = labels
        return tokens

    return dataset.map(
        tokenize,
        remove_columns=dataset.column_names,
        num_proc=num_proc,
        desc="Tokenizing SFT records",
    )

