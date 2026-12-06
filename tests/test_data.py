from __future__ import annotations

import json

from datasets import Dataset

from kvtrajectory.data import tokenize_sft_dataset
from kvtrajectory.data_prep import math_sft_record, prepare_math_prompt_calibration


class FakeTokenizer:
    def apply_chat_template(
        self,
        messages,
        *,
        tokenize,
        add_generation_prompt,
        enable_thinking,
    ):
        del tokenize, enable_thinking
        rendered = "".join(f"<{item['role']}>{item['content']}" for item in messages)
        if add_generation_prompt:
            rendered += "<assistant>"
        return rendered

    def __call__(self, text, *, truncation, max_length, add_special_tokens):
        del truncation, add_special_tokens
        return {
            "input_ids": [ord(character) for character in text[:max_length]],
            "attention_mask": [1] * min(len(text), max_length),
        }


def test_math_sft_record_keeps_problem_and_solution() -> None:
    row = {
        "problem": "What is 1+1?",
        "solution": "It is \\boxed{2}.",
        "level": "Level 1",
        "type": "Algebra",
    }
    record = math_sft_record(row, 3)
    assert record["id"] == "math-train-00003"
    assert "What is 1+1?" in record["messages"][0]["content"]
    assert record["messages"][1]["content"] == "It is \\boxed{2}."


def test_math_prompt_calibration_is_deterministic_and_excludes_answers(tmp_path) -> None:
    source = tmp_path / "math.jsonl"
    rows = [
        {
            "id": f"row-{index}",
            "messages": [
                {"role": "user", "content": f"problem {index}"},
                {"role": "assistant", "content": f"secret answer {index}"},
            ],
        }
        for index in range(10)
    ]
    source.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl"
    manifest = prepare_math_prompt_calibration(source, first, samples=5, seed=7)
    prepare_math_prompt_calibration(source, second, samples=5, seed=7)
    assert first.read_bytes() == second.read_bytes()
    assert manifest["rows"] == 5
    assert "secret answer" not in first.read_text(encoding="utf-8")


def test_assistant_only_loss_masks_prompt() -> None:
    dataset = Dataset.from_list(
        [
            {
                "messages": [
                    {"role": "user", "content": "question"},
                    {"role": "assistant", "content": "answer"},
                ]
            }
        ]
    )
    tokenized = tokenize_sft_dataset(
        dataset,
        FakeTokenizer(),
        max_length=200,
        assistant_only_loss=True,
    )
    labels = tokenized[0]["labels"]
    first_supervised = next(index for index, label in enumerate(labels) if label != -100)
    assert first_supervised > 0
    assert all(label == -100 for label in labels[:first_supervised])
    assert "answer" == "".join(chr(label) for label in labels[first_supervised:])
