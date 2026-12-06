from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _render(value: Any, *, full: bool, max_characters: int) -> str:
    text = str(value or "")
    if full or len(text) <= max_characters:
        return text
    return text[:max_characters] + f"\n...[truncated {len(text) - max_characters} characters]"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Print saved Qwen3 controller thinking and final JSON turns"
    )
    parser.add_argument("--root", required=True, help="Experiment-2 output root")
    parser.add_argument("--full", action="store_true", help="Do not truncate reasoning text")
    parser.add_argument("--max-characters", type=int, default=4000)
    args = parser.parse_args()

    root = Path(args.root)
    files = sorted(root.glob("one_step/*/controller_attempts.json"))
    files.extend(sorted(root.glob("rollout/controller_attempts/*.json")))
    if not files:
        raise FileNotFoundError(f"No controller attempt logs found under {root}")

    for path in files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        print(f"\n===== {path.relative_to(root)} =====")
        print(
            "status=",
            payload.get("status"),
            "inspection_rounds=",
            payload.get("inspection_rounds", 0),
        )
        for attempt in payload.get("attempts", []):
            print(
                f"\n--- attempt {attempt.get('attempt')} "
                f"kind={attempt.get('kind')} action={attempt.get('action')} "
                f"thinking_tokens={attempt.get('thinking_tokens', 0)} "
                f"generated_tokens={attempt.get('generated_tokens', 0)} ---"
            )
            print("THINKING:")
            print(
                _render(
                    attempt.get("thinking_content"),
                    full=args.full,
                    max_characters=args.max_characters,
                )
            )
            print("FINAL CONTENT:")
            print(
                _render(
                    attempt.get("final_content", attempt.get("raw_completion")),
                    full=args.full,
                    max_characters=args.max_characters,
                )
            )
            if "inspection_result" in attempt:
                print("INSPECTION RESULT:")
                print(
                    _render(
                        json.dumps(
                            attempt["inspection_result"],
                            ensure_ascii=False,
                            indent=2,
                        ),
                        full=args.full,
                        max_characters=args.max_characters,
                    )
                )


if __name__ == "__main__":
    main()

