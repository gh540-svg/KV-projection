import json
from pathlib import Path
from uuid import uuid4

from kvtrajectory.io import read_jsonl
from kvtrajectory.splits import split_evaluation_data


def test_splits_are_disjoint_and_deterministic():
    tmp_path = Path("tests/_runtime") / f"splits-{uuid4().hex}"
    tmp_path.mkdir(parents=True)
    source = tmp_path / "rows.jsonl"
    with source.open("w", encoding="utf-8") as handle:
        for index in range(100):
            handle.write(json.dumps({"id": f"id-{index}", "prompt": "p", "response": "r"}) + "\n")
    first = tmp_path / "first"
    second = tmp_path / "second"
    split_evaluation_data(str(source), str(first), seed=9)
    split_evaluation_data(str(source), str(second), seed=9)
    seen = set()
    for name in ("controller", "development", "test"):
        left = read_jsonl(first / f"{name}.jsonl")
        right = read_jsonl(second / f"{name}.jsonl")
        assert left == right
        ids = {row["id"] for row in left}
        assert not (seen & ids)
        seen |= ids
    assert len(seen) == 100

