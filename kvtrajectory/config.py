from __future__ import annotations

import dataclasses
import os
from pathlib import Path
from typing import Any, TypeVar

import yaml

T = TypeVar("T")


def _expand(value: Any) -> Any:
    if isinstance(value, str):
        return os.path.expandvars(os.path.expanduser(value))
    if isinstance(value, dict):
        return {key: _expand(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand(item) for item in value]
    return value


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}
    if not isinstance(loaded, dict):
        raise TypeError(f"Top-level YAML value must be a mapping: {path}")
    return _expand(loaded)


def from_dict(cls: type[T], values: dict[str, Any]) -> T:
    """Create a dataclass recursively while rejecting unknown keys."""
    known = {field.name: field for field in dataclasses.fields(cls)}
    unknown = sorted(set(values) - set(known))
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} fields: {', '.join(unknown)}")
    kwargs: dict[str, Any] = {}
    for name, field in known.items():
        if name not in values:
            continue
        value = values[name]
        nested_type = field.type
        if dataclasses.is_dataclass(nested_type) and isinstance(value, dict):
            value = from_dict(nested_type, value)
        kwargs[name] = value
    return cls(**kwargs)


def save_resolved_config(config: Any, path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = dataclasses.asdict(config) if dataclasses.is_dataclass(config) else config
    with output.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False)

