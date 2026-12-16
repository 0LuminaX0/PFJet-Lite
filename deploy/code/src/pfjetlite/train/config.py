"""Strict building of config dataclasses from YAML values: an unknown key is an error, not a silent default, and
values are coerced to the field's type (pfjetlite.ssd.config)."""
from __future__ import annotations

import dataclasses
from typing import Any

import yaml


def _build(cls, values: dict[str, Any], path: str):
    if not isinstance(values, dict):
        raise TypeError(f"{path}: expected a mapping, got {type(values).__name__}")
    known = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(values) - set(known)
    if unknown:
        raise KeyError(f"{path}: unknown keys {sorted(unknown)} (known: {sorted(known)})")
    kwargs = {}
    for k, v in values.items():
        f = known[k]
        default = f.default_factory() if f.default_factory is not dataclasses.MISSING else f.default
        if dataclasses.is_dataclass(default):
            kwargs[k] = _build(type(default), v, f"{path}.{k}")
        else:
            kwargs[k] = _coerce_field(v, default, f.type, f"{path}.{k}")
    return cls(**kwargs)


def _coerce_field(v, default, annotation: str, path: str):
    """Coerce to the field's type. PyYAML (YAML 1.1) reads `1e-3` as a string and `off`/`no` as booleans; both would
    otherwise reach training silently."""
    if v is None:
        if "None" in str(annotation):
            return None
        raise TypeError(f"{path}: null is not allowed")
    if isinstance(default, bool):
        if not isinstance(v, bool):
            raise TypeError(f"{path}: expected true/false, got {v!r}")
        return v
    if isinstance(default, list) or str(annotation).startswith("list"):  # before numbers: list[float] names float
        if not isinstance(v, list):
            raise TypeError(f"{path}: expected a list, got {v!r}")
        return v
    numeric = float if isinstance(default, float) or "float" in str(annotation) else int if isinstance(default, int) or "int" in str(annotation) else None
    if numeric is not None:
        if isinstance(v, bool):
            raise TypeError(f"{path}: expected a number, got {v!r}")
        try:
            out = float(v) if numeric is float else int(v)
        except (TypeError, ValueError):
            raise TypeError(f"{path}: expected a number, got {v!r}") from None
        if numeric is int and isinstance(v, float) and not v.is_integer():
            raise TypeError(f"{path}: expected an integer, got {v!r}")
        return out
    if isinstance(default, str):
        if not isinstance(v, str):
            raise TypeError(f"{path}: expected a string, got {v!r} (quote it in YAML)")
        return v
    return v


def _coerce(value: str):
    return yaml.safe_load(value)
