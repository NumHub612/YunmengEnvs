# -*- encoding: utf-8 -*-
"""
Minial configuration YAML loading.
"""

from pathlib import Path

import yaml

YAML_SUFFIXES = {".yml", ".yaml"}


def load_yaml(path: str | Path, stack: tuple[Path, ...] = ()):
    """Load YAML and recursively expand ``{from: relative-file.yml}``.

    Bindings are resolved relative to the declaring file. Other ``from`` values,
    such as NPZ data paths, remain unchanged for their domain-specific loaders.
    """
    path = Path(path).resolve()
    if path in stack:
        chain = " -> ".join(str(item) for item in (*stack, path))
        raise ValueError(f"Circular YAML from binding: {chain}")
    if not path.exists():
        raise ValueError(f"YAML from file does not exist: {path}")
    with path.open("r", encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    return _expand(value, path, (*stack, path))


def _expand(value, source: Path, stack: tuple[Path, ...]):
    if isinstance(value, dict):
        reference = value.get("from")
        if (
            len(value) == 1
            and isinstance(reference, str)
            and Path(reference).suffix.lower() in YAML_SUFFIXES
        ):
            return load_yaml(source.parent / reference, stack)
        return {key: _expand(item, source, stack) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand(item, source, stack) for item in value]
    return value
