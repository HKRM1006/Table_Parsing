"""YAML configuration loader with inheritance, env expansion, and schema validation."""

import os
import re
from pathlib import Path
from typing import Any

import yaml

from .schema import EvalConfig, RegistryConfig, WeightRef

_ENV = re.compile(r"\$\{([A-Z_][A-Z_0-9]*)(?::-(.*?))?\}")
_CONFIG_DIR = Path(__file__).resolve().parent
DEFAULTS_YAML = _CONFIG_DIR / "defaults.yaml"
FROZEN_YAML = _CONFIG_DIR / "frozen.yaml"


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = base.copy()
    for key, value in override.items():
        current = result.get(key)
        result[key] = (
            _merge(current, value)
            if isinstance(current, dict) and isinstance(value, dict)
            else value
        )
    return result


def _read_yaml(path: Path, visited: frozenset[Path] = frozenset()) -> dict[str, Any]:
    path = path.resolve()
    if path in visited:
        raise ValueError(f"Configuration inheritance cycle: {path}")
    config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(config, dict):
        raise TypeError(f"Expected a mapping in {path}")
    parent = config.pop("extends", None)
    if parent:
        return _merge(_read_yaml(path.parent / parent, visited | {path}), config)
    return config


def _read_env(match: re.Match[str]) -> str:
    value = os.environ.get(match[1], match[2])
    if value is None:
        raise ValueError(f"Missing environment variable {match[1]}")
    return value


def _expand(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _expand(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand(item) for item in value]
    return _ENV.sub(_read_env, value) if isinstance(value, str) else value


def _apply_overrides(config: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    result = config.copy()
    for override in overrides:
        key, separator, value = override.partition("=")
        parts = key.split(".")
        if not separator or not all(parts):
            raise ValueError(f"Invalid override: {override}")
        current = result
        for part in parts[:-1]:
            nxt = current.get(part)
            if nxt is None:
                nxt = {}
                current[part] = nxt
            elif isinstance(nxt, dict):
                nxt = nxt.copy()
                current[part] = nxt
            else:
                raise TypeError(f"Invalid dotted key: {key}")
            current = nxt
        current[parts[-1]] = yaml.safe_load(value)
    return result


def load_registry(path: Path = DEFAULTS_YAML) -> RegistryConfig:
    """Load the top-level registry (weights, augmentation defaults, base config)."""
    raw = _expand(_read_yaml(path))
    return RegistryConfig.model_validate(raw)


def load_frozen_presets(path: Path = FROZEN_YAML) -> dict[str, dict[str, Any]]:
    """Return raw preset dictionaries from `frozen.yaml`."""
    raw = _expand(_read_yaml(path))
    presets = raw.get("presets", {})
    if not isinstance(presets, dict):
        raise TypeError("Expected 'presets' mapping in frozen.yaml")
    return presets


def load_config(
    preset: str | None = None,
    path: Path | None = None,
    overrides: list[str] | None = None,
) -> EvalConfig:
    """Load validated `EvalConfig` from defaults, optional preset/file, and dotted overrides."""
    registry_raw = _expand(_read_yaml(DEFAULTS_YAML))
    merged: dict[str, Any] = dict(registry_raw.get("defaults", {}))
    selected_preset = preset or registry_raw.get("default_preset", "E2E_final")
    if path is None:
        presets = load_frozen_presets()
        if selected_preset not in presets:
            raise KeyError(
                f"Unknown preset '{selected_preset}'. Available: {sorted(presets)}"
            )
        merged = _merge(merged, presets[selected_preset])
    else:
        merged = _merge(merged, _expand(_read_yaml(path)))
    if overrides:
        merged = _apply_overrides(merged, overrides)
    return EvalConfig.model_validate(_expand(merged))


def load_eval_config(path: Path, overrides: list[str] | None = None) -> EvalConfig:
    """Load a standalone YAML evaluation config (backward-compatible with DACN)."""
    config = _read_yaml(path)
    if overrides:
        config = _apply_overrides(config, overrides)
    return EvalConfig.model_validate(_expand(config))


def get_weight_ref(name: str) -> WeightRef:
    """Look up a registered model weight reference (path + SHA-256)."""
    registry = load_registry()
    if name not in registry.weights:
        raise KeyError(
            f"Unknown weight '{name}'. Registered: {sorted(registry.weights)}"
        )
    return registry.weights[name]
