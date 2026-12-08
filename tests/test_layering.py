"""Enforce acyclic one-way architectural layering across `src/` and `main.py`.

Allowed dependency direction:
    config <- {preprocessing, models, metrics, reconstruction}
           <- postprocess
           <- {train, reproduce, pipeline}
           <- main.py
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

ALLOWED_DEPS: dict[str, set[str]] = {
    "config": {"config"},
    "preprocessing": {"config", "preprocessing"},
    "models": {"config", "models"},
    "metrics": {"config", "metrics"},
    "reconstruction": {"config", "reconstruction"},
    "postprocess": {
        "config",
        "preprocessing",
        "models",
        "metrics",
        "reconstruction",
        "postprocess",
    },
    "train": {
        "config",
        "preprocessing",
        "models",
        "metrics",
        "reconstruction",
        "postprocess",
        "train",
    },
    "reproduce": {
        "config",
        "preprocessing",
        "models",
        "metrics",
        "reconstruction",
        "postprocess",
        "reproduce",
    },
    "pipeline": {
        "config",
        "preprocessing",
        "models",
        "metrics",
        "reconstruction",
        "postprocess",
        "pipeline",
    },
}


def _layer_of(path: Path) -> str:
    rel = path.relative_to(Path("src"))
    if len(rel.parts) == 1:
        return rel.stem  # e.g. "pipeline" or "__init__"
    return rel.parts[0]


def _imported_roots(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.append(node.module)
    return imports


@pytest.mark.unit
def test_no_scr_imports_anywhere() -> None:
    violations: list[str] = []
    for target in [Path("main.py"), *Path("src").rglob("*.py")]:
        for mod in _imported_roots(target):
            if mod == "scr" or mod.startswith("scr."):
                violations.append(f"{target}: imports legacy '{mod}'")
    assert not violations, "\n".join(violations)


@pytest.mark.unit
def test_layering_rules() -> None:
    violations: list[str] = []
    for py_file in sorted(Path("src").rglob("*.py")):
        layer = _layer_of(py_file)
        if layer == "__init__":
            continue
        allowed = ALLOWED_DEPS[layer]
        for mod in _imported_roots(py_file):
            if mod == "main":
                violations.append(f"{py_file} ({layer}) must not import main")
            elif mod.startswith("src."):
                target_layer = mod.split(".")[1]
                if target_layer not in allowed:
                    violations.append(
                        f"{py_file} ({layer}) imports disallowed layer '{target_layer}' via '{mod}'"
                    )
    assert not violations, "\n".join(violations)


@pytest.mark.unit
def test_models_folder_has_exactly_three_modules() -> None:
    files = sorted(
        p.name for p in Path("src/models").glob("*.py") if p.name != "__init__.py"
    )
    assert files == ["ocr.py", "td.py", "tsr.py"]


@pytest.mark.unit
def test_all_imports_are_at_top_level() -> None:
    violations: list[str] = []
    for target in [Path("main.py"), *sorted(Path("src").rglob("*.py"))]:
        tree = ast.parse(target.read_text(encoding="utf-8"), filename=str(target))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                for child in ast.walk(node):
                    if isinstance(child, (ast.Import, ast.ImportFrom)):
                        violations.append(
                            f"{target}:{child.lineno}: inline import `{ast.unparse(child)}`"
                        )
    assert not violations, "\n".join(violations)
