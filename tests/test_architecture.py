"""Enforce physical API and implementation boundaries."""

import ast
import importlib.util
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULES = ROOT / "src"


def _imports(path: Path, module: str) -> set[str]:
    """Resolve absolute names imported by an application module.

    Args:
        path: Python file to inspect.
        module: Fully qualified source module.

    Returns:
        Imported module names, including from-import members.
    """
    package = (
        module if path.name == "__init__.py" else module.rpartition(".")[0]
    )
    result: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            result.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            name = node.module or ""
            if node.level:
                name = importlib.util.resolve_name(
                    "." * node.level + name, package
                )
            if name:
                result.add(name)
                result.update(f"{name}.{alias.name}" for alias in node.names)
    return result


def _matches(name: str, prefixes: tuple[str, ...]) -> bool:
    """Check whether a module belongs to one of the declared namespaces.

    Args:
        name: Fully qualified module name.
        prefixes: Allowed category prefixes.

    Returns:
        Whether the module belongs to the category.
    """
    return any(name == p or name.startswith(p + ".") for p in prefixes)


def test_application_import_boundaries():
    """Reject cross-implementation and nonstandard API imports."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))
    rules = project["tool"]["lastro"]["architecture"]
    api = tuple(rules["api"])
    impl = tuple(rules["impl"])
    composition = set(rules["composition"])
    violations = []
    for path in MODULES.rglob("*.py"):
        segments = path.relative_to(MODULES).with_suffix("").parts
        module = ".".join(part for part in segments if part != "__init__")
        for target in _imports(path, module):
            if _matches(module, api):
                if target.split(".")[0] not in sys.stdlib_module_names:
                    violations.append(f"{module} -> {target}")
            elif _matches(module, impl) and module not in composition:
                if _matches(target, impl) or target in composition:
                    violations.append(f"{module} -> {target}")
    assert not violations, "\n".join(sorted(set(violations)))
