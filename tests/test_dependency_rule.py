"""The architecture's dependency rule, checked on the source."""

import ast
from pathlib import Path

PKG = Path(__file__).parents[1] / "src" / "gammeldansk"
ADAPTERS = (
    "backends.mlx", "backends.torch", "backends.registry",
    "runs.local", "runs.hf_hub", "runs.registry",
    "compute.mac", "compute.kaggle", "compute.colab", "data.hf_parquet",
    "monitor.tensorboard", "monitor.mac_health", "monitor.board_sync",
    "monitor.board_serve", "monitor.macos_notify", "monitor.dashboard", "objectives",
    "launchd",
)


def imports(path: Path) -> set[str]:
    """Absolute module names imported inside the package."""
    rel = path.relative_to(PKG.parent).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    out = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom):
            if node.level:
                base = parts[: len(parts) - node.level + (path.name == "__init__.py")]
                name = ".".join(base + ([node.module] if node.module else []))
            else:
                name = node.module or ""
            out.add(name)
            for alias in node.names:
                out.add(f"{name}.{alias.name}")
        elif isinstance(node, ast.Import):
            out.update(a.name for a in node.names)
    return {n for n in out if n.startswith("gammeldansk")}


def test_core_imports_nothing_else():
    for path in (PKG / "core").rglob("*.py"):
        bad = {n for n in imports(path) if not n.startswith("gammeldansk.core")}
        assert not bad, f"{path.name} imports {bad}"


def test_train_never_imports_an_adapter():
    for path in (PKG / "train").rglob("*.py"):
        for name in imports(path):
            assert not any(name.startswith(f"gammeldansk.{a}") for a in ADAPTERS), (
                f"{path.name} imports adapter {name}")


def test_orchestrator_never_imports_an_adapter():
    for name in imports(PKG / "compute" / "orchestrator.py"):
        assert not any(name.startswith(f"gammeldansk.{a}") for a in ADAPTERS), (
            f"orchestrator imports adapter {name}")
