from __future__ import annotations

import ast
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _get_visualization_demo_docstrings(source: str) -> dict[str, str]:
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "VisualizationDemo":
            return {
                item.name: ast.get_docstring(item) or ""
                for item in node.body
                if isinstance(item, ast.FunctionDef)
                and item.name in {"predict", "run_on_image"}
            }
    raise AssertionError("VisualizationDemo class not found")


def _assert_rgb_docstrings(source: str) -> None:
    docs = _get_visualization_demo_docstrings(source)
    assert set(docs) == {"predict", "run_on_image"}
    for method_name, docstring in docs.items():
        assert "(in RGB order)" in docstring, f"{method_name} must specify RGB"
        assert "BGR" not in docstring, f"{method_name} must not specify BGR"
        assert "OpenCV" not in docstring, f"{method_name} must not cite OpenCV"


def test_demo_script_docstrings_match_rgb_input() -> None:
    source = (REPO_ROOT / "demo" / "demo.py").read_text(encoding="utf-8")
    assert 'utils.read_image(path, format="RGB")' in source
    _assert_rgb_docstrings(source)


def test_gradio_app_docstrings_match_rgb_input() -> None:
    source = (REPO_ROOT / "demo" / "app.py").read_text(encoding="utf-8")
    assert 'utils.read_image(image_path, format="RGB")' in source
    _assert_rgb_docstrings(source)


def test_notebook_docstrings_match_rgb_input() -> None:
    nb_path = REPO_ROOT / "demo" / "demo.ipynb"
    notebook = json.loads(nb_path.read_text(encoding="utf-8"))
    sources = [
        "".join(cell.get("source", []))
        for cell in notebook.get("cells", [])
        if cell.get("cell_type") == "code"
    ]
    demo_cell = next(src for src in sources if "class VisualizationDemo" in src)
    _assert_rgb_docstrings(demo_cell)
