"""Validate Colab worker notebook JSON structure and Python syntax of all code cells."""

import ast
import json
from pathlib import Path


def test_colab_worker_notebook_valid_nbformat_and_syntax() -> None:
    nb_path = Path(__file__).resolve().parents[1] / "colab" / "render_worker.ipynb"
    assert nb_path.exists()

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 5

    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 5

    combined_source = ""
    for idx, cell in enumerate(code_cells, start=1):
        src = "".join(cell["source"])
        ast.parse(src, filename=f"colab_cell_{idx}.py")
        combined_source += "\n" + src

    # Verify zero Google Drive references and presence of HF private sync + auto-disconnect
    assert "drive.mount" not in combined_source
    assert "HF_DATASET_REPO" in combined_source
    assert "CommitOperationAdd" in combined_source
    assert "CommitOperationDelete" in combined_source
    assert "runtime.unassign()" in combined_source
