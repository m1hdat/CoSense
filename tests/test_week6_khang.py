"""NN DeBERTa-v3 B1 notebook contract; no downloads or training."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_nn_deberta_b1_notebook():
    nb = json.loads((ROOT / "notebooks/NN_DeBERTaV3_B1_seed42_kaggle.ipynb").read_text(encoding="utf-8"))
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert all(not c.get("outputs") for c in nb["cells"] if c["cell_type"] == "code")
    for needed in [
        "backbone='microsoft/deberta-v3-base'",
        "revision='8ccc9b6f36199bec6961081d44eb72fb3f7353f3'",
        "SMOKE = True", "EVALUATE_LOCAL_TEST = False", "NOTEBOOK_MODEL = 'B1'",
        "sentencepiece>=0.2,<1", "self.encoder.float()", "Non-finite predictions:",
        "torch.cat(pooled,dim=-1).to(self.head[1].weight.dtype)",
        "tag = f'{task.upper()}_{family_tag}{model}",  # exporter
        "tag = f'{TASK.upper()}_{NOTEBOOK_FAMILY}_B1_seed",  # check cell: must match exporter
    ]:
        assert needed in code, needed
    assert code.count("family=NOTEBOOK_FAMILY") == 2
    assert "bert-base-uncased" not in code
    compile(code, "nb", "exec")


def test_builder_is_reproducible():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "b", ROOT / "scripts/week6/khang/build_nn_deberta_b1_notebook.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    saved = json.loads((ROOT / "notebooks/NN_DeBERTaV3_B1_seed42_kaggle.ipynb").read_text(encoding="utf-8"))
    assert mod.build() == saved
