"""Week-5 Phat notebook contracts; no pretrained downloads or training."""

import ast
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REVISION = "8ccc9b6f36199bec6961081d44eb72fb3f7353f3"


def notebook_code(notebook: dict) -> str:
    return "\n".join(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    )


def test_deberta_week5_notebook_contracts():
    for task in ("nn", "pv"):
        path = ROOT / f"notebooks/{task.upper()}_DeBERTaV3_B2_seed42_kaggle.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        metadata = notebook["metadata"]["cosense"]
        assert metadata == {
            "standalone": True,
            "model": "B2",
            "task": task,
            "backbone_family": "DeBERTaV3",
            "backbone": "microsoft/deberta-v3-base",
            "revision": REVISION,
            "training_seed": 42,
            "split_seed": 42,
            "preprocessing_gate": True,
            "internal_test": False,
            "default_mode": "smoke",
            "experiment_stage": "pilot",
        }

        joined = notebook_code(notebook)
        required = [
            "'sentencepiece': ('0.2','1','sentencepiece>=0.2,<1')",
            "backbone='microsoft/deberta-v3-base'",
            f"revision='{REVISION}'",
            "SMOKE = True",
            "EVALUATE_LOCAL_TEST = False",
            "for split in ('train', 'dev'):",
            "PREPROCESSING_GATE.get('status') != 'PASS'",
            "empty_constituent_masks",
            "internal_test_evaluated': False",
            "family=NOTEBOOK_FAMILY",
            "evaluate_test=False",
            "torch.cat(pooled,dim=-1).to(self.head[1].weight.dtype)",
            "self.encoder.float()",
            "Non-finite predictions:",
        ]
        for value in required:
            assert value in joined
        assert "for split in ('train', 'dev', 'test')" not in joined
        assert "EVALUATE_LOCAL_TEST = True" not in joined
        assert "return self.head(torch.cat(pooled,dim=-1))" not in joined

        for cell in notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            tree = ast.parse("".join(cell["source"]))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    assert node.level == 0
                    assert not (node.module or "").startswith("compartment")
                if isinstance(node, ast.Import):
                    assert all(not alias.name.startswith("compartment") for alias in node.names)


def test_deberta_plan_lock_is_consistent():
    lock = json.loads(
        (ROOT / "scripts/week5/phat/deberta_plan_lock.json").read_text(encoding="utf-8")
    )
    assert lock["tasks"] == ["nn", "pv"]
    assert lock["training_seeds"] == [42]
    assert lock["split_seed"] == 42
    assert lock["run_budget"] == {
        "smoke_runs": 2,
        "full_runs": 2,
        "extension_seed_runs": 0,
    }
    assert "internal test remains disabled" in lock["test_policy"]


def test_deberta_complete_verifier_contract():
    path = ROOT / "scripts/week5/phat/verify_deberta_complete.py"
    source = path.read_text(encoding="utf-8")
    ast.parse(source)
    required = [
        "EXPECTED_MEMBERS",
        "archive.testzip()",
        'digest_member(archive, "dev/results_bundle.zip")',
        'model.load_state_dict(checkpoint["model"], strict=True)',
        '"checkpoint_epoch_human"',
        '"embedded_results_match": True',
        '"status": "PASS"',
    ]
    for value in required:
        assert value in source
