"""Build standalone PV RoBERTa B1/B2 Kaggle notebooks for seeds 43 and 44."""

from __future__ import annotations

import copy
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "notebooks/PV_RoBERTa_B1_B2_seed42_kaggle.ipynb"
EXTENSION_SEEDS = (43, 44)


def replace_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise RuntimeError(f"Expected one occurrence of {old!r}; found {text.count(old)}")
    return text.replace(old, new)


def build(seed: int) -> dict:
    if seed not in EXTENSION_SEEDS:
        raise ValueError(f"Extension seed must be one of {EXTENSION_SEEDS}")
    notebook = json.loads(SOURCE.read_text(encoding="utf-8"))
    notebook = copy.deepcopy(notebook)

    by_id = {cell["id"]: cell for cell in notebook["cells"]}
    intro = by_id["roberta-intro"]
    intro_text = "".join(intro["source"])
    intro_text = replace_once(
        intro_text,
        "# CoSense PV RoBERTa — B1/B2 seed 42",
        f"# CoSense PV RoBERTa — B1/B2 seed {seed}",
    )
    intro_text = replace_once(
        intro_text,
        "seed 43/44 chỉ được mở khi B2 seed 42 được phân loại `better` hoặc `inconclusive`",
        f"seed {seed} được mở vì decision artifact của B2 seed 42 cho phép mở rộng",
    )
    intro["source"] = intro_text.splitlines(keepends=True)

    config = by_id["roberta-config"]
    config_text = "".join(config["source"])
    config_text = replace_once(config_text, "SEED = 42\nSPLIT_SEED = 42", f"SEED = {seed}\nSPLIT_SEED = 42")
    config_text = replace_once(
        config_text,
        "if TASK != 'pv' or SEED != 42 or SPLIT_SEED != 42:",
        f"if TASK != 'pv' or SEED != {seed} or SPLIT_SEED != 42:",
    )
    config_text = replace_once(
        config_text,
        "Notebook này chỉ dành cho PV seed 42 trên frozen split seed 42.",
        f"Notebook này chỉ dành cho PV training seed {seed} trên frozen split seed 42.",
    )
    config["source"] = config_text.splitlines(keepends=True)

    gate = by_id["roberta-gate"]
    gate_text = replace_once(
        "".join(gate["source"]),
        "PV_RoBERTa_seed42_preprocessing_gate.json",
        f"PV_RoBERTa_seed{seed}_preprocessing_gate.json",
    )
    gate["source"] = gate_text.splitlines(keepends=True)

    metrics = by_id["roberta-metrics"]
    metrics_text = replace_once(
        "".join(metrics["source"]),
        "PV_RoBERTa_seed42_decision.json",
        f"PV_RoBERTa_seed{seed}_decision.json",
    )
    metrics["source"] = metrics_text.splitlines(keepends=True)

    final = by_id["roberta-save"]
    final_text = "".join(final["source"])
    final_text = final_text.replace(
        "PV_RoBERTa_seed42_preprocessing_gate.json",
        f"PV_RoBERTa_seed{seed}_preprocessing_gate.json",
    ).replace(
        "PV_RoBERTa_seed42_decision.json",
        f"PV_RoBERTa_seed{seed}_decision.json",
    )
    final_text = replace_once(
        final_text,
        "Không chạy seed 43/44 trong notebook này. Chỉ tạo notebook multi-seed riêng sau khi đọc\n`seed_43_44_allowed` và kiểm tra thủ công identity/config/artifact của cả hai run.",
        f"Notebook này chỉ chạy training seed {seed}. Không đổi frozen split seed 42, recipe hoặc internal-test lock.",
    )
    final["source"] = final_text.splitlines(keepends=True)

    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            cell["execution_count"] = None
            cell["outputs"] = []

    metadata = notebook["metadata"]["cosense"]
    metadata["training_seed"] = seed
    metadata["split_seed"] = 42
    metadata["extension_gate_source"] = "PV_RoBERTa_seed42_decision.json"
    metadata["generated_by"] = "scripts/build_pv_roberta_extension_notebooks.py"
    return notebook


def main() -> None:
    for seed in EXTENSION_SEEDS:
        target = ROOT / f"notebooks/PV_RoBERTa_B1_B2_seed{seed}_kaggle.ipynb"
        notebook = build(seed)
        target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"Wrote {target.relative_to(ROOT)} with {len(notebook['cells'])} cells")


if __name__ == "__main__":
    main()
