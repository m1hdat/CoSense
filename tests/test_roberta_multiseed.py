import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

from scripts.aggregate_pv_roberta_multiseed import (
    build_outputs,
    read_bundle,
    validate_common_identity,
)


def write_bundle(
    root: Path,
    model: str,
    seed: int,
    offset: float = 0.0,
    reverse_predictions: bool = False,
) -> Path:
    path = root / f"PV_RoBERTa_{model}_seed{seed}_full_results.zip"
    dev_ids = ["1", "2"]
    metadata = {
        "task": "pv",
        "model": model,
        "seed": seed,
        "best_epoch": 1,
        "elapsed_seconds_this_invocation": 10.0 + seed,
        "config": {
            "backbone": "FacebookAI/roberta-base",
            "seed": seed,
            "smoke": False,
            "epochs": 8,
        },
        "preprocessing": {"dev": {"rows": 2, "fallback": 0}},
    }
    manifest = {
        "version": 1,
        "seed": 42,
        "task": "pv",
        "partitions": {"train": ["3"], "dev": dev_ids},
    }
    metric_value = (0.2 if model == "B1" else 0.6) + offset
    metrics = {
        "outputs": {
            "Avg": {
                "spearman": {"value": metric_value},
                "rmse": 1.2 - metric_value,
                "n_total": 2,
                "delta_mae_macro": 1.0 - metric_value / 2,
                "context_variance": {"value": metric_value / 2},
            }
        }
    }
    prediction_rows = [
        {
            "context_id": context_id,
            "model": model,
            "seed": str(seed),
            "split": "dev",
            "absolute_error_Avg": str(1.0 - metric_value + index / 10),
        }
        for index, context_id in enumerate(dev_ids)
    ]
    if reverse_predictions:
        prediction_rows.reverse()
    header = list(prediction_rows[0])
    prediction_text = "\t".join(header) + "\n" + "\n".join(
        "\t".join(row[field] for field in header) for row in prediction_rows
    )
    with ZipFile(path, "w", ZIP_DEFLATED) as archive:
        archive.writestr("run_metadata.json", json.dumps(metadata))
        archive.writestr("metrics.json", json.dumps(metrics))
        archive.writestr("split_manifest.json", json.dumps(manifest))
        archive.writestr("predictions.tsv", prediction_text + "\n")
        archive.writestr(
            "training_history.csv",
            "epoch,train_loss,dev_spearman,dev_rmse,seconds\n0,1,0.2,1,10\n",
        )
    return path


def test_multiseed_aggregation_validates_and_computes_paired_gain(tmp_path):
    bundles = []
    for seed, offset in ((42, 0.00), (43, 0.01), (44, -0.01)):
        for model in ("B1", "B2"):
            path = write_bundle(tmp_path, model, seed, offset)
            bundles.append(read_bundle(path, model, seed))

    validate_common_identity(bundles)
    rows, summary = build_outputs(bundles, [42, 43, 44])

    assert len(rows) == 6
    assert summary["validation"]["status"] == "PASS"
    assert summary["validation"]["internal_test_evaluated"] is False
    assert summary["per_model"]["B2"]["spearman"]["mean"] == pytest.approx(0.6)
    assert summary["paired_summary"]["spearman_gain_b2_minus_b1"][
        "mean"
    ] == pytest.approx(0.4)


def test_bundle_rejects_prediction_order_mismatch(tmp_path):
    path = write_bundle(tmp_path, "B1", 42, reverse_predictions=True)
    with pytest.raises(ValueError, match="prediction order"):
        read_bundle(path, "B1", 42)
