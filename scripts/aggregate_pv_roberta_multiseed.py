"""Validate and aggregate PV RoBERTa B1/B2 result ZIPs across seeds.

The input directory must contain one B1 and one B2 ``full_results.zip`` for
every requested seed.  Raw bundles and generated outputs belong under the
ignored ``results/`` tree; the script itself is the reproducible evidence.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from statistics import fmean, stdev
from zipfile import ZipFile


REQUIRED_MEMBERS = {
    "run_metadata.json",
    "metrics.json",
    "predictions.tsv",
    "training_history.csv",
    "split_manifest.json",
}
NAME_PATTERN = re.compile(
    r"^PV_RoBERTa_(B[12])_seed(\d+)_full_results\.zip$"
)
METRIC_FIELDS = ("spearman", "rmse", "delta_mae", "variance_correlation")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    return parser.parse_args()


def read_json(archive: ZipFile, member: str) -> dict:
    return json.loads(archive.read(member).decode("utf-8-sig"))


def read_rows(archive: ZipFile, member: str, delimiter: str) -> list[dict]:
    text = archive.read(member).decode("utf-8-sig")
    return list(csv.DictReader(text.splitlines(), delimiter=delimiter))


def read_bundle(path: Path, expected_model: str, expected_seed: int) -> dict:
    match = NAME_PATTERN.fullmatch(path.name)
    if not match or match.groups() != (expected_model, str(expected_seed)):
        raise ValueError(f"Unexpected result filename: {path.name}")

    with ZipFile(path) as archive:
        members = set(archive.namelist())
        missing = REQUIRED_MEMBERS - members
        if missing:
            raise ValueError(f"{path.name} is missing {sorted(missing)}")
        metadata = read_json(archive, "run_metadata.json")
        metrics = read_json(archive, "metrics.json")
        manifest_bytes = archive.read("split_manifest.json")
        manifest = json.loads(manifest_bytes.decode("utf-8-sig"))
        predictions = read_rows(archive, "predictions.tsv", "\t")
        history = read_rows(archive, "training_history.csv", ",")

    expected_identity = {"task": "pv", "model": expected_model, "seed": expected_seed}
    actual_identity = {key: metadata.get(key) for key in expected_identity}
    if actual_identity != expected_identity:
        raise ValueError(
            f"{path.name}: identity mismatch, expected {expected_identity}, "
            f"found {actual_identity}"
        )
    if metadata.get("config", {}).get("smoke") is not False:
        raise ValueError(f"{path.name}: expected a full run (smoke=false)")
    if metadata.get("config", {}).get("backbone") != "FacebookAI/roberta-base":
        raise ValueError(f"{path.name}: unexpected backbone")
    if not history:
        raise ValueError(f"{path.name}: empty training history")

    dev_ids = [str(value) for value in manifest.get("partitions", {}).get("dev", [])]
    prediction_ids = [row.get("context_id", "") for row in predictions]
    if len(prediction_ids) != len(set(prediction_ids)):
        raise ValueError(f"{path.name}: duplicate context_id in predictions")
    if prediction_ids != dev_ids:
        raise ValueError(f"{path.name}: prediction order differs from manifest dev IDs")
    if any(row.get("model") != expected_model for row in predictions):
        raise ValueError(f"{path.name}: prediction model column mismatch")
    if any(row.get("seed") != str(expected_seed) for row in predictions):
        raise ValueError(f"{path.name}: prediction seed column mismatch")
    if any(row.get("split") != "dev" for row in predictions):
        raise ValueError(f"{path.name}: non-dev prediction found")

    output = metrics.get("outputs", {}).get("Avg", {})
    spearman = output.get("spearman", {}).get("value")
    variance = output.get("context_variance", {}).get("value")
    values = {
        "spearman": spearman,
        "rmse": output.get("rmse"),
        "delta_mae": output.get("delta_mae_macro"),
        "variance_correlation": variance,
    }
    if any(values[field] is None for field in ("spearman", "rmse", "delta_mae")):
        raise ValueError(f"{path.name}: required metric is null")
    if output.get("n_total") != len(predictions):
        raise ValueError(f"{path.name}: metric coverage differs from predictions")

    return {
        "path": path,
        "metadata": metadata,
        "manifest_bytes": manifest_bytes,
        "manifest": manifest,
        "predictions": predictions,
        "history": history,
        "metrics": values,
    }


def comparable_config(metadata: dict) -> dict:
    config = dict(metadata["config"])
    config.pop("seed", None)
    return config


def validate_common_identity(bundles: list[dict]) -> None:
    reference = bundles[0]
    reference_config = comparable_config(reference["metadata"])
    reference_dev = reference["manifest"]["partitions"]["dev"]
    for bundle in bundles[1:]:
        if bundle["manifest_bytes"] != reference["manifest_bytes"]:
            raise ValueError(
                f"{bundle['path'].name}: split manifest differs from the reference"
            )
        if bundle["manifest"]["partitions"]["dev"] != reference_dev:
            raise ValueError(f"{bundle['path'].name}: dev IDs differ from the reference")
        if comparable_config(bundle["metadata"]) != reference_config:
            raise ValueError(
                f"{bundle['path'].name}: non-seed training config differs from reference"
            )


def sample_summary(values: list[float]) -> dict:
    return {
        "mean": fmean(values),
        "sample_sd": stdev(values),
        "n_seeds": len(values),
    }


def prediction_mae(bundle: dict) -> float:
    return fmean(float(row["absolute_error_Avg"]) for row in bundle["predictions"])


def build_outputs(bundles: list[dict], seeds: list[int]) -> tuple[list[dict], dict]:
    by_key = {
        (bundle["metadata"]["model"], bundle["metadata"]["seed"]): bundle
        for bundle in bundles
    }
    rows = []
    paired = []
    for seed in seeds:
        b1 = by_key[("B1", seed)]
        b2 = by_key[("B2", seed)]
        if [row["context_id"] for row in b1["predictions"]] != [
            row["context_id"] for row in b2["predictions"]
        ]:
            raise ValueError(f"Seed {seed}: B1/B2 prediction IDs differ")
        for model, bundle in (("B1", b1), ("B2", b2)):
            row = {
                "model": model,
                "seed": seed,
                "n_dev": len(bundle["predictions"]),
                "best_epoch_index": bundle["metadata"]["best_epoch"],
                "artifact_runtime_seconds": bundle["metadata"][
                    "elapsed_seconds_this_invocation"
                ],
                **bundle["metrics"],
                "prediction_mae": prediction_mae(bundle),
                "fallback_rows": bundle["metadata"]["preprocessing"]["dev"][
                    "fallback"
                ],
            }
            rows.append(row)
        paired.append(
            {
                "seed": seed,
                "spearman_gain_b2_minus_b1": b2["metrics"]["spearman"]
                - b1["metrics"]["spearman"],
                "rmse_gain_b1_minus_b2": b1["metrics"]["rmse"]
                - b2["metrics"]["rmse"],
                "delta_mae_gain_b1_minus_b2": b1["metrics"]["delta_mae"]
                - b2["metrics"]["delta_mae"],
                "prediction_mae_gain_b1_minus_b2": prediction_mae(b1)
                - prediction_mae(b2),
            }
        )

    per_model = {}
    for model in ("B1", "B2"):
        model_rows = [row for row in rows if row["model"] == model]
        per_model[model] = {
            field: sample_summary([float(row[field]) for row in model_rows])
            for field in (*METRIC_FIELDS, "prediction_mae")
            if all(row[field] is not None for row in model_rows)
        }
    paired_summary = {
        field: sample_summary([float(row[field]) for row in paired])
        for field in paired[0]
        if field != "seed"
    }
    summary = {
        "schema_version": 1,
        "task": "pv",
        "backbone": "FacebookAI/roberta-base",
        "split_seed": bundles[0]["manifest"]["seed"],
        "training_seeds": seeds,
        "n_dev": len(bundles[0]["predictions"]),
        "validation": {
            "status": "PASS",
            "bundle_count": len(bundles),
            "same_manifest": True,
            "same_dev_order": True,
            "same_nonseed_config": True,
            "internal_test_evaluated": False,
        },
        "runs": rows,
        "per_model": per_model,
        "paired_by_seed": paired,
        "paired_summary": paired_summary,
        "limitations": [
            "Only three training seeds are available; sample SD is uncertain.",
            "All metrics are frozen dev metrics; internal test remains unopened.",
            "Kaggle wall-clock runtime is recorded separately from artifact runtime.",
        ],
    }
    return rows, summary


def main() -> None:
    args = parse_args()
    seeds = sorted(set(args.seeds))
    if len(seeds) < 2:
        raise ValueError("At least two seeds are required for sample SD")

    bundles = []
    for seed in seeds:
        for model in ("B1", "B2"):
            path = args.input_dir / f"PV_RoBERTa_{model}_seed{seed}_full_results.zip"
            if not path.is_file():
                raise FileNotFoundError(path)
            bundles.append(read_bundle(path, model, seed))
    validate_common_identity(bundles)
    rows, summary = build_outputs(bundles, seeds)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "PV_RoBERTa_multiseed_runs.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    json_path = args.output_dir / "PV_RoBERTa_multiseed_summary.json"
    json_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": "PASS",
                "runs": len(rows),
                "csv": str(csv_path),
                "summary": str(json_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
