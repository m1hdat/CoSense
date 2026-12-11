"""Verify Week-5 DeBERTa complete ZIPs and strict-load best checkpoints offline."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import shutil
import zipfile
from pathlib import Path


EXPECTED_MEMBERS = {
    "README_DOWNLOAD.txt",
    "best.pt",
    "config.json",
    "data_provenance.json",
    "dev/error_analysis.tsv",
    "dev/error_groups.tsv",
    "dev/metrics.json",
    "dev/predictions.tsv",
    "dev/results_bundle.zip",
    "dev/run_metadata.json",
    "dev/split_manifest.json",
    "dev/target_statistics.tsv",
    "dev/training_history.csv",
    "encoder_config/config.json",
    "history.json",
    "metrics_summary.csv",
    "progress.json",
    "resume.pt",
    "run_metadata.json",
    "split_manifest.json",
    "tokenizer/tokenizer.json",
    "tokenizer/tokenizer_config.json",
    "CONTENTS.json",
}
MODEL_MEMBERS = {
    "best.pt",
    "config.json",
    "data_provenance.json",
    "encoder_config/config.json",
    "run_metadata.json",
    "split_manifest.json",
    "tokenizer/tokenizer.json",
    "tokenizer/tokenizer_config.json",
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nn-zip", type=Path, required=True)
    parser.add_argument("--pv-zip", type=Path, required=True)
    parser.add_argument("--nn-results", type=Path, required=True)
    parser.add_argument("--pv-results", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def digest_member(archive: zipfile.ZipFile, member: str) -> str:
    digest = hashlib.sha256()
    with archive.open(member) as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_model(archive: zipfile.ZipFile, destination: Path):
    destination.mkdir(parents=True, exist_ok=True)
    for member in MODEL_MEMBERS:
        target = destination / member
        target.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(member) as source, target.open("wb") as output:
            shutil.copyfileobj(source, output, length=8 * 1024 * 1024)


def strict_load(model_root: Path, task: str):
    import torch
    from torch import nn
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    metadata = json.loads((model_root / "run_metadata.json").read_text(encoding="utf-8"))
    config = json.loads((model_root / "config.json").read_text(encoding="utf-8"))
    expected_outputs = 2 if task == "nn" else 1
    if (metadata.get("task"), metadata.get("model"), metadata.get("seed")) != (
        task,
        "B2",
        42,
    ):
        raise ValueError(f"Unexpected {task} checkpoint identity")
    if config.get("smoke") is not False:
        raise ValueError(f"{task} checkpoint is not a full run")

    class Regressor(nn.Module):
        def __init__(self, encoder):
            super().__init__()
            self.encoder = encoder
            self.encoder.float()
            self.head = nn.Sequential(
                nn.Dropout(0.1),
                nn.Linear(encoder.config.hidden_size * 2, expected_outputs),
            )

        @staticmethod
        def pool(hidden, mask):
            mask = mask.unsqueeze(-1).to(hidden.dtype)
            return (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)

        def forward(self, input_ids, attention_mask, part1_mask, part2_mask):
            hidden = self.encoder(
                input_ids=input_ids, attention_mask=attention_mask
            ).last_hidden_state
            pooled = [self.pool(hidden, part1_mask), self.pool(hidden, part2_mask)]
            return self.head(
                torch.cat(pooled, dim=-1).to(self.head[1].weight.dtype)
            )

    tokenizer = AutoTokenizer.from_pretrained(
        model_root / "tokenizer", use_fast=True, local_files_only=True
    )
    encoder_config = AutoConfig.from_pretrained(
        model_root / "encoder_config", local_files_only=True
    )
    encoder = AutoModel.from_config(encoder_config)
    model = Regressor(encoder)
    checkpoint = torch.load(model_root / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"], strict=True)
    if int(checkpoint["epoch"]) != int(metadata["best_epoch"]):
        raise ValueError(f"{task} checkpoint epoch disagrees with metadata")
    model.eval()

    words = ["The", "flea", "market", "opened", "today", "."]
    encoded = tokenizer(
        words,
        is_split_into_words=True,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=config["max_length"],
    )
    word_ids = encoded.word_ids(0)
    part1 = torch.tensor([[int(value == 1) for value in word_ids]])
    part2 = torch.tensor([[int(value == 2) for value in word_ids]])
    with torch.inference_mode():
        prediction = model(
            encoded["input_ids"], encoded["attention_mask"], part1, part2
        ).squeeze(0)
    values = [float(value) for value in prediction]
    if len(values) != expected_outputs or not all(math.isfinite(value) for value in values):
        raise ValueError(f"Invalid {task} prediction: {values}")

    result = {
        "status": "PASS",
        "task": task,
        "model": "B2",
        "seed": 42,
        "checkpoint_epoch_index": int(checkpoint["epoch"]),
        "checkpoint_epoch_human": int(checkpoint["epoch"]) + 1,
        "strict_state_dict": True,
        "prediction": values,
    }
    del model, encoder, checkpoint
    gc.collect()
    return result


def verify_one(task: str, archive_path: Path, results_path: Path, work_dir: Path):
    with zipfile.ZipFile(archive_path) as archive:
        names = {entry.filename for entry in archive.infolist()}
        if names != EXPECTED_MEMBERS:
            raise ValueError(
                f"{task} complete ZIP layout mismatch: "
                f"missing={sorted(EXPECTED_MEMBERS - names)}, extra={sorted(names - EXPECTED_MEMBERS)}"
            )
        bad_member = archive.testzip()
        if bad_member is not None:
            raise ValueError(f"{task} complete ZIP CRC failure: {bad_member}")
        inner_results_sha256 = digest_member(archive, "dev/results_bundle.zip")
        if inner_results_sha256 != digest_file(results_path):
            raise ValueError(f"{task} embedded results bundle differs from downloaded results ZIP")
        destination = work_dir / task.upper()
        extract_model(archive, destination)

    load_result = strict_load(destination, task)
    return {
        "status": "PASS",
        "archive": archive_path.name,
        "bytes": archive_path.stat().st_size,
        "sha256": digest_file(archive_path),
        "member_count": len(EXPECTED_MEMBERS),
        "crc": "PASS",
        "embedded_results_match": True,
        "model": load_result,
    }


def main():
    args = parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    checks = [
        verify_one("nn", args.nn_zip.resolve(), args.nn_results.resolve(), args.work_dir.resolve()),
        verify_one("pv", args.pv_zip.resolve(), args.pv_results.resolve(), args.work_dir.resolve()),
    ]
    import torch
    import transformers

    report = {
        "status": "PASS",
        "runtime": {"torch": torch.__version__, "transformers": transformers.__version__},
        "checks": checks,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
