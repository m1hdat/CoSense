"""Full-run coverage must not count reruns or mislabeled smoke as completion."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import zipfile

import pytest

HERE = Path(__file__).resolve().parents[1] / 'scripts/week6/dat'
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location('week6_full', HERE/'check_full_outputs.py')
full = importlib.util.module_from_spec(spec)
spec.loader.exec_module(full)


def test_coverage_counts_distinct_backbone_task_seed_not_download_count():
    old = [dict(task=t, seed=s) for t in ('nn', 'pv') for s in (43, 44)]
    new = [dict(task='nn', seed=43, backbone='bert-base-uncased'),
           dict(task='pv', seed=43, backbone='bert-base-uncased'),
           dict(task='nn', seed=42, backbone='FacebookAI/roberta-base')]
    summary = full.summarize_coverage(new, old)
    assert summary['distinct_required_full_runs_verified'] == 5
    assert [r['seed'] for r in summary['remaining']] == [43, 44]
    complete = new + [dict(task='nn', seed=s, backbone='FacebookAI/roberta-base') for s in (43,44)]
    assert full.summarize_coverage(complete, old)['remaining'] == []


def test_audit_rejects_smoke_even_if_archive_is_named_full(tmp_path):
    from check_smoke_outputs import RESULT_MEMBERS
    run = dict(tag='NN_B2_seed43', task='nn', seed=43, backbone='bert-base-uncased')
    results = tmp_path/'NN_B2_seed43_full_results.zip'
    metadata = dict(task='nn', model='B2', seed=43,
                    config=dict(backbone='bert-base-uncased', smoke=True, epochs=1, smoke_rows=16))
    with zipfile.ZipFile(results, 'w') as z:
        for name in RESULT_MEMBERS:
            payload = json.dumps(metadata) if name == 'run_metadata.json' else '{}'
            z.writestr(name, payload)
    complete = tmp_path/'NN_B2_seed43_full_complete.zip'
    complete.write_bytes(b'placeholder-not-loaded-before-mode-check')
    for role, p in [('results', results), ('complete', complete)]:
        run[role+'_bytes'] = p.stat().st_size
        run[role+'_sha'] = hashlib.sha256(p.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match='smoke/full mode'):
        full.audit(run, tmp_path, tmp_path, smoke=False)


def test_positive_average_does_not_override_negative_seed_in_backbone_rule():
    spec = importlib.util.spec_from_file_location('week6_summary', HERE/'summarize_roberta_nn.py')
    summary = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(summary)
    assert summary.decision_from_gains([-.004, .071, .060]) == 'fails_required_positive_gain_all_seeds'
    assert summary.decision_from_gains([.01, -.08, -.03]) == 'fails_required_positive_gain_all_seeds'
    assert summary.decision_from_gains([0.0, .02, .03]) == 'fails_required_positive_gain_all_seeds'
    assert summary.decision_from_gains([.01, .02, .03]) == 'requires_ci_and_rmse_checks'
