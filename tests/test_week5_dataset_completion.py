"""Versioned dev downloads must keep integrity and previous source provenance."""
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import pytest

DIRECTORY = Path(__file__).resolve().parents[1]/'scripts/week5/cuong'
sys.path.insert(0, str(DIRECTORY))
from fetch_grid_results import check_member, check_split_membership, small_file
from complete_from_datasets import previous_results, same_numeric_result, validate_numeric_gates


@pytest.mark.parametrize('problem', ['same_size_corruption', 'wrong_size'])
def test_download_inventory_rejects_changed_member(problem):
    expected = dict(bytes=4, sha256=hashlib.sha256(b'gold').hexdigest())
    data = b'fake' if problem == 'same_size_corruption' else b'gold!'
    with pytest.raises(ValueError, match='inventory'):
        check_member(data, expected)


def test_download_pins_version_and_cache_can_be_read_offline(tmp_path, monkeypatch):
    import fetch_grid_results as fetch
    urls = []
    def response(url, timeout):
        urls.append(url)
        return io.BytesIO(b'{"synthetic":true}')
    monkeypatch.setattr(fetch.urllib.request, 'urlopen', response)
    assert small_file('owner/data', 'run/dev/config.json', tmp_path) == b'{"synthetic":true}'
    assert urls[0].endswith('run%2Fdev%2Fconfig.json?datasetVersionNumber=1')
    def offline(*args, **kwargs):
        raise AssertionError('Cached data should not make a network request')
    monkeypatch.setattr(fetch.urllib.request, 'urlopen', offline)
    assert small_file('owner/data', 'run/dev/config.json', tmp_path) == b'{"synthetic":true}'


def test_download_rejects_multiple_member_wrapper(tmp_path, monkeypatch):
    import fetch_grid_results as fetch
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w') as archive:
        archive.writestr('one.json', '{}')
        archive.writestr('two.json', '{}')
    monkeypatch.setattr(fetch.urllib.request, 'urlopen', lambda *args, **kwargs: io.BytesIO(buffer.getvalue()))
    with pytest.raises(ValueError, match='wrapper'):
        small_file('owner/data', 'run/config.json', tmp_path)


def test_previous_results_reject_missing_or_changed_source_bytes(tmp_path):
    previous = tmp_path/'previous'; previous.mkdir()
    (previous/'case.json').write_text(json.dumps(dict(replicates=10, seed=42, sources=dict(
        a=dict(filename='A_results.zip', sha256='not-available'),
        b=dict(filename='B_results.zip', sha256='not-available')))))
    with pytest.raises(ValueError, match='source bytes'):
        previous_results(previous, tmp_path/'missing_historical', tmp_path/'missing_received', 10)


def test_previous_results_reject_different_bootstrap_settings(tmp_path):
    previous = tmp_path/'previous'; previous.mkdir()
    (previous/'case.json').write_text(json.dumps(dict(replicates=20, seed=42)))
    with pytest.raises(ValueError, match='settings differ'):
        previous_results(previous, tmp_path/'historical', tmp_path/'received', 10)


def test_numeric_gate_does_not_mark_partial_matrix_complete():
    with pytest.raises(ValueError, match='Incomplete numeric matrix'):
        validate_numeric_gates({'pv_b2_vs_b1_seed42': {}}, {'status': 'passed'})


def test_numeric_gate_does_not_accept_blocked_real_parity():
    with pytest.raises(ValueError, match='Real PV42 parity has not passed'):
        validate_numeric_gates({}, {'status': 'blocked'})


@pytest.mark.parametrize('problem', ['partial_train', 'duplicate_dev', 'unexpected_test'])
def test_actual_training_and_dev_membership_must_match_manifest(problem):
    manifest = {'partitions': {'train': ['t1', 't2'], 'dev': ['d1', 'd2']}}
    meta = {'actual_split_ids': {'train': ['t1', 't2'], 'dev': ['d1', 'd2']}}
    check_split_membership(meta, manifest)
    if problem == 'partial_train':
        meta['actual_split_ids']['train'] = ['t1']
    elif problem == 'duplicate_dev':
        meta['actual_split_ids']['dev'] = ['d1', 'd1']
    else:
        meta['actual_split_ids']['test'] = ['heldout']
    with pytest.raises(ValueError, match='metadata partitions|differ from frozen manifest'):
        check_split_membership(meta, manifest)


@pytest.mark.parametrize('change, accepted', [('roundoff', True), ('effect', False), ('label', False)])
def test_saved_results_tolerate_roundoff_but_reject_effect_or_label_changes(change, accepted):
    import copy
    old = {'Avg': {'rmse': {'gain': .1, 'ci95': [.02, .18], 'conclusion': 'a_better',
                            'valid_replicates': 10000, 'invalid_replicates': 0}}}
    new = copy.deepcopy(old)
    if change == 'roundoff':
        new['Avg']['rmse']['gain'] += 1e-15
        new['Avg']['rmse']['ci95'][0] += 1e-15
    elif change == 'effect':
        new['Avg']['rmse']['gain'] += 1e-4
    else:
        new['Avg']['rmse']['conclusion'] = 'not_distinguished'
    assert same_numeric_result(old, new) is accepted
