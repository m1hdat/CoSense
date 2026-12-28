"""Summarize recipe-aligned dev slices from version-pinned Kaggle outputs."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from statistics import mean, stdev
from urllib.parse import quote
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

VERSION = 1
LIMIT = 2_000_000
SOURCES = {
    ('nn', 'B1'): 'minhdat27/nn-b1-output',
    ('nn', 'B2'): 'minhdat27/nn-b2-output',
    ('pv', 'B1'): 'jamel27/pv-b1-output',
    ('pv', 'B2'): 'jamel27/pv-b2-output',
}
RECIPE = {
    'nn': ('DeBERTaV3', 'microsoft/deberta-v3-base',
           '8ccc9b6f36199bec6961081d44eb72fb3f7353f3', 504, ('ModAvg', 'HeadAvg')),
    'pv': ('BERT', 'bert-base-uncased',
           '86b5e0934494bd15c9632b12f734a8a67f723594', 231, ('Avg',)),
}


def fetch(ref, name):
    root = 'https://www.kaggle.com/api/v1/datasets/download'
    url = f'{root}/{ref}/{quote(name, safe="")}?datasetVersionNumber={VERSION}'
    with urlopen(url, timeout=30) as response:
        data = response.read(LIMIT + 1)
    if len(data) > LIMIT:
        raise ValueError(f'Oversized metadata file: {name}')
    if data.startswith(b'PK'):
        with ZipFile(BytesIO(data)) as archive:
            files = [item for item in archive.infolist() if not item.is_dir()]
            if len(files) != 1 or files[0].file_size > LIMIT:
                raise ValueError(f'Unexpected download wrapper: {name}')
            data = archive.read(files[0])
    return data


def load_run(job):
    (task, model), seed = job
    ref = SOURCES[task, model]
    family, backbone, revision, count, outputs = RECIPE[task]
    tag = f'{task.upper()}_{family}_{model}_seed{seed}_full'

    def require(condition, message):
        if not condition:
            raise ValueError(f'{tag}: {message}')

    contents = json.loads(fetch(ref, f'{tag}/CONTENTS.json'))
    inventory = {item['name']: item for item in contents['files']}
    payload = {}
    for name in ('dev/predictions.tsv', 'dev/run_metadata.json', 'split_manifest.json'):
        data = fetch(ref, f'{tag}/{name}')
        require(len(data) == inventory[name]['bytes'] and
                sha256(data).hexdigest() == inventory[name]['sha256'], f'inventory mismatch for {name}')
        payload[name] = data

    metadata = json.loads(payload['dev/run_metadata.json'])
    manifest = json.loads(payload['split_manifest.json'])
    config = metadata['config']
    require((metadata['task'], metadata['model'], metadata['seed']) == (task, model, seed),
            'metadata identity mismatch')
    expected = dict(backbone=backbone, revision=revision, seed=seed, smoke=False, lr=2e-5,
                    batch_size=8, accumulation=2, epochs=8, patience=2, max_length=128,
                    fallback='expression')
    require(all(config.get(key) == value for key, value in expected.items()), 'recipe config mismatch')
    require(manifest['seed'] == 42 and set(metadata['actual_split_ids']) == {'train', 'dev'},
            'unexpected split or test evaluation')
    pred = pd.read_csv(BytesIO(payload['dev/predictions.tsv']), sep='\t', dtype={'context_id': str})
    ids = pred.context_id.tolist()
    require(len(ids) == len(set(ids)) == count and ids == metadata['actual_split_ids']['dev']
            and set(ids) == set(manifest['partitions']['dev']), 'dev coverage mismatch')
    require(set(pred.task) == {task} and set(pred.model) == {model} and set(pred.split) == {'dev'}
            and set(pred.seed) == {seed}, 'prediction identity mismatch')
    for output in outputs:
        columns = [f'{prefix}_{output}' for prefix in ('gold', 'pred', 'annotation_std')]
        require(np.isfinite(pred[columns].to_numpy()).all(), f'nonfinite cells for {output}')
        value = (pred[f'gold_{output}'] - pred[f'pred_{output}']).abs().mean()
        require(np.isclose(value, contents['metrics']['outputs'][output]['mae'], atol=1e-10, rtol=0),
                f'full dev MAE mismatch for {output}')
    preprocessing = metadata['preprocessing']
    require(preprocessing['dev']['rows'] == count
            and preprocessing['dev']['fallback'] == pred.fallback_reason.notna().sum()
            and preprocessing['dev']['truncated'] == pred.truncated.sum(), 'preprocessing mismatch')
    return task, model, seed, tag, pred, manifest, preprocessing


def pv_gap(row):
    spans = json.loads(row.spans) if isinstance(row.spans, str) else None
    if spans is None:
        return 'PV chưa căn chỉnh'
    gap = row.context[spans[0][1]:spans[1][0]]
    return 'PV tách rời' if any(character.isalnum() or character == '_' for character in gap) else 'PV liền kề'


def summarize(runs):
    result = {'runs': [], 'thresholds': {}, 'rows': []}
    for task, (_, _, _, _, outputs) in RECIPE.items():
        subset = [run for run in runs if run[0] == task]
        baseline, manifest = subset[0][4:6]
        identity = ['context_id', 'context', 'context_length', 'alignment_status', 'spans']
        identity += [f'{prefix}_{output}' for prefix, output in product(('gold', 'annotation_std'), outputs)]
        for _, model, seed, tag, frame, current_manifest, prep in subset:
            if current_manifest != manifest or not frame[identity].equals(baseline[identity]):
                raise ValueError(f'{tag}: cohort differs across variants or seeds')
            result['runs'].append(dict(task=task, model=model, seed=seed, tag=tag, preprocessing=prep))

        length = float(baseline.context_length.quantile(.25))
        deviations = {output: float(baseline[f'annotation_std_{output}'].quantile(.75)) for output in outputs}
        result['thresholds'][task] = {'short': length, 'high_std': deviations}
        gap = baseline.apply(pv_gap, axis=1) if task == 'pv' else None

        for model, output in product(('B1', 'B2'), outputs):
            frames = [run[4] for run in subset if run[1] == model]
            fallback = frames[0].fallback_reason.notna()
            if any(not fallback.equals(frame.fallback_reason.notna()) for frame in frames):
                raise ValueError(f'{task}/{model}: fallback membership differs by seed')
            masks = {'Toàn bộ dev': pd.Series(True, index=baseline.index),
                     'Fallback': fallback, 'Không fallback': ~fallback,
                     'Câu ngắn': baseline.context_length <= length,
                     'Annotation Std cao': baseline[f'annotation_std_{output}'] >= deviations[output]}
            if gap is not None:
                for group in ('PV tách rời', 'PV liền kề', 'PV chưa căn chỉnh'):
                    masks[group] = gap == group
            for group, mask in masks.items():
                count = int(mask.sum())
                scores = [float((f.loc[mask, f'gold_{output}'] - f.loc[mask, f'pred_{output}']).abs().mean())
                          for f in frames] if count else []
                result['rows'].append(dict(task=task, model=model, output=output, group=group, n=count,
                                           seeds=scores, mean=mean(scores) if scores else None,
                                           sd=stdev(scores) if scores else None))
    return result


def main():
    with ThreadPoolExecutor(max_workers=8) as pool:
        runs = list(pool.map(load_run, product(SOURCES, (42, 43, 44))))
    print(json.dumps(summarize(runs), ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
