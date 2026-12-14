"""Summarize same-split BERT/RoBERTa NN runs without selecting on test."""
import argparse
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/'src'))
from compartment.data import load_records
from compartment.metrics import evaluate
from check_smoke_outputs import compare_metrics, require


def decision_from_gains(gains):
    # All three same-seed gains must be positive before the plan's CI conditions can matter.
    return 'fails_required_positive_gain_all_seeds' if not all(g > 0 for g in gains) else 'requires_ci_and_rmse_checks'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--downloads', type=Path, required=True)
    parser.add_argument('--reference-root', type=Path, required=True)
    args = parser.parse_args()
    ref = args.reference_root
    manifest = json.loads((ref/'data/splits/nn/split_manifest.json').read_text(encoding='utf-8-sig'))
    raw = load_records(ref/'data/train/en-nn-train.tsv', 'nn')
    byid = {r['context_id']: r for r in raw}
    ids = [r['context_id'] for r in raw if r['context_id'] in set(manifest['partitions']['dev'])]
    rows, environments, configs = [], [], []
    for seed in (42,43,44):
        for family in ('BERT','RoBERTa'):
            if family == 'RoBERTa':
                path = args.downloads/f'NN_RoBERTa_B2_seed{seed}_full_results.zip'
                source = path.name
            elif seed == 42:
                path = ref/'results/week4_dat/received_kaggle/envmatch/B2_seed42_envmatch/results.zip'
                source = 'Week4 BERT B2 seed42 envmatch results.zip'
            else:
                path = ref/f'results/nn/B2_seed{seed}/results.zip'
                source = f'Historical BERT B2 seed{seed} results.zip'
            with zipfile.ZipFile(path) as z:
                require(z.testzip() is None, 'Results CRC failure')
                meta = json.loads(z.read('run_metadata.json'))
                require((meta['task'],meta['model'],meta['seed']) == ('nn','B2',seed), 'Wrong comparison identity')
                require(meta['config']['smoke'] is False, 'Smoke cannot enter a full-run comparison')
                require(set(meta['actual_split_ids']) == {'train','dev'}, 'Internal test loaded')
                require(json.loads(z.read('split_manifest.json')) == manifest, 'Comparison split mismatch')
                frame = pd.read_csv(io.BytesIO(z.read('predictions.tsv')),sep='\t',dtype={'context_id':str})
                require(frame.context_id.tolist() == ids, 'Comparison dev coverage/order differs')
                require(frame['context'].tolist() == [byid[i]['context'] for i in ids], 'Source context differs')
                for j,label in enumerate(('ModAvg','HeadAvg')):
                    require(np.allclose(frame['gold_'+label], [byid[i]['labels'][j] for i in ids]), 'Source gold differs')
                measured,_ = evaluate(frame,'nn')
                stored = json.loads(z.read('metrics.json'))
                comparable = json.loads(json.dumps(measured))
                for label in ('ModAvg','HeadAvg'):
                    if 'mae' not in stored['outputs'][label]: comparable['outputs'][label].pop('mae')
                compare_metrics(comparable,stored)
            require(meta['config']['backbone'] == ('bert-base-uncased' if family == 'BERT' else 'FacebookAI/roberta-base'), 'Wrong backbone')
            configs.append({k:v for k,v in meta['config'].items() if k not in ('seed','backbone','revision')})
            environments.append(dict(device=meta['device'],packages=meta['packages'],python=meta['python']))
            for label,value in measured['outputs'].items():
                rows.append(dict(task='nn',model='B2',family=family,seed=seed,output=label,dev_rows=len(frame),
                                 spearman=value['spearman']['value'],rmse=value['rmse'],mae=value['mae'],
                                 source=source,device=meta['device'],seconds=meta['elapsed_seconds_this_invocation']))
    require(all(c == configs[0] for c in configs), 'Non-backbone training configs differ')
    require(all(e == environments[0] for e in environments), 'Use envmatched baselines for this comparison')
    table = pd.DataFrame(rows)
    summaries = []
    for label in ('ModAvg','HeadAvg'):
        a = table[(table.family=='BERT') & (table.output==label)].sort_values('seed')
        b = table[(table.family=='RoBERTa') & (table.output==label)].sort_values('seed')
        gains = b.spearman.to_numpy()-a.spearman.to_numpy()
        summaries.append(dict(output=label,bert_mean=float(a.spearman.mean()),bert_sd=float(a.spearman.std(ddof=1)),
                              roberta_mean=float(b.spearman.mean()),roberta_sd=float(b.spearman.std(ddof=1)),
                              mean_spearman_gain=float(gains.mean()),paired_gains=gains.tolist(),
                              bert_rmse_mean=float(a.rmse.mean()),roberta_rmse_mean=float(b.rmse.mean()),
                              necessary_condition=decision_from_gains(gains.tolist())))
    out = Path(__file__).parent
    table.to_csv(out/'NN_BACKBONE_RUNS.csv',index=False)
    evidence=dict(verified_on='2026-12-14',task='nn',split='dev504',seeds=[42,43,44],
                  same_manifest_order_gold=True,same_non_backbone_config=True,same_environment=True,
                  seed42_baseline='BERT B2 seed42 envmatch, same predictions as historical pilot',
                  summary=summaries,ci_computed=False,test_used=False,
                  conclusion='RoBERTa fails the required per-seed Spearman improvement condition; no evidence to replace BERT under the stated rule.',
                  team_final_recipe_locked=False,scope='Selected 504/231 bundle only, not the team plan 505/236')
    (out/'NN_BACKBONE_SUMMARY.json').write_text(json.dumps(evidence,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(evidence,indent=2),flush=True)


if __name__ == '__main__':
    main()
