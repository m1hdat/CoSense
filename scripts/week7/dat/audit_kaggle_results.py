"""Fetch small version-pinned Kaggle output files; recompute all dev metrics."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
import json
from pathlib import Path
import sys
import urllib.parse
import urllib.request
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'scripts/week6/dat'))
from compartment.data import load_records
from compartment.metrics import evaluate
from check_smoke_outputs import compare_metrics, require
from grid_runner import canonical_hash, make_grid_jobs

SOURCES = [('minhdat27/nn-b2-output','nn','B2'),('minhdat27/nn-b1-output','nn','B1'),
           ('jamel27/pv-b1-output','pv','B1'),('jamel27/pv-b2-output','pv','B2')]
SMALL_FILES = ['CONTENTS.json','GRID_JOB.json','config.json','run_metadata.json','split_manifest.json',
               'dev/run_metadata.json','dev/metrics.json','dev/predictions.tsv','dev/training_history.csv']


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fetch_file(ref, version, name, cache):
    target = cache/ref.replace('/','__')/f'v{version}'/name
    if target.is_file():
        return target.read_bytes()
    url = f'https://www.kaggle.com/api/v1/datasets/download/{ref}/{urllib.parse.quote(name,safe="")}?datasetVersionNumber={version}'
    with urllib.request.urlopen(url,timeout=30) as response:
        data=response.read(2_000_001)
    require(len(data)<=2_000_000,'Small-file download unexpectedly exceeds 2 MB')
    if data.startswith(b'PK'):
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            names=[n for n in z.namelist() if not n.endswith('/')]
            require(len(names)==1 and z.getinfo(names[0]).file_size<=2_000_000,'Unexpected download wrapper')
            require(z.testzip() is None,'Download wrapper CRC failed')
            data=z.read(names[0])
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_bytes(data)
    return data


def audit_run(ref,version,task,variant,item,records,manifest,config,cache):
    tag=item['tag']
    files={name:fetch_file(ref,version,tag+'/'+name,cache) for name in SMALL_FILES}
    contents=json.loads(files['CONTENTS.json']); identity=json.loads(files['GRID_JOB.json'])
    expected=next(j['identity'] for j in make_grid_jobs(config,task,variant,manifest) if j['tag']==tag)
    require(identity==expected and contents['identity']==expected,'Grid identity differs from source experiment')
    inventory={f['name']:f for f in contents['files']}
    for name,data in files.items():
        if name=='CONTENTS.json':continue
        require(len(data)==inventory[name]['bytes'] and sha(data)==inventory[name]['sha256'],'Small member fingerprint differs from original archive inventory: '+name)
    meta=json.loads(files['dev/run_metadata.json']); top=json.loads(files['run_metadata.json'])
    require((meta['task'],meta['model'],meta['seed'])==(task,variant,item['seed']),'Metadata identity differs')
    require(meta['config']==expected['config'] and top['config']==expected['config'],'Full config mismatch')
    require(json.loads(files['config.json'])==expected['config'],'Root config mismatch')
    require(set(meta['actual_split_ids'])=={'train','dev'} and set(top['actual_split_ids'])=={'train','dev'},'Unexpected test or missing partition')
    require(json.loads(files['split_manifest.json'])==manifest,'Frozen manifest differs')
    for split in ('train','dev'):
        ids=[r['context_id'] for r in records if r['context_id'] in set(manifest['partitions'][split])]
        require(meta['actual_split_ids'][split]==ids and top['actual_split_ids'][split]==ids,'Full split membership/order differs')
    frame=pd.read_csv(io.BytesIO(files['dev/predictions.tsv']),sep='\t',dtype={'context_id':str})
    ids=meta['actual_split_ids']['dev']; byid={r['context_id']:r for r in records}
    require(frame.context_id.tolist()==ids and not frame.context_id.duplicated().any(),'Prediction coverage/order differs')
    require(set(frame.task)=={task} and set(frame.model)=={variant} and set(frame.seed)=={item['seed']} and set(frame.split)=={'dev'},'Prediction identity differs')
    require(frame['context'].tolist()==[byid[i]['context'] for i in ids],'Source contexts differ')
    labels=meta['output_order']
    for j,label in enumerate(labels):
        require(np.isfinite(frame['pred_'+label]).all(),'Nonfinite predictions')
        require(np.allclose(frame['gold_'+label],[byid[i]['labels'][j] for i in ids],equal_nan=True),'Gold/reference differs')
    metrics,_=evaluate(frame,task)
    compare_metrics(metrics,json.loads(files['dev/metrics.json']))
    compare_metrics(metrics,contents['metrics'])
    compare_metrics(metrics,item['metrics'])
    history=pd.read_csv(io.BytesIO(files['dev/training_history.csv']))
    require(meta['best_epoch'] in history.epoch.tolist() and len(history)<=8,'Invalid selected epoch/history')
    result=dict(dataset=ref,version=version,tag=tag,task=task,model=variant,family=item['family'],seed=item['seed'],
                rows=len(frame),metrics=metrics,device=meta['device'],packages=meta['packages'],python=meta['python'],
                seconds=meta['elapsed_seconds_this_invocation'],best_epoch_index=meta['best_epoch'],
                preprocessing=meta['preprocessing'],small_member_hashes_match_original_inventory=True,
                source_ids_gold_context_match=True,full_train_dev_coverage=True,test_loaded=False,
                model_weights_downloaded=False,model_weights_independently_verified=False,
                original_zip_sha256_reported_by_queue=item['sha256'],original_zip_bytes_reported_by_queue=item['bytes'])
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--reference-root',type=Path,required=True)
    parser.add_argument('--cache',type=Path,default=ROOT/'.cache/week7_kaggle_results')
    args=parser.parse_args(); config=json.loads((Path(__file__).with_name('recipe_final.json')).read_text(encoding='utf-8'))
    refs={}; sources=[]; work=[]
    for ref,task,variant in SOURCES:
        info=json.load(urllib.request.urlopen('https://www.kaggle.com/api/v1/datasets/view/'+ref,timeout=25))
        version=info['currentVersionNumber']
        metadata=json.loads(fetch_file(ref,version,f'{task.upper()}_{variant}_QUEUE_STATUS.json',args.cache))
        require(metadata['status']=='COMPLETE' and metadata['total']==9 and len(metadata['completed'])==9,'Queue not complete')
        if task not in refs:
            records=load_records(args.reference_root/f'data/train/en-{task}-train.tsv',task)
            manifest=json.loads((args.reference_root/f'data/splits/{task}/split_manifest.json').read_text(encoding='utf-8-sig'))
            refs[task]=(records,manifest)
        records,manifest=refs[task]
        expected={j['tag'] for j in make_grid_jobs(config,task,variant,manifest)}
        require({r['tag'] for r in metadata['completed']}==expected,'Missing/duplicate backbone or seed in queue')
        sources.append(dict(dataset=ref,url='https://www.kaggle.com/datasets/'+ref,version=version,
                            queue_status='COMPLETE',run_count=9,last_updated=info.get('lastUpdated')))
        for item in metadata['completed']:
            work.append((ref,version,task,variant,item,records,manifest,config,args.cache))
    results=[]
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures={pool.submit(audit_run,*job):job[4]['tag'] for job in work}
        for future in as_completed(futures):
            result=future.result();results.append(result)
            print('PASS',len(results),'/36:',result['tag'],flush=True)
    results.sort(key=lambda r:(r['task'],r['model'],r['family'],r['seed']))
    out=Path(__file__).parent
    table=pd.DataFrame([dict(task=r['task'],model=r['model'],family=r['family'],seed=r['seed'],output=o,
                             rows=r['rows'],spearman=v['spearman']['value'],rmse=v['rmse'],mae=v['mae'],
                             delta_mae=v['delta_mae_macro'],variance_correlation=v['context_variance']['value'],
                             seconds=r['seconds'],device=r['device']) for r in results for o,v in r['metrics']['outputs'].items()])
    table.to_csv(out/'GRID_RUN_METRICS.csv',index=False)
    summary=table.groupby(['task','model','family','output']).agg(seeds=('seed','count'),spearman_mean=('spearman','mean'),
                spearman_sd=('spearman','std'),rmse_mean=('rmse','mean'),mae_mean=('mae','mean'),delta_mae_mean=('delta_mae','mean')).reset_index()
    summary.to_csv(out/'GRID_SUMMARY.csv',index=False)
    evidence=dict(verified_on='2026-12-15',sources=sources,runs_verified=36,
                  validation_scope='version-pinned small files, original member inventory fingerprints and independent dev metric recomputation; no weights or model-ZIP verification',
                  total_small_member_bytes=sum(p.stat().st_size for p in args.cache.rglob('*') if p.is_file()),
                  same_environment_all_runs=len({canonical_hash(dict(device=r['device'],packages=r['packages'],python=r['python'])) for r in results})==1,
                  checkpoint_inference_executed=False,test_used=False,runs=results)
    (out/'GRID_RESULTS_AUDIT.json').write_text(json.dumps(evidence,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print('SUMMARY',summary.to_json(orient='records'),flush=True)
    print('VERIFIED 36 FULL DEV RUNS. No model weights downloaded or inference replay claimed.',flush=True)


if __name__=='__main__':
    main()
