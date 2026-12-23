"""Queue/export/recovery tests; tiny random models are not research evidence."""
import copy
import importlib.util
import json
from pathlib import Path
import zipfile

import numpy as np
import pytest

from test_pipeline import fixture_records
from compartment.splits import make_splits

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT/'scripts/week7/dat'
spec = importlib.util.spec_from_file_location('grid', HERE/'grid_runner.py')
grid = importlib.util.module_from_spec(spec)
spec.loader.exec_module(grid)


def fixture_grid():
    records = fixture_records(targets=8)
    manifest = make_splits(records)
    config = json.loads((HERE/'recipe_final.json').read_text(encoding='utf-8'))
    config['tasks']['nn'] = dict(rows=len(records),dev_rows=len(manifest['partitions']['dev']),manifest_sha256=grid.canonical_hash(manifest))
    return records,manifest,config


def test_ready_json_and_nine_distinct_jobs(tmp_path):
    records,manifest,config = fixture_grid()
    chosen = grid.load_grid_config(tmp_path,config)
    jobs = grid.make_grid_jobs(chosen,'nn','B2',manifest)
    assert len(jobs) == len({j['tag'] for j in jobs}) == 9
    assert {j['identity']['family'] for j in jobs} == {'BERT','RoBERTa','DeBERTaV3'}
    assert all(not j['config']['smoke'] and j['config']['epochs']==8 and not j['identity']['evaluate_local_test'] for j in jobs)
    (tmp_path/'recipe_final.json').write_text(json.dumps(config))
    assert grid.load_grid_config(tmp_path,{}) == config
    pending = dict(config,status='pending')
    (tmp_path/'recipe_final.json').write_text(json.dumps(pending))
    with pytest.raises(ValueError,match='new ready'):
        grid.load_grid_config(tmp_path,config)


def test_dataset_and_test_opening_are_rejected():
    records,manifest,config = fixture_grid()
    wrong = copy.deepcopy(manifest)
    wrong['partitions']['dev'] = list(reversed(wrong['partitions']['dev']))
    with pytest.raises(ValueError,match='manifest differs'):
        grid.validate_grid_dataset(config,'nn',records,wrong)
    config['evaluate_local_test'] = True
    with pytest.raises(ValueError,match='test evaluation must be false'):
        grid.validate_grid_config(config)


def test_low_disk_and_unowned_partial_are_preserved(tmp_path):
    records,manifest,config = fixture_grid()
    def forbidden(*a,**kw): raise AssertionError('must fail before training')
    with pytest.raises(OSError,match='Insufficient'):
        grid.execute_grid(config,'nn','B1',records,manifest,{},tmp_path,forbidden,forbidden,min_free_bytes=10**30)
    job = grid.make_grid_jobs(config,'nn','B1',manifest)[0]
    root = tmp_path/'.week7_scratch'/job['tag']
    root.mkdir()
    (root/'unrelated.txt').write_text('preserve')
    with pytest.raises(ValueError,match='Partial run preserved'):
        grid.execute_grid(config,'nn','B1',records,manifest,{},tmp_path,forbidden,forbidden,min_free_bytes=0)
    assert (root/'unrelated.txt').read_text() == 'preserve'
    with pytest.raises(ValueError,match='unowned'):
        grid.remove_owned_run(root,tmp_path/'.week7_scratch',job['identity'])


@pytest.mark.parametrize('variant',['B1','B2'])
def test_nine_real_tiny_model_exports_restore_skip_and_corruption(tmp_path,variant):
    torch = pytest.importorskip('torch')
    transformers = pytest.importorskip('transformers')
    from tokenizers import Tokenizer,models,normalizers,pre_tokenizers,processors
    nb = json.loads((HERE/f'0{1 if variant=="B1" else 2}_NN_{variant}_GRID_week7.ipynb').read_text(encoding='utf-8'))
    ns = {}
    for c in nb['cells']:
        source = ''.join(c['source'])
        if c['cell_type']=='code' and source.startswith(('# ===== data.py','# ===== metrics.py','# ===== tokenization.py')):
            exec(compile(source,'grid-shared-code','exec'),ns)
    records,manifest,config = fixture_grid()
    vocab = {v:i for i,v in enumerate(['[PAD]','[UNK]','[CLS]','[SEP]','[MASK]','book','contains','today','.'] + [f'word{i}' for i in range(8)] + [f'example{i}' for i in range(3)])}
    backend = Tokenizer(models.WordPiece(vocab=vocab,unk_token='[UNK]'))
    backend.normalizer = normalizers.BertNormalizer(lowercase=True)
    backend.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    backend.post_processor = processors.TemplateProcessing(single='[CLS] $A [SEP]',special_tokens=[('[CLS]',2),('[SEP]',3)])
    tokenizer = transformers.BertTokenizerFast(tokenizer_object=backend)
    calls = []
    def train_tiny(records,manifest,cfg,model_name,run,resume,evaluate_test):
        assert resume is None and evaluate_test is False and cfg['smoke'] is False
        calls.append((cfg['backbone'],cfg['seed']))
        torch.manual_seed(cfg['seed'])
        encoder = transformers.BertModel(transformers.BertConfig(vocab_size=len(vocab),hidden_size=8,
                  num_hidden_layers=1,num_attention_heads=2,intermediate_size=16,max_position_embeddings=128))
        model = ns['Regressor'](cfg['backbone'],2,variant=model_name,encoder=encoder)
        subsets = {s:[r for r in records if r['context_id'] in set(manifest['partitions'][s])] for s in ('train','dev')}
        datasets = {s:ns['EncodedDataset'](rows,tokenizer,cfg,model_name) for s,rows in subsets.items()}
        batch = {k:torch.stack([item[k] for item in datasets['train']]) for k in datasets['train'][0]}
        optimizer = torch.optim.AdamW(model.parameters(),lr=cfg['lr'])
        for _ in range(cfg['epochs']):
            model.train();optimizer.zero_grad()
            loss = ns['masked_mse'](model(**batch),batch['labels']);loss.backward();optimizer.step()
        torch.save(dict(model=model.state_dict(),epoch=7),run/'best.pt')
        torch.save(dict(fixture='optimizer only, not a resumable research run'),run/'resume.pt')
        tokenizer.save_pretrained(run/'tokenizer')
        model.encoder.config.save_pretrained(run/'encoder_config')
        meta = dict(task='nn',model=model_name,seed=cfg['seed'],config=cfg,output_order=['ModAvg','HeadAvg'],best_epoch=7,
                    actual_split_ids={s:[r['context_id'] for r in rows] for s,rows in subsets.items()},fixture='tiny random BERT for every queue identity, not pretrained backbone validation')
        for name,value in [('config.json',cfg),('run_metadata.json',meta),('split_manifest.json',manifest)]:ns['dump'](run/name,value)
        predictions = ns['predict'](model,datasets['dev'],cfg['batch_size'],torch.device('cpu'))
        frame = ns['prediction_frame'](subsets['dev'],predictions,model_name,cfg['seed'],'dev',datasets['dev'].logs)
        ns['export_bundle'](run/'dev',frame,meta,manifest)
        return model,tokenizer,meta
    previous_threads = torch.get_num_threads();torch.set_num_threads(1)
    try:
        result = grid.execute_grid(config,'nn',variant,records,manifest,{'fixture':'synthetic'},tmp_path,train_tiny,ns['read_bundle'],min_free_bytes=0)
        assert len(calls)==9 and len(result)==9 and len(list(tmp_path.glob('*.zip')))==9
        assert not list((tmp_path/'.week7_scratch').iterdir())
        assert json.loads((tmp_path/f'NN_{variant}_QUEUE_STATUS.json').read_text())['status']=='COMPLETE'
        first = tmp_path/result[0]['file'];restored = tmp_path/'restored';restored.mkdir()
        with zipfile.ZipFile(first) as archive:
            assert archive.testzip() is None and 'resume.pt' not in archive.namelist()
            assert 'dev/results_bundle.zip' in archive.namelist()
            # Controlled, verified fixture archive with no unsafe members.
            archive.extractall(restored)
        replay,_ = ns['predict_checkpoint'](restored,[r for r in records if r['context_id'] in set(manifest['partitions']['dev'])])
        _,_,reference = ns['read_bundle'](restored/'dev/results_bundle.zip')
        np.testing.assert_allclose(replay[['pred_ModAvg','pred_HeadAvg']],reference[['pred_ModAvg','pred_HeadAvg']],atol=1e-5)
        def forbidden(*a,**kw): raise AssertionError('already verified ZIPs must skip training')
        assert len(grid.execute_grid(config,'nn',variant,records,manifest,{},tmp_path,forbidden,ns['read_bundle'],min_free_bytes=0))==9
        assert len(calls)==9
        with first.open('r+b') as stream:
            stream.seek(80);b=stream.read(1);stream.seek(80);stream.write(bytes([b[0]^1]))
        with pytest.raises((ValueError,zipfile.BadZipFile,UnicodeDecodeError)):
            grid.execute_grid(config,'nn',variant,records,manifest,{},tmp_path,forbidden,ns['read_bundle'],min_free_bytes=0)
        assert len(list(tmp_path.glob('*.zip')))==9
    finally:
        torch.set_num_threads(previous_threads)
