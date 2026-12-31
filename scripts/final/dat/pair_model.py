"""Hệ dat-final: model đọc cặp (cụm từ, câu), học chung NN và PV, chạy theo 5 fold; và phần dự đoán, ghi file nộp.

Tệp này được ghép sau `src/compartment/data.py` khi sinh notebook (xem build_notebooks.py), nên dùng thẳng
`SCHEMAS`, `load_records`, `duplicates`, `digest`, `dump` của repo. Thành viên LLM nằm ở `llm_model.py`.
"""
import gc
import json
import math
import os
import random
import re
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer, BertModel, BertTokenizerFast

OUT = {'nn': [0, 1], 'pv': [2]}
CONFIGS = {
    'debL_en': dict(backbone='microsoft/deberta-v3-large', ds=['en-nn', 'en-pv'], lr=1.5e-5, epochs=5),
    'debB_en': dict(backbone='microsoft/deberta-v3-base', ds=['en-nn', 'en-pv'], lr=2e-5, epochs=5),
    'xlmrL_all': dict(backbone='FacebookAI/xlm-roberta-large', ds=['en-nn', 'en-pv', 'de-nn', 'de-pv'], lr=1e-5, epochs=5),
    'gbertL_de': dict(backbone='deepset/gbert-large', ds=['de-nn', 'de-pv'], lr=1.5e-5, epochs=5),
}
COMMON = dict(bs=8, accum=2, max_len=192, head_lr=1e-4, wd=.01, warmup=.1)


def old_bert(name): return 'gbert' in Path(name).name  # config.json của kho này thiếu model_type nên Auto* không nhận ra


def german_spans(r):
    text, a, b = r['context'], r['part1'], r['part2']
    if r['task'] == 'nn':
        w = r['target']; m = re.search(re.escape(w[:max(4, len(w)-2)]) + r'\w*', text, re.I)
        return [[m.start(), m.end()]]*2 if m else None
    stem = re.escape(re.sub(r'e?n$', '', a))
    m = re.search(rf'(?<!\w){re.escape(b)}(?:ge|zu)?{stem}\w*', text, re.I)
    if m: return [[m.start(), m.end()]]*2
    verb = re.search(rf'(?<!\w)(?:ge)?{stem}\w*', text, re.I)
    if verb:
        part = [m for m in re.finditer(rf'(?<!\w){re.escape(b)}(?!\w)', text, re.I) if m.start() >= verb.end()]
        if part: return [[verb.start(), verb.end()], [part[0].start(), part[0].end()]]
    return None


def encode_pair(r, tok, max_len):
    a, ctx = f"{r['part1']} {r['part2']}", r['context']; n1 = len(r['part1'])
    spans = r['spans'] if r['lang'] == 'en' else german_spans(r)
    enc = tok(a, ctx, return_offsets_mapping=True, truncation=False); cropped = False
    if len(enc['input_ids']) > max_len:  # giữ cửa sổ quanh cụm từ
        cropped = True; keep = int(len(ctx)*.85*max_len/len(enc['input_ids'])); mid = (spans[0][0]+spans[1][1])//2 if spans else 0
        lo = max(0, min(mid-keep//2, len(ctx)-keep)); ctx = ctx[lo:lo+keep]
        if spans:
            spans = [[s-lo, e-lo] for s, e in spans]
            if any(s < 0 or e > len(ctx) for s, e in spans): spans = None
        enc = tok(a, ctx, return_offsets_mapping=True, truncation='only_second', max_length=max_len)
    seq = enc.sequence_ids(0) if hasattr(enc, 'sequence_ids') else enc.encodings[0].sequence_ids
    mask = lambda sid, sp: [int(q == sid and e > s and s < sp[1] and e > sp[0]) for q, (s, e) in zip(seq, enc['offset_mapping'])]
    A = [mask(0, [0, n1]), mask(0, [n1+1, len(a)])]; B = [mask(1, sp) for sp in spans] if spans else A
    B = [b if any(b) else x for b, x in zip(B, A)]
    if not all(any(m) for m in A+B): raise ValueError('Không có token cho thành phần: '+r['context_id'])
    return dict(ids=enc['input_ids'], types=enc.get('token_type_ids'), masks=A+B, located=spans is not None, cropped=cropped)


class PairRegressor(nn.Module):
    def __init__(self, backbone, encoder=None):
        super().__init__()
        self.encoder = (encoder if encoder is not None else (BertModel if old_bert(backbone) else AutoModel).from_pretrained(backbone)).float()
        self.head = nn.Sequential(nn.Dropout(.1), nn.Linear(self.encoder.config.hidden_size*5, 3))
    def forward(self, input_ids, attention_mask, masks, token_type_ids=None):
        extra = {} if token_type_ids is None else dict(token_type_ids=token_type_ids)
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask, **extra).last_hidden_state.float(); m = masks.float()
        pooled = torch.einsum('bkl,bld->bkd', m, h)/m.sum(-1, keepdim=True)
        return self.head(torch.cat([h[:, 0], pooled.flatten(1)], -1).to(self.head[1].weight.dtype))


def collate(items, pad, device, use_types):
    n = max(len(i['ids']) for i in items); f = lambda v, p: v+[p]*(n-len(v)); T = lambda x: torch.tensor(x, device=device)
    b = dict(input_ids=T([f(i['ids'], pad) for i in items]), attention_mask=T([f([1]*len(i['ids']), 0) for i in items]), masks=T([[f(m, 0) for m in i['masks']] for i in items]))
    if use_types: b['token_type_ids'] = T([f(i['types'], 0) for i in items])
    return b


def load_all(root, names):
    data = {}
    for name in names:
        lang, task = name.split('-'); hits = sorted(Path(root).rglob(f'{name}-train.tsv'))
        if len({digest(h) for h in hits}) != 1: raise ValueError(f'{name}: cần đúng 1 bản dữ liệu, thấy {hits}')
        data[name] = load_records(hits[0], task)
        for r in data[name]: r.update(lang=lang, ds=name)
    return data


def predict_pair(model, enc, bs, pad, device, use_types, amp):
    model.eval(); order = sorted(range(len(enc)), key=lambda i: len(enc[i]['ids'])); out = np.zeros((len(enc), 3))
    with torch.no_grad():
        for i in range(0, len(order), bs*4):
            idx = order[i:i+bs*4]
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp): p = model(**collate([enc[j] for j in idx], pad, device, use_types))
            out[idx] = p.float().cpu().numpy()
    if not np.isfinite(out).all(): raise FloatingPointError('Dự đoán không hữu hạn')
    return out


def run_job(root, out_dir, name, seed, fold, folds_path, smoke=False, override=None):
    c = {**COMMON, **CONFIGS[name], **(override or {})}; t0 = time.time(); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); amp = device.type == 'cuda'
    where = json.loads(Path(folds_path).read_text(encoding='utf-8')); data = load_all(root, c['ds'])
    rows = [r for d in c['ds'] for r in data[d]]; test = [r for r in rows if where[r['ds']][r['target']] == fold]; train = [r for r in rows if where[r['ds']][r['target']] != fold]
    assert not {(r['ds'], r['target']) for r in train} & {(r['ds'], r['target']) for r in test}
    if smoke: train, test = train[::max(1, len(train)//48)], test[::max(1, len(test)//24)]; c['epochs'] = 1
    tok = BertTokenizerFast.from_pretrained(c['backbone']) if old_bert(c['backbone']) else AutoTokenizer.from_pretrained(c['backbone'], use_fast=True); pad = tok.pad_token_id
    # Chuẩn hóa nhãn theo từng bộ, chỉ từ train.
    stat = {(d, j): (np.mean(v), np.std(v)) for d in c['ds'] for j, o in enumerate(OUT[d[3:]]) for v in [[r['labels'][j] for r in train if r['ds'] == d]]}
    def target_row(r):
        y = [float('nan')]*3
        for j, o in enumerate(OUT[r['task']]): y[o] = (r['labels'][j]-stat[r['ds'], j][0])/stat[r['ds'], j][1]
        return y
    etr = [encode_pair(r, tok, c['max_len']) for r in train]; ete = [encode_pair(r, tok, c['max_len']) for r in test]; Y = torch.tensor([target_row(r) for r in train], device=device)
    model = PairRegressor(c['backbone']).to(device); types = getattr(model.encoder.config, 'type_vocab_size', 0) > 1 and etr[0]['types'] is not None
    opt = torch.optim.AdamW([dict(params=model.encoder.parameters(), lr=c['lr']), dict(params=model.head.parameters(), lr=c['head_lr'])], weight_decay=c['wd'])
    per = math.ceil(math.ceil(len(train)/c['bs'])/c['accum']); total = per*c['epochs']; warm = max(1, int(total*c['warmup']))
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s+1)/warm, max(0., (total-s)/max(1, total-warm)))); scaler = torch.amp.GradScaler('cuda', enabled=amp)
    print('READY', name, 'seed', seed, 'fold', fold, dict(train=len(train), test=len(test), located=round(np.mean([e['located'] for e in etr+ete]), 3), cropped=sum(e['cropped'] for e in etr+ete), sec=round(time.time()-t0)), flush=True)
    rng = random.Random(seed*100+fold); preds = []
    for ep in range(c['epochs']):
        model.train(); idx = list(range(len(train))); rng.shuffle(idx); size = c['bs']*50; batches = []
        for i in range(0, len(idx), size):  # gom câu dài gần nhau để đỡ đệm
            chunk = sorted(idx[i:i+size], key=lambda j: len(etr[j]['ids'])); batches += [chunk[k:k+c['bs']] for k in range(0, len(chunk), c['bs'])]
        rng.shuffle(batches); losses = []
        for i, b in enumerate(batches):
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp): p = model(**collate([etr[j] for j in b], pad, device, types))
            y = Y[b]; ok = torch.isfinite(y); loss = ((p.float()[ok]-y[ok])**2).mean(); losses.append(loss.item())
            scaler.scale(loss/c['accum']).backward()
            if (i+1) % c['accum'] == 0 or i+1 == len(batches):
                scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 1.); scaler.step(opt); scaler.update(); sch.step(); opt.zero_grad(set_to_none=True)
        preds.append(predict_pair(model, ete, c['bs'], pad, device, types, amp)); print('EPOCH', ep+1, 'loss', round(float(np.mean(losses)), 4), 'sec', round(time.time()-t0), flush=True)
    out = []
    for i, r in enumerate(test):
        for j, o in enumerate(OUT[r['task']]):
            mu, sd = stat[r['ds'], j]; out.append(dict(ds=r['ds'], context_id=r['context_id'], target=r['target'], fold=fold, output=SCHEMAS[r['task']]['labels'][j], gold=r['labels'][j], located=ete[i]['located'],
                                                    **{f'pred_e{e+1}': float(p[i, o]*sd+mu) for e, p in enumerate(preds)}))
    out_dir = Path(out_dir); tag = f'{name}_seed{seed}_fold{fold}'; pd.DataFrame(out).to_csv(out_dir/f'oof_{tag}.tsv', sep='\t', index=False)
    keep = out_dir/'models'/tag; keep.mkdir(parents=True, exist_ok=True); torch.save({k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()}, keep/'model_fp16.pt')
    tok.save_pretrained(keep/'tokenizer'); model.encoder.config.save_pretrained(keep/'encoder_config'); dump(keep/'train_config.json', dict(c, name=name, seed=seed, fold=fold, smoke=smoke, stat={f'{d}|{j}': [float(m), float(s)] for (d, j), (m, s) in stat.items()}))
    print('JOB_DONE', tag, 'sec', round(time.time()-t0), 'GB', round(torch.cuda.max_memory_allocated()/1e9, 1) if amp else 0, flush=True)


def summarize(out_dir, names, seed):
    res = []
    for name in names:
        fs = sorted(Path(out_dir).glob(f'oof_{name}_seed{seed}_fold*.tsv'))
        if not fs: continue
        d = pd.concat([pd.read_csv(f, sep='\t', dtype={'context_id': str}) for f in fs])
        for (ds, o), g in d.groupby(['ds', 'output'], sort=False):
            for col in [x for x in g if x.startswith('pred_e')]:
                s = g.groupby('target').agg(a=('gold', lambda v: v.std(ddof=0)), b=(col, lambda v: v.std(ddof=0)))
                res.append(dict(config=name, seed=seed, ds=ds, output=o, epoch=int(col[6:]), n=len(g), spearman=g['gold'].corr(g[col], method='spearman'), rmse=float(np.sqrt(((g['gold']-g[col])**2).mean())), ctxvar=s['a'].corr(s['b'], method='spearman')))
    return pd.DataFrame(res)


# ---------- fold ----------

def make_minifolds(records, dup, seed=42, parts=10):
    """Chia target thành 10 phần, phân tầng theo điểm trung bình; câu trùng hoàn toàn ở cùng một phần."""
    targets = sorted({r['target'] for r in records}); parent = {t: t for t in targets}
    def root(t):
        while parent[t] != t: t = parent[t]
        return t
    byid = {r['context_id']: r for r in records}
    for a, b in dup['exact']:
        x, y = root(byid[a]['target']), root(byid[b]['target'])
        parent[max(x, y)] = min(x, y)
    groups, labels = defaultdict(list), defaultdict(list)
    for t in targets: groups[root(t)].append(t)
    for r in records: labels[r['target']] += [v for v in r['labels'] if v is not None]
    ordered = sorted(groups.values(), key=lambda g: (np.mean([np.mean(labels[t]) for t in g]), g))
    rng = random.Random(seed); assigned = {}; counts = [0]*parts
    for i in range(0, len(ordered), parts):
        block = ordered[i:i+parts]; rng.shuffle(block)
        free = sorted(range(parts), key=lambda k: (counts[k], rng.random()))
        for g, k in zip(block, free):
            counts[k] += len(g)
            for t in g: assigned[t] = k
    return assigned


def make_folds(records):
    """5 fold theo expression (ghép đôi 10 phần). Trùng fold đã dùng để chấm hệ cũ."""
    return {t: k//2 for t, k in make_minifolds(records, duplicates(records)).items()}


# ---------- dự đoán ----------

def find_models(root, smoke_ok=False):
    found = {}
    for f in sorted(Path(root).rglob('train_config.json')):
        c = json.loads(f.read_text(encoding='utf-8')); key = (c['name'], c['seed'], c['fold'])
        if c['smoke'] and not smoke_ok: continue
        if key in found: raise ValueError(f'Trùng model {key}: {f.parent} và {found[key][0]}')
        found[key] = (f.parent, c)
    if not found: raise FileNotFoundError(f'Không thấy model nào trong {root}')
    return found


def load_model(folder, cfg, device):
    folder = Path(folder); enc_cfg = AutoConfig.from_pretrained(folder/'encoder_config'); model = PairRegressor(cfg['backbone'], AutoModel.from_config(enc_cfg))
    model.load_state_dict(torch.load(folder/'model_fp16.pt', map_location='cpu', weights_only=True)); model.float().to(device).eval()
    tok = AutoTokenizer.from_pretrained(folder/'tokenizer', use_fast=True); return model, tok


def predict_with(folder, cfg, data, device):
    """data: {ds: records}. Trả {ds: mảng [câu, output]} theo thang nhãn gốc."""
    model, tok = load_model(folder, cfg, device); amp = device.type == 'cuda'; res = {}
    for ds, rows in data.items():
        enc = [encode_pair(r, tok, cfg['max_len']) for r in rows]; types = getattr(model.encoder.config, 'type_vocab_size', 0) > 1 and enc[0]['types'] is not None
        z = predict_pair(model, enc, cfg['bs'], tok.pad_token_id, device, types, amp)
        res[ds] = np.stack([z[:, o]*cfg['stat'][f'{ds}|{j}'][1]+cfg['stat'][f'{ds}|{j}'][0] for j, o in enumerate(OUT[ds[3:]])], 1)
    del model; gc.collect(); torch.cuda.empty_cache() if amp else None
    return res


def parity(models, root, oof_root, device, n=3, tol=.05, mean_tol=.01):
    """Dự đoán lại đúng phần fold đã giữ ra và so với file OOF lúc huấn luyện. Model lưu ở fp16 nên lệch một chút do làm tròn là bình thường."""
    names = sorted({d for _, c in models.values() for d in c['ds']}); full = load_all(root, names); report = []
    for key in sorted(models)[:n]:
        folder, cfg = models[key]; f = next(Path(oof_root).rglob('oof_%s_seed%s_fold%s.tsv' % key)); d = pd.read_csv(f, sep='\t', dtype={'context_id': str}); gap = []
        rows = {ds: [r for r in full[ds] if r['context_id'] in set(d[d.ds == ds].context_id)] for ds in d.ds.unique()}; out = predict_with(folder, cfg, rows, device)
        for ds, p in out.items():
            for j, o in enumerate(SCHEMAS[ds[3:]]['labels']):
                s = d[(d.ds == ds) & (d.output == o)].set_index('context_id'); col = f"pred_e{cfg['epochs']}"
                gap.append(np.abs(p[:, j]-s.loc[[r['context_id'] for r in rows[ds]], col].to_numpy()))
        gap = np.concatenate(gap); report.append((key, float(gap.max()))); print('PARITY', key, len(gap), 'điểm: lệch lớn nhất', round(float(gap.max()), 5), 'trung bình', round(float(gap.mean()), 5), flush=True)
        if gap.max() > tol or gap.mean() > mean_tol: raise ValueError(f'Model {key} không tái lập được dự đoán lúc huấn luyện')
    return report


def write_zip(path, results):
    """results: {ds: (rows, preds)}; tên file [ngôn ngữ]-[task]-pred.tsv, không header."""
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as z:
        for ds, (rows, p) in results.items():
            assert re.fullmatch(r'(en|de)-(nn|pv)', ds) and p.shape == (len(rows), len(OUT[ds[3:]])) and np.isfinite(p).all() and len({r['context_id'] for r in rows}) == len(rows)
            z.writestr(f'{ds}-pred.tsv', ''.join('\t'.join([r['context_id'], *(f'{v:.6f}' for v in v_)])+'\n' for r, v_ in zip(rows, np.clip(p, 0, 5))))
    with zipfile.ZipFile(path) as z:
        for ds, (rows, p) in results.items():
            lines = z.read(f'{ds}-pred.tsv').decode('utf-8').splitlines(); assert [l.split('\t')[0] for l in lines] == [r['context_id'] for r in rows] and all(len(l.split('\t')) == 1+p.shape[1] for l in lines)
        assert z.testzip() is None and len(z.namelist()) == len(results)
    print('ĐÃ GHI', path, {ds: len(r) for ds, (r, _) in results.items()}, flush=True)


def check_models(models, runs, folds=5):
    """Phải có đủ mọi lượt (config, seed) trong `runs`, mỗi lượt đủ fold; thiếu thì trung bình lệch mà không ai biết."""
    seen = defaultdict(set)
    for name, seed, fold in models: seen[name, seed].add(fold)
    for k in runs:
        if k not in seen: raise ValueError(f'Thiếu model {k}: chưa Add Input đủ notebook huấn luyện')
        if seen[k] != set(range(folds)): raise ValueError(f'{k}: chỉ có fold {sorted(seen[k])}')


def read_tests(test_files):
    """{ds: đường dẫn} -> {ds: records}. File còn cột nhãn thì không phải file test: dừng."""
    data = {}
    for ds, path in test_files.items():
        with open(path, encoding='utf-8-sig') as f: header = f.readline().rstrip('\r\n').split('\t')
        gold = sorted({*SCHEMAS[ds[3:]]['labels'], *SCHEMAS[ds[3:]]['std']} & set(header))
        if gold: raise ValueError(f'{ds}: file có cột nhãn {gold}, không phải file test')
        data[ds] = load_records(path, ds[3:], labeled=False)
        for r in data[ds]: r.update(lang=ds[:2], ds=ds)
    return data


def predict_all(test_files, models, use, runs, out_path, device, llm=None, folds=5):
    """Trung bình mọi fold và seed trong từng thành viên, rồi trung bình theo trọng số giữa các thành viên.

    test_files {ds: đường dẫn}; use {ds: {thành viên: trọng số}}; runs [(config, seed)] là các lượt đã chốt, model ngoài danh sách bị bỏ qua.
    Thành viên 'llm' tính bằng hàm llm({ds: câu}) -> {ds: dự đoán}; các tên khác là model cặp.
    """
    data = read_tests(test_files); names = {m for ds in data for m in use[ds]}; runs = {tuple(k) for k in runs if k[0] in names}
    check_models(models, sorted(runs), folds); models = {k: v for k, v in models.items() if k[:2] in runs}
    acc = {ds: {m: [] for m in use[ds]} for ds in data}
    for key, (folder, cfg) in sorted(models.items()):
        todo = {ds: rows for ds, rows in data.items() if key[0] in use[ds]}
        for ds, p in predict_with(folder, cfg, todo, device).items(): acc[ds][key[0]].append(p)
        print('PREDICTED', key, list(todo), flush=True)
    if 'llm' in names:
        for ds, p in llm({ds: rows for ds, rows in data.items() if 'llm' in use[ds]}).items(): acc[ds]['llm'].append(p)
        print('PREDICTED llm', flush=True)
    results = {}
    for ds, by in acc.items():
        empty = [m for m, v in by.items() if not v]
        if empty: raise ValueError(f'{ds}: thiếu dự đoán của {empty}')
        print('ENSEMBLE', ds, {m: dict(ban=len(v), trong_so=use[ds][m]) for m, v in by.items()}, flush=True)
        results[ds] = (data[ds], np.average([np.mean(v, 0) for v in by.values()], axis=0, weights=[use[ds][m] for m in by]))
    write_zip(out_path, results); return results


if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'job':
    run_job(**json.loads(sys.argv[2]))
