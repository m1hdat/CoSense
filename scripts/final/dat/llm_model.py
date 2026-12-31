"""Thành viên LLM của hệ dat-final: LLM mở, đóng băng, chỉ học một ridge trên hidden state.

Ghép sau `pair_model.py` khi sinh notebook (xem build_notebooks.py). LLM được hỏi "đóng góp bao nhiêu, 0 đến 5"; lấy hidden
state ở token cuối của câu hỏi, tại bốn độ sâu. Mỗi câu có hai câu hỏi: 'ctx' kèm câu, 'type' chỉ có cụm từ. Đặc trưng của mọi
LLM vào chung một ridge cho mỗi output, học cùng lúc tiếng Anh và tiếng Đức. Mỗi LLM góp bao nhiêu do CV trên train chọn.
"""
import pickle
import subprocess
import tempfile

from transformers import AutoModelForCausalLM

LLMS = {  # size: tỷ tham số
    'qwen3-8b': dict(repo='Qwen/Qwen3-8B', revision='b968826d9c46dd6066d109eabc6255188de91218', size=8.2, bs=32),
    'nemo-12b': dict(repo='mistralai/Mistral-Nemo-Instruct-2407', revision='04d8a90549d23fc6bd7f642064003592df51e9b3', size=12.2, bs=16),
    # Mẫu hội thoại của model này tự chèn ngày hôm nay nếu không có câu hệ thống, nên phải đặt câu cố định.
    'small-24b': dict(repo='mistralai/Mistral-Small-24B-Instruct-2501', revision='8f4e4ef338fcc155464a42e15580e27a3bc91dd9', size=23.6, bs=16, split=True, system='Answer with one number from 0 to 5.'),
    # Bản 4-bit làm sẵn, vì bản gốc 62 GB không vừa đĩa Kaggle. Hidden state của Gemma vượt tầm fp16 nên phải cộng dồn ở fp32.
    'gemma4-31b': dict(repo='unsloth/gemma-4-31B-it-unsloth-bnb-4bit', revision='8e256fc6d63003fc0ca8c91b976e6dcc38433385', size=31.3, bs=16, split=True, quantized=True, wide=True, scale=64.),
}
DEPTH = (.45, .6, .75, .9)
ALPHAS = (.003, .01, .03, .1, .3, 1.)
SHARES = {'llm': ((1, 1), (3, 1), (1, 0)), 'llm-ctx': ((1, 0),), 'llm-type': ((0, 1),)}  # tỉ lệ câu hỏi có câu : câu hỏi chỉ có cụm từ


def questions(r, ctx):
    """Mỗi output một câu hỏi, bằng ngôn ngữ của dữ liệu."""
    a, b, w, s = r['part1'], r['part2'], r['target'], r['context']
    if r['lang'] == 'en':
        sent, here = (f'Sentence: {s}\n', 'as it is used in this sentence') if ctx else ('', 'in its usual use')
        if r['task'] == 'nn':
            return [f'{sent}Noun compound: "{w}"\n\nHow much does the literal meaning of the word "{x}" contribute to the meaning of "{w}" {here}? Rate it from 0 (not at all) to 5 (completely). Answer with one number only.' for x in (a, b)]
        return [f'{sent}Particle verb: "{w}" (verb "{a}", particle "{b}")\n\nHow well can the meaning of "{w}" {here} be understood from the literal meanings of "{a}" and "{b}"? Rate it from 0 (not at all, idiomatic) to 5 (completely, literal). Answer with one number only.']
    sent, here = (f'Satz: {s}\n', 'in diesem Satz') if ctx else ('', 'im üblichen Gebrauch')
    if r['task'] == 'nn':
        return [f'{sent}Nominalkompositum: "{w}" (aus "{a}" und "{b}")\n\nWie stark trägt die wörtliche Bedeutung von "{x}" zur Bedeutung von "{w}" {here} bei? Bewerte von 0 (gar nicht) bis 5 (vollständig). Antworte nur mit einer Zahl.' for x in (a, b)]
    return [f'{sent}Partikelverb: "{w}" (Verb "{a}", Partikel "{b}")\n\nWie gut lässt sich die Bedeutung von "{w}" {here} aus den wörtlichen Bedeutungen von "{a}" und "{b}" verstehen? Bewerte von 0 (gar nicht, idiomatisch) bis 5 (vollständig, wörtlich). Antworte nur mit einer Zahl.']


def chat(tok, q, system=None):
    turns = ([dict(role='system', content=system)] if system else [])+[dict(role='user', content=q)]
    return tok.apply_chat_template(turns, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def llm_layers(model):
    return getattr(model.model, 'language_model', model.model).layers


def load_llm(name, device, path=None):
    c = LLMS[name]; repo, revision, kw = path or c['repo'], None if path else c['revision'], {}
    if device.type == 'cuda':
        from transformers import BitsAndBytesConfig
        kw = dict(dtype=torch.float16, device_map='auto' if c.get('split') else {'': 0})
        if c.get('split'): kw['max_memory'] = {0: '12GiB', 1: '12GiB'}
        if c.get('quantized'): kw['config'] = AutoConfig.from_pretrained(repo, revision=revision); kw['config'].quantization_config['bnb_4bit_compute_dtype'] = 'float16'
        else: kw['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(repo, revision=revision, **kw).eval()
    if c.get('wide'):  # lớp tuyến tính 4-bit tự đổi sang fp16 khi nhân, còn lại giữ fp32
        llm_layers(model)[0].register_forward_pre_hook(lambda m, a, k: ((a[0].float(), *a[1:]), k), with_kwargs=True)
        model.lm_head.register_forward_pre_hook(lambda m, a: (a[0].to(m.weight.dtype),))
    fix = dict(fix_mistral_regex=True) if 'mistral' in type(model.config).__name__.lower() else {}
    tok = AutoTokenizer.from_pretrained(repo, revision=revision, **fix); tok.padding_side = 'left'
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    return model, tok


def extract(model, tok, texts, bs, device, scale=1.):
    """Trả (hidden/scale [n, lớp, d] float16, kỳ vọng điểm [n]) ở token cuối của từng câu hỏi."""
    digits = [tok.encode(str(k), add_special_tokens=False) for k in range(6)]
    assert all(len(d) == 1 for d in digits) and len({d[0] for d in digits}) == 6, digits
    digits = torch.tensor([d[0] for d in digits], device=device); blocks = llm_layers(model)
    pick = sorted({min(len(blocks)-1, int(len(blocks)*x)) for x in DEPTH}); got = {}
    hooks = [blocks[i].register_forward_hook(lambda m, a, o, i=i: got.__setitem__(i, (o[0] if isinstance(o, tuple) else o)[:, -1].float().to(device))) for i in pick]
    ids = [tok(t, add_special_tokens=False)['input_ids'] for t in texts]; order = sorted(range(len(ids)), key=lambda i: -len(ids[i]))
    H, E, mass, t0, shown = None, np.zeros(len(ids)), np.zeros(len(ids)), time.time(), 0
    try:
        with torch.no_grad():
            for i in range(0, len(order), bs):
                idx = order[i:i+bs]; n = max(len(ids[j]) for j in idx); pad = tok.pad_token_id
                x = torch.tensor([[pad]*(n-len(ids[j]))+ids[j] for j in idx], device=device); m = torch.tensor([[0]*(n-len(ids[j]))+[1]*len(ids[j]) for j in idx], device=device)
                p = torch.softmax(model(input_ids=x, attention_mask=m, logits_to_keep=1, use_cache=False).logits[:, -1].float().to(device), -1)[:, digits]
                E[idx] = ((p*torch.arange(6, device=device)).sum(-1)/p.sum(-1)).cpu().numpy(); mass[idx] = p.sum(-1).cpu().numpy()
                h = torch.stack([got[k] for k in pick], 1)
                if H is None: H = np.zeros((len(ids), *h.shape[1:]), dtype=np.float16)
                H[idx] = (h/scale).half().cpu().numpy()
                if time.time()-t0 > 120*(shown+1): shown += 1; print('EXTRACT', i+len(idx), '/', len(ids), 'sec', round(time.time()-t0), flush=True)
    finally:
        for k in hooks: k.remove()
    if not (np.isfinite(H).all() and np.isfinite(E).all()): raise FloatingPointError('Đặc trưng LLM không hữu hạn')
    print('EXTRACT_DONE', len(ids), 'lớp', pick, 'xác suất dồn vào chữ số', round(float(mass.mean()), 3), 'sec', round(time.time()-t0), flush=True)
    return H, E


def llm_features(name, data, device, path=None):
    """{ds: records} -> {ds: dict(ctx, type [n, output, lớp, d]; zero, zero_type [n, output])}, dòng theo thứ tự records."""
    c = LLMS[name]; model, tok = load_llm(name, device, path); size = c.get('scale', 1.)
    ask = lambda q: chat(tok, q, c.get('system')); res = {}
    for ds, rows in data.items():
        k = len(OUT[ds[3:]]); first = {}
        for i, r in enumerate(rows): first.setdefault(r['target'], i)
        types = list(first); at = {t: i for i, t in enumerate(types)}; where = np.array([at[r['target']] for r in rows])
        H, E = extract(model, tok, [ask(q) for r in rows for q in questions(r, True)], c['bs'], device, size)
        T, Z = extract(model, tok, [ask(q) for t in types for q in questions(rows[first[t]], False)], c['bs'], device, size)
        res[ds] = dict(ctx=H.reshape(len(rows), k, *H.shape[1:]), zero=E.reshape(len(rows), k), type=T.reshape(len(types), k, *T.shape[1:])[where], zero_type=Z.reshape(len(types), k)[where])
        print('FEATURES', name, ds, res[ds]['ctx'].shape, flush=True)
    del model; gc.collect(); torch.cuda.empty_cache() if device.type == 'cuda' else None
    return res


def llm_features_apart(name, data, device, path=None, script=None):
    """Như `llm_features`, nhưng LLM chạy trong tiến trình riêng và tải về thư mục tạm riêng, xong thì xóa cả thư mục.

    Bốn LLM tải về hơn 100 GB, vượt đĩa tạm của Kaggle, nên phải xóa từng model. Không xóa trong cache chung của Hugging Face:
    bản mới để file thật ở kho `blobs` dùng chung, xóa thư mục của model chỉ mất đường dẫn mà không trả lại đĩa.
    """
    with tempfile.TemporaryDirectory() as tmp:
        tmp, tail = Path(tmp), []; (tmp/'rows.pkl').write_bytes(pickle.dumps(data)); env = dict(os.environ, HF_HUB_CACHE=str(tmp/'hub'), HF_XET_CACHE=str(tmp/'xet'), PYTHONUTF8='1', TOKENIZERS_PARALLELISM='false')
        job = [sys.executable, '-u', str(script or __file__), 'features', json.dumps(dict(name=name, folder=str(tmp), device=device.type, path=path and str(path)))]
        with subprocess.Popen(job, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace', env=env) as p:
            for line in p.stdout:
                tail = [*tail, line][-60:]
                if line.startswith(('EXTRACT', 'FEATURES')): print(line.rstrip(), flush=True)
        if p.returncode: raise RuntimeError(f'LLM {name} dừng với mã {p.returncode}\n'+''.join(tail)[-6000:])
        used = sum(f.stat().st_size for f in tmp.rglob('*') if f.is_file() and not f.is_symlink()); res = {}
        for ds in data:
            with np.load(tmp/f'{ds}.npz') as z: res[ds] = {k: z[k] for k in z.files}
    print('ĐÃ XÓA', name, round(used/1e9, 1), 'GB tải về', flush=True)
    return res


def run_llm_features(name, folder, device, path=None):
    for ds, f in llm_features(name, pickle.loads((Path(folder)/'rows.pkl').read_bytes()), torch.device(device), path).items(): np.savez(Path(folder)/f'{ds}.npz', **f)


# ---------- ridge ----------

def linear_kernel(blocks, ref, device):
    """Trung bình kernel tuyến tính của các khối đặc trưng, mỗi chiều chuẩn hóa theo các dòng ref (train)."""
    K = 0
    for X in blocks:
        X = torch.tensor(X, dtype=torch.float32, device=device); mu, sd = X[ref].mean(0), X[ref].std(0)+1e-3
        Z = (X-mu)/sd; K = K+(Z@Z.T).double()/X.shape[1]/len(blocks)
    return K


def ridge_solve(K, y, a, b, alphas):
    """Khớp trên các dòng a, dự đoán các dòng b, cho từng alpha."""
    mu = y[a].mean(); Kaa, Kba = K[a][:, a], K[b][:, a]; eye = torch.eye(len(a), dtype=K.dtype, device=K.device)
    return [Kba@torch.cholesky_solve((y[a]-mu)[:, None], torch.linalg.cholesky(Kaa+al*len(a)/100*eye))[:, 0]+mu for al in alphas]


def blend(K, weights):
    return sum(float(w)*k for w, k in zip(weights, K) if w)


def pick_mix(K, mixes, y, rows, fold):
    """Cách trộn kernel và alpha có sai số bình phương nhỏ nhất khi lần lượt bỏ ra từng fold của `rows`."""
    best = (np.inf, None, None)
    for name, weights in mixes.items():
        M, err = blend(K, weights), np.zeros(len(ALPHAS))
        for j in np.unique(fold[rows]):
            a, b = rows[fold[rows] != j], rows[fold[rows] == j]
            for i, p in enumerate(ridge_solve(M, y, a, b, ALPHAS)): err[i] += float(((p-y[b])**2).sum())
        if err.min() < best[0]: best = (err.min(), name, ALPHAS[int(err.argmin())])
    return best[1:]


def label_scale(y, part, rows):
    """Trung bình và độ lệch nhãn của từng bộ dữ liệu, chỉ tính trên các dòng `rows`."""
    return {k: (y[rows][part[rows] == k].mean(), y[rows][part[rows] == k].std()) for k in np.unique(part)}


def ridge_oof(groups, options, y, fold, part, device):
    """{tag: (dự đoán ngoài fold, [(cách trộn, alpha) đã chọn ở từng fold])} cho từng bộ cách trộn trong `options`.

    Nhãn đưa về cùng thang theo từng bộ `part`. Thang nhãn, cách trộn và alpha chỉ lấy từ bốn fold train.
    """
    out = {t: (np.zeros(len(y)), []) for t in options}
    for k in np.unique(fold):
        a, b = np.flatnonzero(fold != k), np.flatnonzero(fold == k); scale = label_scale(y, part, a); mu, sd = np.array([scale[q] for q in part]).T
        z = torch.tensor((y-mu)/sd, dtype=torch.float64, device=device); K = [linear_kernel(g, a, device) for g in groups]
        for t, mixes in options.items():
            name, alpha = pick_mix(K, mixes, z, a, fold); out[t][1].append((name, alpha)); out[t][0][b] = ridge_solve(blend(K, mixes[name]), z, a, b, [alpha])[0].cpu().numpy()*sd[b]+mu[b]
    return out


def ridge_fit_predict(groups, mixes, y, fold, part, new_groups, new_part, device):
    """Dùng lúc thi: cách trộn và alpha chọn bằng CV trên toàn bộ train, rồi khớp lại trên mọi câu train."""
    rows = np.arange(len(y)); new = np.arange(len(y), len(y)+len(new_part)); scale = label_scale(y, part, rows); mu, sd = np.array([scale[q] for q in part]).T
    z = torch.tensor((y-mu)/sd, dtype=torch.float64, device=device); K = [linear_kernel([np.concatenate(x) for x in zip(g, h)], rows, device) for g, h in zip(groups, new_groups)]
    name, alpha = pick_mix(K, mixes, z, rows, fold); mu, sd = np.array([scale[q] for q in new_part]).T
    return ridge_solve(blend(K, mixes[name]), z, rows, new, [alpha])[0].cpu().numpy()*sd+mu, (name, alpha)


# ---------- thành viên 'llm' của hệ: một ridge cho mỗi output, đặc trưng của mọi LLM, học chung tiếng Anh và tiếng Đức ----------

def llm_load(feature_root, names, data):
    """Đặc trưng câu train đã lưu: {llm: {ds: {ctx, type}}}, dòng phải trùng thứ tự file train."""
    F = {}
    for m in names:
        F[m] = {}
        for ds, rows in data.items():
            z = np.load(next(Path(feature_root).rglob(f'feat_{m}_{ds}.npz')))
            if z['ids'].tolist() != [r['context_id'] for r in rows]: raise ValueError(f'{m} {ds}: đặc trưng đã lưu không khớp file train')
            F[m][ds] = {k: z[k] for k in ('ctx', 'type')}
    return F


def llm_groups(F, names, sets, j):
    """Đặc trưng cho output j, mỗi nhóm (LLM, loại câu hỏi) một danh sách các lớp; nối dòng các bộ trong `sets`."""
    return [[np.concatenate([F[m][ds][kind][:, j, l] for ds in sets]) for l in range(F[m][sets[0]][kind].shape[2])] for m in names for kind in ('ctx', 'type')]


def llm_mixes(names, tag='llm'):
    """Các cách trộn để CV tự chọn: {tên: phần của từng nhóm trong llm_groups, tổng 1}. LLM: k model lớn nhất như nhau, hoặc mọi model theo cỡ."""
    size = np.array([LLMS[m]['size'] for m in names]); order = np.argsort(-size); out = {}
    for label, w in [*((f'{k} LLM lớn nhất', np.isin(np.arange(len(names)), order[:k])) for k in range(1, len(names)+1)), ('theo cỡ', size)]:
        for s in SHARES[tag]: v = np.outer(w, s).ravel(); out[f'{label}, câu {s[0]}:{s[1]}'] = v/v.sum()
    return out


def llm_labels(data, sets, j):
    """(nhãn output j, fold, bộ) của mọi câu train trong `sets`, cùng thứ tự với llm_groups."""
    y, fold = [], []
    for ds in sets: where = make_folds(data[ds]); y += [r['labels'][j] for r in data[ds]]; fold += [where[r['target']] for r in data[ds]]
    return np.array(y, dtype=float), np.array(fold), np.repeat(sets, [len(data[ds]) for ds in sets])


def llm_predict(names, feature_root, train, tests, device, probe=16, tol=.15, paths=None):
    """Trả {ds: [câu, output]} cho câu test. `train` phải có cả hai ngôn ngữ.

    Ridge khớp trên đặc trưng train đã lưu, nên đặc trưng trích hôm nay phải cùng hệ với lúc đó: trích lại `probe` câu train
    mỗi bộ và dừng nếu dự đoán từ đặc trưng mới lệch quá `tol` so với đặc trưng đã lưu.
    """
    saved = llm_load(feature_root, names, train); pick = {ds: np.linspace(0, len(train[ds])-1, probe).astype(int) for ds in tests}; fresh = {}
    features = llm_features_apart if device.type == 'cuda' else llm_features
    for m in names:
        F = features(m, {ds: rows+[train[ds][i] for i in pick[ds]] for ds, rows in tests.items()}, device, (paths or {}).get(m))
        fresh[m] = {ds: {k: np.concatenate([F[ds][k], saved[m][ds][k][pick[ds]]]) for k in ('ctx', 'type')} for ds in tests}  # câu test, câu dò mới, câu dò đã lưu
    res = {ds: [] for ds in tests}
    for task in sorted({ds[3:] for ds in tests}):
        sets, new_sets = [ds for ds in sorted(train) if ds[3:] == task], [ds for ds in sorted(tests) if ds[3:] == task]
        for j, o in enumerate(SCHEMAS[task]['labels']):
            y, fold, part = llm_labels(train, sets, j); new_part = np.repeat(new_sets, [len(tests[ds])+2*probe for ds in new_sets])
            p, chosen = ridge_fit_predict(llm_groups(saved, names, sets, j), llm_mixes(names), y, fold, part, llm_groups(fresh, names, new_sets, j), new_part, device)
            for ds in new_sets:
                q, n = p[new_part == ds], len(tests[ds]); gap = np.abs(q[n:n+probe]-q[n+probe:]); res[ds].append(q[:n])
                print('LLM', ds, o, chosen, '| câu train trích lại: lệch lớn nhất', round(float(gap.max()), 4), 'trung bình', round(float(gap.mean()), 4), flush=True)
                if gap.max() > tol: raise ValueError(f'{ds} {o}: đặc trưng LLM trích lại lệch {gap.max():.3f} so với bản đã lưu')
    return {ds: np.stack(v, 1) for ds, v in res.items()}


def run_llm_ridge(root, out_dir, names, feature_root):
    """Dự đoán ngoài fold từ đặc trưng đã lưu, cùng dạng file với model cặp. Chạy được trên CPU nhưng mất vài giờ.

    'llm' là thành viên của hệ. 'llm-ctx' và 'llm-type' học y hệt nhưng chỉ dùng câu hỏi có câu, hoặc chỉ dùng câu hỏi không có câu:
    dùng để đo ngữ cảnh giúp bao nhiêu trong báo cáo.
    """
    t0 = time.time(); device = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); data = load_all(root, ['de-nn', 'de-pv', 'en-nn', 'en-pv']); F = llm_load(feature_root, names, data); frames = {}
    for task in ('nn', 'pv'):
        sets = ['de-'+task, 'en-'+task]; rows = [r for ds in sets for r in data[ds]]
        for j, o in enumerate(SCHEMAS[task]['labels']):
            y, fold, part = llm_labels(data, sets, j)
            for tag, (p, chosen) in ridge_oof(llm_groups(F, names, sets, j), {t: llm_mixes(names, t) for t in SHARES}, y, fold, part, device).items():
                frames.setdefault(tag, []).append(pd.DataFrame(dict(ds=part, context_id=[r['context_id'] for r in rows], target=[r['target'] for r in rows], fold=fold, output=o, gold=y, located=True, pred_e1=p)))
                rho = {ds: round(float(pd.Series(y[part == ds]).corr(pd.Series(p[part == ds]), method='spearman')), 4) for ds in sets}; print('RIDGE', '+'.join(names), tag, o, rho, chosen, 'sec', round(time.time()-t0), flush=True)
    for tag, parts in frames.items():
        for k, g in pd.concat(parts).groupby('fold'): g.to_csv(Path(out_dir)/f'oof_{tag}_seed0_fold{k}.tsv', sep='\t', index=False)
    print('JOB_DONE ridge sec', round(time.time()-t0), flush=True)


# ---------- trích đặc trưng câu train ----------

def llm_smoke_rows(data, where):
    """Ba cụm mỗi fold, ba câu mỗi cụm: đủ để chạy hết luồng."""
    small = {}
    for ds, rows in data.items():
        keep, n = {}, {}
        for r in rows:
            f = where[ds][r['target']]
            if r['target'] in keep or n.get(f, 0) < 3: n[f] = n.get(f, 0)+(r['target'] not in keep); keep.setdefault(r['target'], []).append(r)
        small[ds] = [r for v in keep.values() for r in v[:3]]
    return small


def run_llm_job(root, out_dir, name, folds_path, smoke=False, path=None):
    """Trích đặc trưng mọi câu train bằng một LLM, ghi `feat_<llm>_<ds>.npz` (mã câu và số, không có câu)."""
    t0 = time.time(); device = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); data = load_all(root, ['en-nn', 'en-pv', 'de-nn', 'de-pv'])
    if smoke: data = llm_smoke_rows(data, json.loads(Path(folds_path).read_text(encoding='utf-8')))
    for ds, f in llm_features(name, data, device, path).items(): np.savez(Path(out_dir)/f'feat_{name}_{ds}.npz', ids=np.array([r['context_id'] for r in data[ds]]), **f)
    print('JOB_DONE', name, 'sec', round(time.time()-t0), flush=True)


if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] in ('llm', 'ridge', 'features'):
    {'llm': run_llm_job, 'ridge': run_llm_ridge, 'features': run_llm_features}[sys.argv[1]](**json.loads(sys.argv[2]))
