# ===== Trung bình điểm nhiều seed + so với từng seed trên dev (tuần 7, Khang) =====
# Chạy sau ô chạy 1 seed ở trên. Điền đường dẫn model của 3 seed; để trống thì ô này bỏ qua.
SEED_MODEL_PATHS = {42: r"", 43: r"", 44: r""}   # ZIP/thư mục model từng seed (cùng TASK, cùng backbone)
SEED_PREFIXES = {}                               # {seed: 'prefix/'} nếu ZIP gộp nhiều model
ENSEMBLE_MODEL = 'B2'
DEV_LABELED_PATH = r""                           # tùy chọn: dev CÓ gold; INPUT_PATH khi đó là dev không gold
ENSEMBLE_DIR = Path(f'/kaggle/working/ensemble_{TASK}')


def average_predictions(frames):
    ids = frames[0]['context_id'].astype(str).tolist()
    if any(f['context_id'].astype(str).tolist() != ids for f in frames[1:]):
        raise ValueError('Thứ tự ID khác nhau giữa các seed')
    mean = frames[0].copy()
    for c in [c for c in mean if c.startswith('pred_')]:
        mean[c] = np.mean([f[c].to_numpy(float) for f in frames], axis=0)
    mean['seed'] = 'mean'
    return mean


def with_gold(frame, labeled_tsv, task):
    gold = {r['context_id']: r['labels'] for r in load_records(labeled_tsv, task, labeled=True)}
    frame = frame.copy()
    for j, o in enumerate(SCHEMAS[task]['labels']):
        frame['gold_' + o] = frame['context_id'].map(lambda i: gold[i][j])
    return frame


def run_seed_ensemble(paths, input_tsv, task, out_dir, model='B2', prefixes=None, dev_labeled=None):
    out_dir, frames = Path(out_dir), {}
    for seed, path in paths.items():
        frames[seed], _ = run_unlabeled_prediction(path, (prefixes or {}).get(seed), input_tsv, task,
                                                   out_dir / f'seed{seed}', expected_model=model, expected_seed=seed)
    fb = {s: int(f['fallback_reason'].fillna('').astype(str).str.len().gt(0).sum()) for s, f in frames.items()}
    mean = average_predictions(list(frames.values()))
    records = load_records(input_tsv, task, labeled=False)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_submission(out_dir / f'en-{task}-pred.tsv', records, mean,
                     dict(task=task, output_order=SCHEMAS[task]['labels']))
    print('ENSEMBLE_READY:', out_dir / f'en-{task}-pred.tsv', 'fallback theo seed:', fb, flush=True)
    if dev_labeled:
        rows = {f'seed{s}': evaluate(with_gold(f, dev_labeled, task), task)[0] for s, f in frames.items()}
        rows['mean'] = evaluate(with_gold(mean, dev_labeled, task), task)[0]
        for name, r in rows.items():
            print(name, {o: round(v['spearman']['value'], 4) if v['spearman']['value'] is not None else None
                         for o, v in r['outputs'].items()}, 'rmse', {o: round(v['rmse'], 4) for o, v in r['outputs'].items()})
    return mean


if all(str(p).strip() for p in SEED_MODEL_PATHS.values()):
    ensemble = run_seed_ensemble(SEED_MODEL_PATHS, INPUT_TSV, TASK, ENSEMBLE_DIR, ENSEMBLE_MODEL,
                                 SEED_PREFIXES, DEV_LABELED_PATH.strip() or None)
else:
    print('ENSEMBLE_SKIPPED: chưa điền SEED_MODEL_PATHS')
