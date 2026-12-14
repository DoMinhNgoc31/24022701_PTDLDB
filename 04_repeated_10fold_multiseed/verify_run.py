#!/usr/bin/env python3
"""Sanity-check outputs from run_repeated_10fold_multiseed.py."""
import argparse
from pathlib import Path
import json
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default=str(Path(__file__).resolve().parent / 'results'))  # [merge]
    args = ap.parse_args()
    d = Path(args.results)
    required = [
        'run_manifest.json', 'fold_boundaries.csv', 'fold_seed_metrics.csv',
        'seed_level_oof_metrics.csv', 'repeated_10fold_multiseed_summary.csv',
        'dm_hac_per_seed.csv', 'dm_hac_seed_averaged_losses.csv',
        'oof_predictions_10fold_multiseed.csv',
    ]
    missing = [x for x in required if not (d/x).exists()]
    if missing:
        raise SystemExit('Thiếu file kết quả: ' + ', '.join(missing))
    manifest = json.loads((d/'run_manifest.json').read_text(encoding='utf-8'))
    folds = pd.read_csv(d/'fold_boundaries.csv')
    fold_metrics = pd.read_csv(d/'fold_seed_metrics.csv')
    seed_metrics = pd.read_csv(d/'seed_level_oof_metrics.csv')
    dm_main = pd.read_csv(d/'dm_hac_seed_averaged_losses.csv')
    preds = pd.read_csv(d/'oof_predictions_10fold_multiseed.csv')
    errors = []
    if manifest.get('folds') != 10: errors.append('manifest không ghi 10 folds')
    expected_seeds = len(manifest.get('seeds', []))
    if expected_seeds < 2: errors.append('cần ít nhất 2 seeds')
    for h in manifest.get('horizons', []):
        f = folds[folds.horizon == h]
        if f.fold.nunique() != 10: errors.append(f'h={h}: không đủ 10 fold boundaries')
        for s in manifest.get('seeds', []):
            g = fold_metrics[(fold_metrics.horizon == h) & (fold_metrics.seed == s)]
            if g.fold.nunique() != 10: errors.append(f'h={h}, seed={s}: không đủ 10 fold metric')
        p = preds[preds.horizon == h]
        for s in manifest.get('seeds', []):
            for m in manifest.get('models', []):
                q = p[(p.seed == s) & (p.model == m)]
                if q.empty: errors.append(f'h={h}, seed={s}, model={m}: không có OOF prediction')
                elif q.target_index.duplicated().any(): errors.append(f'h={h}, seed={s}, model={m}: target index bị trùng')
    expected_dm = 15 * 2 * len(manifest.get('horizons', []))
    if len(dm_main) != expected_dm: errors.append(f'DM seed-averaged cần {expected_dm} phép kiểm định theo số horizon, hiện có {len(dm_main)}')
    if errors:
        print('KIỂM TRA THẤT BẠI:')
        for e in errors: print(' -', e)
        raise SystemExit(1)
    print('KIỂM TRA CẤU TRÚC: OK')
    print(f"Seeds: {manifest['seeds']}; horizons: {manifest['horizons']}; models: {len(manifest['models'])}")
    print(f'Fold rows: {len(fold_metrics):,}; OOF predictions: {len(preds):,}; DM main tests: {len(dm_main)}')
    if len(manifest.get('horizons', [])) == 3:
        print('Đủ 3 horizon thì số kiểm định DM seed-averaged dự kiến là 90.')
    print('Lưu ý: đây là kiểm tra cấu trúc/tính đầy đủ file, không thay thế kiểm tra khoa học hoặc đọc log.')

if __name__ == '__main__':
    main()
