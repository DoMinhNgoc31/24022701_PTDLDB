#!/usr/bin/env python3
"""Create REPORT_VI.md from already-generated repeated 10-fold/multi-seed CSVs.
This does NOT retrain models and does not require the optional `tabulate` package.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import math
import pandas as pd


def fmt(x, digits=4):
    if pd.isna(x):
        return "NA"
    if isinstance(x, (int,)) or (isinstance(x, float) and float(x).is_integer()):
        return str(int(x))
    return f"{float(x):.{digits}f}"


def md_table(df: pd.DataFrame, columns=None, digits=4):
    if columns is not None:
        df = df[columns]
    if df.empty:
        return "_(Không có dòng dữ liệu.)_"
    headers = [str(c) for c in df.columns]
    rows = []
    for _, row in df.iterrows():
        vals=[]
        for v in row.tolist():
            if pd.isna(v): vals.append("NA")
            elif isinstance(v, (float, int)):
                vals.append(fmt(v, digits))
            else: vals.append(str(v).replace("|", "\\|"))
        rows.append(vals)
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"]*len(headers)) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--results', required=True, help='Existing output folder from the completed run')
    args=ap.parse_args()
    d=Path(args.results)
    required=['run_manifest.json','repeated_10fold_multiseed_summary.csv',
              'seed_level_oof_metrics.csv','fold_seed_metrics.csv','fold_boundaries.csv',
              'dm_hac_per_seed.csv','dm_hac_seed_averaged_losses.csv',
              'persistence_comparison_seed_stability.csv','seed_stability_summary.csv',
              'oof_predictions_10fold_multiseed.csv']
    missing=[x for x in required if not (d/x).exists()]
    if missing:
        raise SystemExit('Thiếu file cần thiết: '+', '.join(missing))
    manifest=json.loads((d/'run_manifest.json').read_text(encoding='utf-8'))
    summary=pd.read_csv(d/'repeated_10fold_multiseed_summary.csv')
    seed=pd.read_csv(d/'seed_level_oof_metrics.csv')
    fold=pd.read_csv(d/'fold_seed_metrics.csv')
    bounds=pd.read_csv(d/'fold_boundaries.csv')
    dm_seed=pd.read_csv(d/'dm_hac_per_seed.csv')
    dm_avg=pd.read_csv(d/'dm_hac_seed_averaged_losses.csv')
    persistence=pd.read_csv(d/'persistence_comparison_seed_stability.csv')
    stability=pd.read_csv(d/'seed_stability_summary.csv')
    preds=pd.read_csv(d/'oof_predictions_10fold_multiseed.csv')

    lines=[]
    lines += ['# Báo cáo thực nghiệm: Repeated 10-fold Expanding-window CV với nhiều random seed','']
    lines += ['## 1. Thiết kế thực nghiệm','']
    lines += [f"- Seeds: {', '.join(map(str,manifest.get('seeds',[])))} ({manifest.get('n_seeds',len(manifest.get('seeds',[])))} seeds).",
              f"- Số fold: {manifest.get('folds')} fold theo thứ tự thời gian cho mỗi horizon và seed.",
              f"- Horizons: {', '.join(map(str,manifest.get('horizons',[])))} phiên.",
              f"- Mô hình: {', '.join(manifest.get('models',[]))}.",
              f"- Ngày cutoff development/holdout: {manifest.get('development_cutoff_date')}.",
              f"- Holdout cuối được loại khỏi CV: {manifest.get('final_20_percent_holdout_excluded')}.",
              f"- Tỷ lệ vùng development dùng làm CV core: {manifest.get('core_fraction_of_development')}",
              f"- Mỗi fold chỉ dùng nhãn huấn luyện đã trưởng thành trước origin validation đầu tiên: `{manifest.get('training_label_maturity_gap')}`.",
              '- Siêu tham số được cố định trước lượt kiểm tra độ ổn định; không tuning trên validation fold.',
              '- P-value chính: DM-HAC trên chuỗi loss OOF trung bình qua các seed tại từng thời điểm; sau đó hiệu chỉnh Holm trên toàn bộ các phép kiểm định chính.',
              '']
    lines += ['## 2. Kiểm tra tính đầy đủ của lần chạy','']
    lines += [f"- Số dòng fold–seed–model: {len(fold):,}.",
              f"- Số ranh giới fold phân biệt: {len(bounds):,}.",
              f"- Số dự báo OOF: {len(preds):,}.",
              f"- Số dòng seed-level metric: {len(seed):,}.",
              f"- Số kiểm định DM-HAC chính: {len(dm_avg):,}.",
              f"- Số kiểm định DM-HAC theo từng seed: {len(dm_seed):,}.",
              '']
    lines += ['## 3. Hiệu năng trung bình qua các seed','',
              'MAE/RMSE thấp hơn là tốt hơn. Các số liệu là trung bình và độ lệch chuẩn giữa các seed, tính trên các dự báo out-of-fold trong giai đoạn development; không phải holdout cuối.',
              '',md_table(summary), '']
    lines += ['## 4. Độ ổn định qua seed','',
              'Độ lệch chuẩn thấp hơn thể hiện kết quả ít thay đổi hơn giữa các lần khởi tạo. Cần xem đồng thời trung bình, độ lệch chuẩn, min/max và tính nhất quán của chênh lệch loss.',
              '',md_table(stability), '']
    lines += ['## 5. Kiểm định DM-HAC và hiệu chỉnh Holm','',
              'Với `mean_loss_diff_A_minus_B > 0`, mô hình B có loss trung bình thấp hơn mô hình A. P-value Holm nhỏ hơn 0,05 được xem là có ý nghĩa ở mức 5% sau điều chỉnh đa kiểm định.',
              '', '### 5.1. Các phép kiểm định seed-averaged có ý nghĩa sau Holm','']
    sig=dm_avg[dm_avg.get('significant_5pct_holm_global',False)==True].copy() if 'significant_5pct_holm_global' in dm_avg else dm_avg.iloc[0:0]
    cols=[c for c in ['horizon','loss','model_A','model_B','n','mean_loss_diff_A_minus_B','DM_stat','p_value','p_holm_global_90_tests','significant_5pct_holm_global'] if c in sig.columns]
    lines += [md_table(sig[cols] if cols else sig), '']
    lines += ['### 5.2. Toàn bộ 90 phép kiểm định chính','']
    cols=[c for c in ['horizon','loss','model_A','model_B','n','mean_loss_diff_A_minus_B','DM_stat','p_value','p_holm_global_90_tests','significant_5pct_holm_global'] if c in dm_avg.columns]
    lines += [md_table(dm_avg[cols] if cols else dm_avg), '']
    lines += ['## 6. So sánh độ ổn định với Persistence','',md_table(persistence), '']
    lines += ['## 7. Kết luận và lưu ý','',
              '- 10 folds là các cửa sổ theo thời gian, không phải 10 mẫu độc lập; các tập huấn luyện expanding-window chồng lấn.',
              '- Năm seed là các lần khởi tạo/ngẫu nhiên hóa thuật toán trên cùng dữ liệu, không phải năm bộ dữ liệu độc lập.',
              '- Không dùng kiểm định t độc lập trên 10 fold score. Dùng DM-HAC trên chuỗi loss OOF theo thời gian và hiệu chỉnh Holm cho nhiều phép so sánh.',
              '- Kết quả CV này dùng để đánh giá độ ổn định trong giai đoạn development. Giữ holdout bắt đầu tại cutoff tách riêng để đánh giá cuối cùng.',
              '- P-value nhỏ cho thấy khác biệt loss có bằng chứng thống kê; không tự nó chứng minh mô hình ổn định. Độ ổn định cần đánh giá qua độ phân tán và tính nhất quán giữa seeds.',
              '- Directional Accuracy của Persistence là N/A vì baseline dự báo không thay đổi giá, tức dự báo thay đổi bằng 0.',
              '']
    out=d/'REPORT_VI.md'
    out.write_text('\n'.join(lines),encoding='utf-8')
    print('Đã tạo:',out.resolve())
    print(f'Fold rows={len(fold):,}; OOF predictions={len(preds):,}; DM main tests={len(dm_avg):,}')

if __name__=='__main__':
    main()
