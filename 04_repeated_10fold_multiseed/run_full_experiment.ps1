$ErrorActionPreference = 'Stop'
# Chạy từ bất kỳ đâu. Ghi vào results_rerun/ để KHÔNG ghi đè results/ (bản chuẩn).
$here = $PSScriptRoot
python "$here\run_repeated_10fold_multiseed.py" --seeds 7,21,42,73,101 --horizons 1,5,20 --folds 10 --core-fraction 1.0 --epochs 24 --output "$here\results_rerun"
python "$here\verify_run.py" --results "$here\results_rerun"
