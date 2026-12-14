$ErrorActionPreference = 'Stop'
# Smoke test kỹ thuật, KHÔNG dùng số liệu cho báo cáo.
$here = $PSScriptRoot
python "$here\run_repeated_10fold_multiseed.py" --seeds 7,42 --horizons 1 --folds 10 --core-fraction 1.0 --quick-test --output "$here\results_smoke_rerun"
python "$here\verify_run.py" --results "$here\results_smoke_rerun"
