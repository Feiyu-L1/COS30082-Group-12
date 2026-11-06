# Proxy run: B2-R1 trained on the pseudo-unseen split (same protocol as new_approach_vl's
# v3 proxy). The unseen bias b is then chosen on the pseudo validation split and transferred
# to the final model — the test set is never used to choose b.
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
$py = "E:\b2_venv\Scripts\python.exe"
Set-Location "$PSScriptRoot\.."

Add-Content proxy_queue.log "=== TRAIN b2_r1_proxy $(Get-Date -Format 'HH:mm:ss') ==="
foreach ($attempt in 1..2) {
    & $py -u -m src.train --config configs/baseline2_r1.yaml "run_name=b2_r1_proxy" "data.num_workers=2" `
        "data.train_csv=pseudo_train.csv" `
        "data.val_csv=[pseudo_val_seen.csv, pseudo_val_unseen.csv]" > b2_r1_proxy_train.log 2>&1
    if ($LASTEXITCODE -eq 0) { break }
    Add-Content proxy_queue.log "--- proxy attempt $attempt failed (exit $LASTEXITCODE), retrying ---"
    Start-Sleep 30
}
Add-Content proxy_queue.log "=== PROXY DONE $(Get-Date -Format 'HH:mm:ss') ==="
