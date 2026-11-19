# Rerun of the R1 recipe with 15 epochs (configs/baseline2_r1.yaml), fresh run name
# b2_r1_e15 so the original 30-epoch run is kept. Detached. workers=0 (inline data
# loading): the machine's free commit memory is too tight for worker processes.
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
$py = "E:\b2_venv\Scripts\python.exe"
Set-Location "$PSScriptRoot\.."

Add-Content r1e15_queue.log "=== TRAIN b2_r1_e15 (15 epochs) $(Get-Date -Format 'HH:mm:ss') ==="
$ok = $false
foreach ($w in 0) {
    & $py -u -m src.train --config configs/baseline2_r1.yaml "run_name=b2_r1_e15" "data.num_workers=$w" > b2_r1_e15_train.log 2>&1
    if ($LASTEXITCODE -eq 0) { $ok = $true; break }
    Add-Content r1e15_queue.log "--- attempt with workers=$w failed (exit $LASTEXITCODE) ---"
    Start-Sleep 20
}
if (-not $ok) { Add-Content r1e15_queue.log "=== TRAIN FAILED ==="; exit 1 }

Add-Content r1e15_queue.log "=== EVAL (tta+temp) $(Get-Date -Format 'HH:mm:ss') ==="
& $py -u -m src.evaluate --ckpt runs/b2_r1_e15/best.pt --tta --tune-temp > b2_r1_e15_eval.log 2>&1
Select-String -Path b2_r1_e15_eval.log -Pattern "temperatures|^HM" | Select-Object -Last 4 |
    ForEach-Object { Add-Content r1e15_queue.log $_.Line }

Add-Content r1e15_queue.log "=== EVAL (no bias, raw) $(Get-Date -Format 'HH:mm:ss') ==="
& $py -u scripts/analyze_no_bias.py --ckpt runs/b2_r1_e15/best.pt > b2_r1_e15_nobias.log 2>&1
Select-String -Path b2_r1_e15_nobias.log -Pattern "seen@1" | ForEach-Object { Add-Content r1e15_queue.log $_.Line }
Add-Content r1e15_queue.log "=== ALL DONE $(Get-Date -Format 'HH:mm:ss') ==="
