# R1 recipe, 15 epochs, checkpoint selected by SEEN composition top-1 only
# (protocol alignment with Baseline 1 and the proposed method). workers=0:
# inline data loading, the machine's commit memory is too tight for workers.
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
$py = "E:\b2_venv\Scripts\python.exe"
Set-Location "$PSScriptRoot\.."

Add-Content selseen_queue.log "=== TRAIN b2_r1_e15_selseen (15 ep, select by seen/comp_top1) $(Get-Date -Format 'HH:mm:ss') ==="
$ok = $false
foreach ($attempt in 1..2) {
    & $py -u -m src.train --config configs/baseline2_r1.yaml "run_name=b2_r1_e15_selseen" "data.num_workers=0" > b2_r1_e15_selseen_train.log 2>&1
    if ($LASTEXITCODE -eq 0) { $ok = $true; break }
    Add-Content selseen_queue.log "--- attempt $attempt failed (exit $LASTEXITCODE) ---"
    Start-Sleep 20
}
if (-not $ok) { Add-Content selseen_queue.log "=== TRAIN FAILED ==="; exit 1 }

Add-Content selseen_queue.log "=== EVAL (tta+temp) $(Get-Date -Format 'HH:mm:ss') ==="
& $py -u -m src.evaluate --ckpt runs/b2_r1_e15_selseen/best.pt --tta --tune-temp > b2_r1_e15_selseen_eval.log 2>&1
Select-String -Path b2_r1_e15_selseen_eval.log -Pattern "temperatures|^HM" | Select-Object -Last 4 |
    ForEach-Object { Add-Content selseen_queue.log $_.Line }

Add-Content selseen_queue.log "=== EVAL (no bias, raw) $(Get-Date -Format 'HH:mm:ss') ==="
& $py -u scripts/analyze_no_bias.py --ckpt runs/b2_r1_e15_selseen/best.pt > b2_r1_e15_selseen_nobias.log 2>&1
Select-String -Path b2_r1_e15_selseen_nobias.log -Pattern "seen@1" | ForEach-Object { Add-Content selseen_queue.log $_.Line }
Add-Content selseen_queue.log "=== ALL DONE $(Get-Date -Format 'HH:mm:ss') ==="
