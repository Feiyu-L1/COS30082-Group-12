# Tier-1 tuning queue: 4 train+eval pairs, fully detached from any shell session.
# Logs: <name>_train.log / <name>_eval.log, queue progress -> tier1_queue.log
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
$py = "E:\b2_venv\Scripts\python.exe"
Set-Location "$PSScriptRoot\.."
$cfg = "configs/baseline2_r1.yaml"

$queue = @(
    @{ name = "b2_r1_lamd2";  ov = "loss.lambda_disease=2.0" },
    @{ name = "b2_r1_mx01";   ov = "train.mixup_alpha=0.1" },
    @{ name = "b2_r1_mx04";   ov = "train.mixup_alpha=0.4" },
    @{ name = "b2_r1_selhm5"; ov = "train.select_metric=hm_top5" }
)

foreach ($job in $queue) {
    $name = $job.name
    $ov = $job.ov
    Add-Content tier1_queue.log "=== TRAIN $name ($ov) $(Get-Date -Format 'HH:mm:ss') ==="

    # one retry: if a run dies partway (commit spike / driver hiccup), redo it once
    foreach ($attempt in 1..2) {
        & $py -u -m src.train --config $cfg "run_name=$name" "data.num_workers=2" "$ov" > "${name}_train.log" 2>&1
        if ($LASTEXITCODE -eq 0) { break }
        Add-Content tier1_queue.log "--- $name attempt $attempt failed (exit $LASTEXITCODE), retrying ---"
        Start-Sleep 30
    }
    Add-Content tier1_queue.log "=== EVAL $name $(Get-Date -Format 'HH:mm:ss') ==="
    & $py -u -m src.evaluate --ckpt "runs/$name/best.pt" --tta --tune-temp > "${name}_eval.log" 2>&1
    Select-String -Path "${name}_eval.log" -Pattern "temperatures|^HM" | Select-Object -Last 4 |
        ForEach-Object { Add-Content tier1_queue.log $_.Line }
}
Add-Content tier1_queue.log "=== ALL DONE $(Get-Date -Format 'HH:mm:ss') ==="
