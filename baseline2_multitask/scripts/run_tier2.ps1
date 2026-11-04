# Tier-2 ablation queue: 6 train+eval pairs, fully detached from any shell session.
# Logs: <name>_train.log / <name>_eval.log, queue progress -> tier2_queue.log
# Baselines to compare against (R1 defaults): ema_decay 0.999, label_smoothing 0.1,
# backbone_lr_mult 0.1  ->  tuned HM@1 17.58 / HM@5 55.15
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
$py = "E:\b2_venv\Scripts\python.exe"
Set-Location "$PSScriptRoot\.."
$cfg = "configs/baseline2_r1.yaml"

$queue = @(
    @{ name = "b2_r1_ema85";  ov = "train.ema_decay=0.9985" },
    @{ name = "b2_r1_ema995"; ov = "train.ema_decay=0.9995" },
    @{ name = "b2_r1_ls005";  ov = "loss.label_smoothing=0.05" },
    @{ name = "b2_r1_ls015";  ov = "loss.label_smoothing=0.15" },
    @{ name = "b2_r1_blr005"; ov = "train.backbone_lr_mult=0.05" },
    @{ name = "b2_r1_blr02";  ov = "train.backbone_lr_mult=0.2" }
)

foreach ($job in $queue) {
    $name = $job.name
    $ov = $job.ov
    Add-Content tier2_queue.log "=== TRAIN $name ($ov) $(Get-Date -Format 'HH:mm:ss') ==="

    # one retry: if a run dies partway (commit spike / driver hiccup), redo it once
    foreach ($attempt in 1..2) {
        & $py -u -m src.train --config $cfg "run_name=$name" "data.num_workers=2" "$ov" > "${name}_train.log" 2>&1
        if ($LASTEXITCODE -eq 0) { break }
        Add-Content tier2_queue.log "--- $name attempt $attempt failed (exit $LASTEXITCODE), retrying ---"
        Start-Sleep 30
    }
    Add-Content tier2_queue.log "=== EVAL $name $(Get-Date -Format 'HH:mm:ss') ==="
    & $py -u -m src.evaluate --ckpt "runs/$name/best.pt" --tta --tune-temp > "${name}_eval.log" 2>&1
    Select-String -Path "${name}_eval.log" -Pattern "temperatures|^HM" | Select-Object -Last 4 |
        ForEach-Object { Add-Content tier2_queue.log $_.Line }
}
Add-Content tier2_queue.log "=== ALL DONE $(Get-Date -Format 'HH:mm:ss') ==="
