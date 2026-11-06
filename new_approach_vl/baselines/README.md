Copies of the teammates' final baseline results, taken from the team repo (Feiyu-L1/COS30082-Group-12,
commit 1235302, 2026-11-06), so vl.ipynb can compare against them without their checkpoints:

- b1/       Baseline 1 (two independent CNNs): baseline_1/outputs/outputs/{results.json, cm_crop_seen.csv}
- b2_r1/    Baseline 2 final = R1 recipe, best epoch 3, hflip TTA + tuned temperature:
            baseline2_multitask/results/r1/{config.yaml, eval/metrics.json, eval/bias_sweep.json, eval/cm_seen_crop.csv}

The R1 checkpoint is not in the repo, so the robustness test and the confusion-matrix figure in
vl.ipynb still use the Baseline 2 v1 checkpoint (runs/b2_convnextv2t_initial).
