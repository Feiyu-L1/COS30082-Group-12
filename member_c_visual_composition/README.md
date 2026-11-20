# Member C: visual compositional recognition

**Final Member C submission:** the classification-only model configured in `control.json`. It uses separate crop and disease classifiers, with contrastive loss and training sample reweighting disabled. The contrastive variant is kept as an ablation.

This experiment tests whether supervised contrastive learning improves recognition of unseen crop–disease combinations. A pretrained ConvNeXt V2 Tiny feeds separate crop and disease classifiers. Two independent 128-dimensional projections apply supervised contrastive loss to two augmented views per image. Crop positives share a crop label; disease positives share a disease label. The control uses the same architecture and augmentations with contrastive weight 0 instead of 0.1.

At inference, each of the 333 candidate combinations is scored by adding the crop and disease log probabilities. The results below use zero unseen bias, with no temperature scaling or test-time augmentation.

| Variant | Selected epoch | Seen comp@1 | Unseen comp@1 | HM@1 | HM@5 |
|---|---:|---:|---:|---:|---:|
| Classification only | 13 | 72.20% | 5.46% | 10.14% | 42.38% |
| Classification + supervised contrastive learning | 15 | 72.10% | 4.77% | 8.94% | 42.23% |

Both runs used the official DPD Small splits, seed 42, and 15 epochs, freezing the backbone for the first two epochs. The table selects the highest seen composition Top-1 from each completed run's recorded history. Ties go to the earliest epoch. The official seen test split serves as validation for this selection. The historical runs logged unseen scores each epoch; the reproduction code evaluates unseen only after selecting the checkpoint. See [results.json](results.json) for the full historical metrics, stored as fractions.

Adding contrastive learning lowered unseen Top-1 by 0.69 percentage points and HM@1 by 1.21 points in this comparison. In the [comparison table](../comparison/README.md), where every method selects its checkpoint on the seen test set only and uses raw scores, the classification-only model (HM@1 10.14) is above Baseline 2 (7.34) and below Baseline 1 (17.09) and the proposed approach (26.74). These single-seed results support choosing classification only for the Member C submission. The table reports the two completed classification and contrastive runs.

## Reproduce

From this directory, install dependencies from `requirements.txt` using a CUDA-capable PyTorch build for GPU training. Place the official dataset in `data/DPD_Small` with the three CSV files and the `DPD_Small_dataset` image folder, or use `--data-root` to point to your copy.

```sh
python train.py --config control.json --output runs/control
python train.py --config contrastive.json --output runs/contrastive
python evaluate.py --checkpoint runs/contrastive/best.pt --output runs/contrastive_eval
```

Training writes the selected weights to `best.pt` and final seen/unseen metrics to `best_metrics.json`. Model weights and dataset images are not bundled.

The 2026-11-20 reproduction selected epoch 13 by seen composition Top-1 and reproduced the classification-only row above. Its metrics and selection history are recorded under `final_reproduction` in results.json. The checkpoint (`member_c_model.pt`, both classification heads) and its matching metrics are attached to the [alt-final release](https://github.com/Feiyu-L1/COS30082-Group-12/releases/tag/alt-final).
