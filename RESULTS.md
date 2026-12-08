# Results: spleen auto-contouring on held-out CT scans

**Run:** `python contour.py --epochs 300 --cache ram --workers 8` on 2026-12-08, commit `6b103a3`.
**Hardware:** one NVIDIA RTX A5000 (24 GB) on UW-Madison's EFabric cluster, 24 CPU cores, 48 GB RAM.
**Time:** 25 minutes for everything (pre-processing, 300 epochs, evaluation), about 5 seconds per epoch.

28 scans were used for training and 4 for choosing the best epoch. The 9 test scans below were held out by a fixed seed and never seen during training or model selection.

| Scan | Dice | HD95 (mm) | Predicted mL | True mL |
|---|---|---|---|---|
| spleen_13 | 0.964 | 2.0 | 281 | 281 |
| spleen_14 | 0.962 | 2.1 | 454 | 449 |
| spleen_16 | 0.913 | 9.1 | 185 | 202 |
| spleen_33 | 0.932 | 6.7 | 370 | 410 |
| spleen_41 | 0.935 | 3.4 | 180 | 189 |
| spleen_45 | 0.880 | 6.7 | 166 | 207 |
| spleen_46 | 0.951 | 2.5 | 187 | 181 |
| spleen_6 | 0.967 | 2.0 | 208 | 209 |
| spleen_60 | 0.961 | 2.1 | 295 | 301 |

| Summary over the 9 held-out scans | |
|---|---|
| Mean Dice | 0.941 (worst scan 0.880) |
| Median HD95 | 2.5 mm |
| Median volume error | 3.3% |
| Inference time | 0.1 s per scan |

## Reading the numbers

- The best epoch was 260, picked on the 4 selection scans (Dice 0.955 there). The held-out mean is a little lower, 0.941, which is the honest number to quote.
- Six of the nine scans have outlines within about 2 to 3.5 mm of the expert's at the 95th percentile. That is one to two voxels at this resolution (1.5 x 1.5 x 2.0 mm), so on those scans the model is close to the limit of what the resampled grid can show.
- The three weaker scans (spleen_16, spleen_33, spleen_45) all **under**-estimate the organ: the predicted volume is 9 to 20% smaller than the expert's. So the main error on those scans is spleen that was left out, not neighbouring tissue that was wrongly included. For radiotherapy planning that direction matters, because an organ outlined too small is an organ only partly protected.
- An earlier attempt on a 4 GB laptop GPU was stopped after 17 epochs when the machine ran out of memory (validation Dice 0.29 at epoch 10). It is not a result and is mentioned only to explain the `--cache disk` default.

## Limits

One organ, 41 scans from one public dataset, one random split, and one training run, so there is no estimate of run-to-run variation. Nothing here has been checked on scans from a different hospital or scanner. This is a research exercise, not a clinical tool.
