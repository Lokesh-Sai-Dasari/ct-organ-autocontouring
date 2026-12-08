# CT organ auto-contouring

Before a radiation treatment can be planned, every organ near the tumour (the "organs at risk") has to be outlined slice by slice on the patient's CT scan, so the dose plan can keep radiation away from them. Done by hand, this contouring takes a long time and varies from person to person, which is why auto-contouring models are now common in radiation oncology. This repo trains a 3D U-Net to outline one such organ, the spleen, on public abdominal CT scans. It then measures the outlines on scans the model never saw, using the same three numbers a clinic would check.

## What it measures

- **Dice**: the overlap between the predicted and the expert outline, from 0 (none) to 1 (perfect).
- **HD95**: the 95th-percentile distance, in millimetres, between the two outlines' surfaces. It catches outlines that overlap well overall but have a wrong patch somewhere.
- **Volume error**: how far off the predicted organ volume (mL) is.

## How it works

- **Data.** Medical Segmentation Decathlon Task 09 is 41 portal-venous CT scans with expert spleen labels. A fixed seed holds out 9 scans for the final test. Of the remaining 32, the last 4 are used only to pick the best epoch.
- **Pre-processing.** Each scan is clipped to a soft-tissue window (-57 to 164 HU), cropped to the body, reoriented to a standard axis order, and resampled to 1.5 x 1.5 x 2.0 mm voxels, so one voxel is 4.5 mm³.
- **Training.** Random 96³-voxel patches (half centred on the spleen, half not), small rotations and scaling, and a combined Dice + cross-entropy loss. Training uses mixed precision, so a small batch also fits a 4 GB laptop GPU.
- **Inference.** A sliding window covers the whole scan.

## Run it

```
pip install -r requirements.txt        # install a CUDA build of torch first for GPU training
pytest -q
python contour.py --smoke              # 1 training scan, 2 epochs: checks the pipeline only, accuracy is meaningless
python contour.py --epochs 300 --cache ram --workers 8   # the run in RESULTS.md (24 GB GPU, 48 GB RAM)
python contour.py --epochs 200 --batch 1 --samples 2 --workers 0   # fits a 4 GB laptop GPU, much slower
```

The first run downloads the 1.5 GB dataset. Pre-processing each scan is slow, so it is done once and kept: on disk by default (`--cache disk`, which keeps memory use low) or in memory with `--cache ram` (faster, but every resampled scan has to fit in RAM at once; a 16 GB laptop ran out). A CI file is in `ci/github-actions.yml`. Copy it to `.github/workflows/` to enable it.

## Results

On the 9 held-out scans, after 300 epochs on one RTX A5000 (25 minutes in total):

| | |
|---|---|
| Mean Dice | 0.941 (worst scan 0.880) |
| Median HD95 | 2.5 mm |
| Median volume error | 3.3% |
| Inference time | 0.1 s per scan |

The weaker scans all outline the spleen too small, which is the direction that matters most for treatment planning. The per-scan table, the exact command and the limits are in [RESULTS.md](RESULTS.md).

## Data

Simpson et al., *A large annotated medical image dataset for the development and evaluation of segmentation algorithms* (2019), Medical Segmentation Decathlon, CC-BY-SA 4.0. It is downloaded at run time and not redistributed here. This is a research exercise, not a clinical tool.

Built with AI pair-programming (Claude Code); I reviewed and ran it.
