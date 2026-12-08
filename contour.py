"""Auto-contour the spleen on abdominal CT with a 3D U-Net, the way radiotherapy
planning needs organs-at-risk outlined before a dose plan can be made.

Data: Medical Segmentation Decathlon Task09 (41 labelled portal-venous CT scans,
public, CC-BY-SA 4.0). A fixed seed holds out 9 scans that are never trained on.

    python contour.py --smoke          # 4 scans, 2 short epochs, CPU; checks the pipeline
    python contour.py --epochs 300     # full run (GPU)

Reports per-scan Dice, 95th-percentile surface distance (HD95, mm) and the
organ volume error (mL), and writes out/metrics.json + out/RESULTS.md.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import tarfile
import time
import urllib.request

import numpy as np
import torch
from monai.data import CacheDataset, DataLoader, PersistentDataset, decollate_batch
from monai.inferers import sliding_window_inference
from monai.losses import DiceCELoss
from monai.metrics import DiceMetric, HausdorffDistanceMetric
from monai.networks.layers import Norm
from monai.networks.nets import UNet
from monai.transforms import (AsDiscrete, Compose, CropForegroundd, EnsureChannelFirstd,
                              LoadImaged, Orientationd, RandAffined, RandCropByPosNegLabeld,
                              RandShiftIntensityd, ScaleIntensityRanged, Spacingd)
from monai.utils import set_determinism

URL = "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task09_Spleen.tar"
SPACING = (1.5, 1.5, 2.0)  # mm; one voxel = 4.5 mm^3


def get_data(root: str) -> list[dict]:
    folder = os.path.join(root, "Task09_Spleen")
    if not os.path.isdir(folder):
        os.makedirs(root, exist_ok=True)
        tar = os.path.join(root, "Task09_Spleen.tar")
        if not os.path.exists(tar):
            print("downloading Task09_Spleen (1.5 GB) ...", flush=True)
            urllib.request.urlretrieve(URL, tar)
        with tarfile.open(tar) as t:
            t.extractall(root, filter="data")
    imgs = sorted(glob.glob(os.path.join(folder, "imagesTr", "spleen_*.nii.gz")))
    labs = sorted(glob.glob(os.path.join(folder, "labelsTr", "spleen_*.nii.gz")))
    return [{"image": i, "label": l} for i, l in zip(imgs, labs)]


def split_cases(files: list[dict], n_test: int, seed: int) -> tuple[list[dict], list[dict]]:
    order = np.random.default_rng(seed).permutation(len(files))
    test = [files[i] for i in sorted(order[:n_test])]
    train = [files[i] for i in sorted(order[n_test:])]
    return train, test


def transforms(roi: int, train: bool, samples: int = 4) -> Compose:
    base = [
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        # soft-tissue CT window: -57..164 HU mapped to 0..1
        ScaleIntensityRanged(keys=["image"], a_min=-57, a_max=164, b_min=0.0, b_max=1.0, clip=True),
        CropForegroundd(keys=["image", "label"], source_key="image", allow_smaller=True),
        Orientationd(keys=["image", "label"], axcodes="RAS"),
        Spacingd(keys=["image", "label"], pixdim=SPACING, mode=("bilinear", "nearest")),
    ]
    if train:
        base += [
            RandCropByPosNegLabeld(keys=["image", "label"], label_key="label",
                                   spatial_size=(roi, roi, roi), pos=1, neg=1, num_samples=samples,
                                   image_key="image", image_threshold=0),
            RandAffined(keys=["image", "label"], prob=0.3, rotate_range=(0, 0, 0.26),
                        scale_range=(0.1, 0.1, 0.1), mode=("bilinear", "nearest")),
            RandShiftIntensityd(keys=["image"], offsets=0.1, prob=0.5),
        ]
    return Compose(base)


def build_model() -> UNet:
    return UNet(spatial_dims=3, in_channels=1, out_channels=2, channels=(16, 32, 64, 128, 256),
                strides=(2, 2, 2, 2), num_res_units=2, norm=Norm.BATCH)


@torch.no_grad()
def evaluate(model, loader, files, roi, device) -> list[dict]:
    model.eval()
    post_pred, post_lab = AsDiscrete(argmax=True, to_onehot=2), AsDiscrete(to_onehot=2)
    dice = DiceMetric(include_background=False, reduction="none")
    hd95 = HausdorffDistanceMetric(include_background=False, percentile=95, reduction="none")
    voxel_ml = float(np.prod(SPACING)) / 1000.0
    rows = []
    # the loader is unshuffled with batch size 1, so scan i in the loader is files[i]
    for batch, item in zip(loader, files):
        img, lab = batch["image"].to(device), batch["label"].to(device)
        t = time.time()
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits = sliding_window_inference(img, (roi,) * 3, 2, model, overlap=0.25).float()
        secs = time.time() - t
        pred = [post_pred(x) for x in decollate_batch(logits)]
        gt = [post_lab(x) for x in decollate_batch(lab)]
        d = dice(y_pred=pred, y=gt).item()
        h = hd95(y_pred=pred, y=gt, spacing=list(SPACING)).item()
        pv, gv = pred[0][1].sum().item() * voxel_ml, gt[0][1].sum().item() * voxel_ml
        name = os.path.basename(item["image"]).split(".")[0]
        rows.append({"case": name, "dice": d, "hd95_mm": h, "pred_ml": pv, "true_ml": gv,
                     "seconds": secs})
        dice.reset(); hd95.reset()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--roi", type=int, default=96)
    ap.add_argument("--n-test", type=int, default=9)
    ap.add_argument("--val-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--samples", type=int, default=4, help="random patches per scan per step")
    ap.add_argument("--cache", choices=["disk", "ram"], default="disk",
                    help="where the pre-processed scans are kept: disk needs ~2 GB of RAM, ram needs ~12 GB")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="out")
    a = ap.parse_args()
    set_determinism(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    files = get_data(a.data)
    train_files, test_files = split_cases(files, a.n_test, a.seed)
    if a.smoke:
        train_files, test_files, a.epochs, a.roi, a.val_every, a.workers = train_files[:5], test_files[:1], 2, 64, 1, 0
    # last 4 training scans double as the validation set for picking the best epoch
    fit_files, val_files = train_files[:-4] or train_files, train_files[-4:]
    print(f"{len(fit_files)} train, {len(val_files)} val, {len(test_files)} held-out test scans", flush=True)

    # Pre-processing (load, window, crop, resample) is the slow, deterministic part, so it is done
    # once per scan and kept. On disk it costs almost no RAM; in RAM it is faster but all 41
    # resampled scans have to fit at once.
    def dataset(items, tf):
        if a.cache == "ram":
            return CacheDataset(items, tf, cache_rate=1.0, num_workers=a.workers)
        return PersistentDataset(items, tf, cache_dir=os.path.join(a.data, f"cache_roi{a.roi}"))

    fit_ds = dataset(fit_files, transforms(a.roi, True, a.samples))
    val_ds = dataset(val_files, transforms(a.roi, False))
    test_ds = dataset(test_files, transforms(a.roi, False))
    fit_dl = DataLoader(fit_ds, batch_size=a.batch, shuffle=True, num_workers=a.workers)
    val_dl, test_dl = DataLoader(val_ds, batch_size=1), DataLoader(test_ds, batch_size=1)

    model = build_model().to(device)
    loss_fn = DiceCELoss(to_onehot_y=True, softmax=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    os.makedirs(a.out, exist_ok=True)
    ckpt = os.path.join(a.out, "best_unet.pt")
    best, log = -1.0, []
    for ep in range(1, a.epochs + 1):
        model.train()
        total = 0.0
        for batch in fit_dl:
            x, y = batch["image"].to(device), batch["label"].to(device)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                loss = loss_fn(model(x), y)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            total += loss.item()
        sched.step()
        entry = {"epoch": ep, "loss": total / len(fit_dl)}
        if ep % a.val_every == 0 or ep == a.epochs:
            vd = float(np.mean([r["dice"] for r in evaluate(model, val_dl, val_files, a.roi, device)]))
            entry["val_dice"] = vd
            if vd > best:
                best = vd
                torch.save(model.state_dict(), ckpt)
        log.append(entry)
        print(json.dumps(entry), flush=True)

    model.load_state_dict(torch.load(ckpt, map_location=device))
    rows = evaluate(model, test_dl, test_files, a.roi, device)
    dice = np.array([r["dice"] for r in rows])
    hd = np.array([r["hd95_mm"] for r in rows])
    vol_err = np.array([abs(r["pred_ml"] - r["true_ml"]) / r["true_ml"] for r in rows])
    summary = {
        "test_scans": len(rows), "dice_mean": float(dice.mean()), "dice_min": float(dice.min()),
        "hd95_mm_median": float(np.median(hd)), "volume_error_pct_median": float(100 * np.median(vol_err)),
        "seconds_per_scan_mean": float(np.mean([r["seconds"] for r in rows])),
        "best_val_dice": best, "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "total_minutes": (time.time() - t0) / 60, "args": vars(a),
    }
    with open(os.path.join(a.out, "metrics.json"), "w") as fh:
        json.dump({"summary": summary, "per_scan": rows, "epochs": log}, fh, indent=2)
    lines = ["# Results: spleen auto-contouring on held-out CT scans", "",
             f"Device: {summary['device']}. {len(fit_files)} training scans, {len(val_files)} for model "
             f"selection, {len(rows)} held-out test scans never seen in training.", "",
             "| Scan | Dice | HD95 (mm) | Predicted mL | True mL |", "|---|---|---|---|---|"]
    lines += [f"| {r['case']} | {r['dice']:.3f} | {r['hd95_mm']:.1f} | {r['pred_ml']:.0f} | {r['true_ml']:.0f} |"
              for r in rows]
    lines += ["", f"Mean Dice {summary['dice_mean']:.3f} (worst scan {summary['dice_min']:.3f}); "
              f"median HD95 {summary['hd95_mm_median']:.1f} mm; median volume error "
              f"{summary['volume_error_pct_median']:.1f}%; {summary['seconds_per_scan_mean']:.1f} s per scan.",
              f"Total run time {summary['total_minutes']:.0f} min."]
    with open(os.path.join(a.out, "RESULTS.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
