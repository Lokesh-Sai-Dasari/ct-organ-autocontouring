import numpy as np
import torch

from contour import SPACING, build_model, split_cases


def test_held_out_split_is_fixed_and_disjoint():
    files = [{"image": f"img{i}", "label": f"lab{i}"} for i in range(41)]
    tr1, te1 = split_cases(files, 9, seed=0)
    tr2, te2 = split_cases(files, 9, seed=0)
    assert te1 == te2 and len(te1) == 9 and len(tr1) == 32
    assert not {f["image"] for f in tr1} & {f["image"] for f in te1}


def test_unet_shape():
    m = build_model().eval()
    with torch.no_grad():
        y = m(torch.zeros(1, 1, 64, 64, 64))
    assert y.shape == (1, 2, 64, 64, 64)


def test_voxel_volume():
    assert abs(np.prod(SPACING) - 4.5) < 1e-9
