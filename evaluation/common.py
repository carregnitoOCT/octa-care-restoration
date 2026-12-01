"""Shared utilities: data layout, image loading, and the exact intensity normalisation
and image-quality metrics of the ZeroCostDL4Mic CARE 2D quality-control module.

Expected data layout (see README):

    <data-root>/
        development/source/NNN.tif      development/reference/NNN.tif
        testing/source/NNN.tif          testing/reference/NNN.tif     testing/restored/NNN.tif
        testing/subsets.csv             (optional; columns: id,subset)
"""
import os
import glob
import numpy as np
import pandas as pd
import tifffile
from skimage.metrics import structural_similarity, peak_signal_noise_ratio


def load(path):
    """Load an en face OCTA image as float32 (first channel if RGB)."""
    a = tifffile.imread(path)
    if a.ndim == 3:
        a = a[..., 0] if a.shape[-1] in (3, 4) else a[0]
    return a.astype(np.float32)


def list_ids(folder):
    return sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(folder, "*.tif")))


def testing_items(root):
    """Yield (id, subset, source, reference, restored) for every testing triplet."""
    t = os.path.join(root, "testing")
    sub = {}
    csv = os.path.join(t, "subsets.csv")
    if os.path.exists(csv):
        d = pd.read_csv(csv, dtype=str)
        sub = dict(zip(d["id"], d["subset"]))
    for i in list_ids(os.path.join(t, "source")):
        yield (i, sub.get(i, "all"), load(f"{t}/source/{i}.tif"), load(f"{t}/reference/{i}.tif"),
               load(f"{t}/restored/{i}.tif"))


def development_pairs(root, n=None):
    d = os.path.join(root, "development")
    ids = list_ids(os.path.join(d, "source"))[: n or None]
    return [(load(f"{d}/source/{i}.tif"), load(f"{d}/reference/{i}.tif")) for i in ids]


# ---- identical to the ZeroCostDL4Mic CARE 2D notebook (CSBDeep) ----
def normalize(x, pmin=3, pmax=99.8, eps=1e-20):
    mi, ma = np.percentile(x, pmin), np.percentile(x, pmax)
    return ((x - mi) / (ma - mi + eps)).astype(np.float32)


def norm_minmse(gt, x):
    """Reference -> 0.1-99.9 percentile normalisation; image -> least-squares affine fit to the reference."""
    gt = normalize(gt, 0.1, 99.9)
    x = x.astype(np.float32) - np.mean(x)
    gt = gt - np.mean(gt)
    scale = np.cov(x.flatten(), gt.flatten())[0, 1] / np.var(x.flatten())
    return gt, scale * x


def image_quality(reference, image):
    """SSIM, RMSE and PSNR of `image` against `reference`.

    RMSE is the true root mean squared error of the normalised images, so that
    PSNR = 20*log10(1/RMSE). The original notebook reported as "NRMSE" the square root
    of the mean ABSOLUTE error; it is returned here as `NRMSE_notebook` for reference only.
    """
    g, x = norm_minmse(reference, image)
    d = g - x
    return dict(
        SSIM=structural_similarity(g, x, data_range=1.0, gaussian_weights=True,
                                   use_sample_covariance=False, sigma=1.5),
        RMSE=float(np.sqrt(np.mean(d ** 2))),
        PSNR=float(peak_signal_noise_ratio(g, x, data_range=1.0)),
        NRMSE_notebook=float(np.sqrt(np.mean(np.abs(d)))),
    )
