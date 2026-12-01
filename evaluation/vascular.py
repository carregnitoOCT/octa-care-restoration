"""Vascular-fidelity analysis: vessel density, vessel length density, fractal dimension and
pixel-wise vessel agreement (Dice, Jaccard) with the reference, for source, restored and
conventionally filtered images. Vessel maps are produced with the conventional
segmentation in segmentation/octa_analisis_completo.py (rolling ball, CLAHE, median,
Sato vesselness, hysteresis), applied identically to every image.

Run evaluation/image_quality.py first (it writes the filter parameters).

Usage:
    python evaluation/vascular.py --data-root data --out results
"""
import argparse, json, os, sys
import numpy as np, pandas as pd, cv2, bm3d
from scipy import ndimage, stats
from joblib import Parallel, delayed
from skimage.morphology import skeletonize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "segmentation"))
import octa_analisis_completo as oc  # noqa: E402

CFG = oc.Config()


def read(p):
    return cv2.imread(p, cv2.IMREAD_ANYDEPTH | cv2.IMREAD_ANYCOLOR)


def segment(raw):
    g = oc._a_8bit_gris(raw)
    g = oc.normalizar_contraste(g, CFG.contraste_percentil_bajo, CFG.contraste_percentil_alto)
    return oc.segmentar_vasos(oc.preprocesar(g, CFG), CFG)


def vessel_length_density(m, fov_mm=6.0):
    """Skeleton length per unit area (mm^-1)."""
    return skeletonize(m).sum() * (fov_mm / m.shape[1]) / fov_mm ** 2


def fractal_dimension(m):
    """Box-counting dimension of the skeletonised vessel map."""
    z = skeletonize(m); sizes = 2 ** np.arange(1, 8); counts = []
    for s in sizes:
        h = z.shape[0] // s * s
        b = np.add.reduceat(np.add.reduceat(z[:h, :h], np.arange(0, h, s), axis=0), np.arange(0, h, s), axis=1)
        counts.append(np.count_nonzero(b))
    return np.polyfit(np.log(1 / sizes), np.log(counts), 1)[0]


def dice(a, b): return 2 * (a & b).sum() / (a.sum() + b.sum())
def jaccard(a, b): return (a & b).sum() / (a | b).sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    best = json.load(open(f"{a.out}/filter_params.json"))
    filt = {"Gaussian": lambda x: ndimage.gaussian_filter(x, best["Gaussian"]),
            "Median": lambda x: ndimage.median_filter(x, size=int(best["Median"])),
            "BM3D": lambda x: bm3d.bm3d(x / 255., sigma_psd=best["BM3D"]) * 255.}
    t = os.path.join(a.data_root, "testing")
    sub = {}
    if os.path.exists(f"{t}/subsets.csv"):
        d = pd.read_csv(f"{t}/subsets.csv", dtype=str); sub = dict(zip(d["id"], d["subset"]))
    ids = sorted(os.path.splitext(f)[0] for f in os.listdir(f"{t}/source") if f.endswith(".tif"))

    def one(i):
        src, ref, rest = (read(f"{t}/{k}/{i}.tif") for k in ("source", "reference", "restored"))
        srcf = (src if src.ndim == 2 else cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)).astype(np.float32)
        imgs = {"Source": src, "Reference": ref, "Restored": rest}
        imgs.update({k: np.clip(np.rint(f(srcf)), 0, 255).astype(np.uint8) for k, f in filt.items()})
        M = {k: segment(v) for k, v in imgs.items()}
        rows = []
        for k, m in M.items():
            r = dict(id=i, subset=sub.get(i, "all"), method=k, density=m.mean() * 100,
                     VLD=vessel_length_density(m), FD=fractal_dimension(m))
            if k != "Reference":
                r.update(dice=dice(m, M["Reference"]), jaccard=jaccard(m, M["Reference"]))
            rows.append(r)
        return rows

    df = pd.DataFrame([x for r in Parallel(n_jobs=-1)(delayed(one)(i) for i in ids) for x in r])
    df.to_csv(f"{a.out}/vascular_per_image.csv", index=False)

    out = []
    for met in ["density", "VLD", "FD"]:
        w = df.pivot(index="id", columns="method", values=met)
        for k in ["Source", "Restored", "Gaussian", "Median", "BM3D"]:
            b = w[k] - w["Reference"]; n = len(b); h = stats.t.ppf(.975, n - 1) * b.std(ddof=1) / np.sqrt(n)
            out.append(dict(metric=met, method=k, mean=w[k].mean(), sd=w[k].std(), bias=b.mean(),
                            bias_ci_low=b.mean() - h, bias_ci_high=b.mean() + h))
    pd.DataFrame(out).to_csv(f"{a.out}/vascular_summary.csv", index=False)
    print(df.groupby("method")[["density", "VLD", "FD", "dice", "jaccard"]].mean().round(4))


if __name__ == "__main__":
    main()
