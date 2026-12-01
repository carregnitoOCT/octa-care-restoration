"""Image-quality evaluation (SSIM, RMSE, PSNR) of source, restored and conventionally
filtered images against the six-frame averaged reference.

Conventional filters (Gaussian, median, BM3D) are tuned on development pairs by
maximising mean PSNR against the reference, then applied to the testing source images.

Usage:
    python evaluation/image_quality.py --data-root data --out results
"""
import argparse, json, os, sys
import numpy as np, pandas as pd, bm3d
from scipy import ndimage, stats
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(__file__))
from common import development_pairs, testing_items, image_quality

FILTERS = {
    "Gaussian": (lambda x, s: ndimage.gaussian_filter(x, s), [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5]),
    "Median": (lambda x, k: ndimage.median_filter(x, size=int(k)), [3, 5, 7]),
    "BM3D": (lambda x, s: bm3d.bm3d(x / 255., sigma_psd=s).astype(np.float32) * 255., [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4]),
}


def paired_ci(a, b):
    d = np.asarray(b) - np.asarray(a); n = len(d); m = d.mean()
    h = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
    return m, m - h, m + h, stats.ttest_rel(b, a).pvalue


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--n-dev", type=int, default=12, help="development pairs used to tune the filters")
    ap.add_argument("--params", default=None, help="JSON with filter parameters; skips tuning")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    best, tuning = {}, []
    if a.params:
        best = json.load(open(a.params))
    dev = [] if a.params else development_pairs(a.data_root, a.n_dev)
    for name, (f, grid) in ({} if a.params else FILTERS).items():
        for prm in grid:
            v = Parallel(n_jobs=-1)(delayed(lambda s, r: image_quality(r, f(s, prm))["PSNR"])(s, r) for s, r in dev)
            tuning.append(dict(filter=name, param=prm, dev_mean_PSNR=float(np.mean(v))))
        best[name] = max((t for t in tuning if t["filter"] == name), key=lambda t: t["dev_mean_PSNR"])["param"]
    if tuning:
        pd.DataFrame(tuning).to_csv(f"{a.out}/filter_tuning.csv", index=False)
    json.dump(best, open(f"{a.out}/filter_params.json", "w"), indent=1)
    print("Selected filter parameters:", best)

    def one(i, sub, s, r, p):
        rows = []
        for m, img in [("Source", s), ("Restored", p)] + [(n, FILTERS[n][0](s, best[n])) for n in FILTERS]:
            q = image_quality(r, img); q.update(id=i, subset=sub, method=m); rows.append(q)
        return rows

    res = Parallel(n_jobs=-1)(delayed(one)(*t) for t in testing_items(a.data_root))
    df = pd.DataFrame([x for r in res for x in r])
    df.to_csv(f"{a.out}/image_quality_per_image.csv", index=False)

    lines = []
    for grp, g in [("all", df)] + ([] if df.subset.nunique() == 1 else list(df.groupby("subset"))):
        for met in ["SSIM", "RMSE", "PSNR"]:
            w = g.pivot(index="id", columns="method", values=met)
            for k in ["Restored", "Gaussian", "Median", "BM3D"]:
                m, lo, hi, p = paired_ci(w["Source"], w[k])
                lines.append(dict(group=grp, metric=met, comparison=f"{k} - Source", n=len(w),
                                  mean_first=w["Source"].mean(), mean_second=w[k].mean(), diff=m, ci_low=lo, ci_high=hi, p=p))
            for k in ["Gaussian", "Median", "BM3D"]:
                m, lo, hi, p = paired_ci(w[k], w["Restored"])
                lines.append(dict(group=grp, metric=met, comparison=f"Restored - {k}", n=len(w),
                                  mean_first=w[k].mean(), mean_second=w["Restored"].mean(), diff=m, ci_low=lo, ci_high=hi, p=p))
    pd.DataFrame(lines).to_csv(f"{a.out}/image_quality_summary.csv", index=False)
    print(f"Results written to {a.out}/")


if __name__ == "__main__":
    main()
