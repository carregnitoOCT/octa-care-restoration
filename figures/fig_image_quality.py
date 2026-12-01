"""Box plots of SSIM, RMSE and PSNR per method (Figure 3).
Usage: python figures/fig_image_quality.py --out results"""
import argparse
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results"); a = ap.parse_args()
df = pd.read_csv(f"{a.out}/image_quality_per_image.csv")
order = ["Source", "Median", "BM3D", "Gaussian", "Restored"]
labels = ["Source", "Median", "BM3D", "Gaussian", "Restored"]
col = {"Source": "#6b6b6b", "Median": "#a9a9a9", "BM3D": "#a9a9a9", "Gaussian": "#a9a9a9", "Restored": "#1f5fa8"}
mets = [("SSIM", "a   SSIM (higher is better)", True), ("RMSE", "b   RMSE (lower is better)", False), ("PSNR", "c   PSNR, dB (higher is better)", True)]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.0), constrained_layout=True)
rng = np.random.default_rng(0)
for ax, (m, title, up) in zip(axes, mets):
    w = df.pivot(index="id", columns="method", values=m)[order]
    x = np.arange(len(order))
    jit = rng.uniform(-0.12, 0.12, size=len(w))
    for k in range(len(w)):
        ax.plot(x + jit[k], w.iloc[k].values, color="#d0d0d0", lw=0.5, zorder=1)
    for j, meth in enumerate(order):
        ax.boxplot(w[meth], positions=[j], widths=0.5, showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor="white", edgecolor=col[meth], lw=1.2),
                   medianprops=dict(color=col[meth], lw=2), whiskerprops=dict(color=col[meth], lw=1),
                   capprops=dict(color=col[meth], lw=1), zorder=2)
        ax.scatter(j + jit, w[meth], s=9, color=col[meth], zorder=3, linewidths=0)
    ax.set_xticks(x, labels, fontsize=7.5, rotation=35, ha="right")
    ax.set_title(title, fontsize=8.5, loc="left", fontweight="bold")
    ax.grid(axis="y", color="#eeeeee", lw=0.6); ax.set_axisbelow(True)
fig.savefig(f"{a.out}/figure_image_quality.png", dpi=300)
fig.savefig(f"{a.out}/figure_image_quality.tif", dpi=600)
