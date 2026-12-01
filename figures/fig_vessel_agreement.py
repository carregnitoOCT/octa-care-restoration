"""Vessel-agreement figure (Figure 5 / Supplementary Fig. S5): for each case, full 6 x 6 mm
images and a magnified view centred on the fovea for Source, Reference and Restored, plus
pixel-wise vessel-agreement maps (green = both; red = only in the second image of the pair;
blue = only in the first image of the pair).

Usage:
    python figures/fig_vessel_agreement.py --data-root data --cases 006,008,011 --out results/figure5
"""
import argparse, os, sys
import numpy as np, cv2, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "segmentation"))
import octa_analisis_completo as oc  # noqa: E402

CFG = oc.Config()
GREEN, RED, BLUE = (0, 200, 0), (220, 0, 0), (0, 120, 220)


def read(p): return cv2.imread(p, cv2.IMREAD_ANYDEPTH | cv2.IMREAD_ANYCOLOR)


def disp(raw):
    g = oc._a_8bit_gris(raw)
    return oc.normalizar_contraste(g, CFG.contraste_percentil_bajo, CFG.contraste_percentil_alto)


def seg(g): return oc.segmentar_vasos(oc.preprocesar(g, CFG), CFG)


def agree(ref, comp):
    out = np.zeros(ref.shape + (3,), np.uint8)
    out[ref & comp] = GREEN; out[ref & ~comp] = RED; out[~ref & comp] = BLUE
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--cases", required=True, help="comma-separated image ids, e.g. 006,008,011")
    ap.add_argument("--first-case-number", type=int, default=1)
    ap.add_argument("--out", default="results/figure_vessel_agreement")
    ap.add_argument("--zoom-px", type=int, default=160, help="side of the magnified view in pixels")
    a = ap.parse_args()
    t = os.path.join(a.data_root, "testing")
    cases = a.cases.split(",")
    cols = ["Source", "Reference", "Restored", "Source vs\nReference", "Restored vs\nReference", "Restored vs\nSource"]
    n = len(cases); W = 180; panel = W / 6.3; H = panel * 2 * n + 22
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))
    gs = fig.add_gridspec(2 * n, 6, left=0.06, right=0.995, top=1 - 9 / H, bottom=13 / H, wspace=0.03, hspace=0.06)
    for k, cid in enumerate(cases):
        imgs = [disp(read(f"{t}/{d}/{cid}.tif")) for d in ("source", "reference", "restored")]
        M = [seg(g) for g in imgs]
        maps = [agree(M[1], M[0]), agree(M[1], M[2]), agree(M[0], M[2])]
        fx, fy = oc.detectar_fovea_auto(imgs[1], CFG)
        size = imgs[0].shape[0]; h = a.zoom_px // 2
        x0 = int(np.clip(fx - h, 0, size - 2 * h)); y0 = int(np.clip(fy - h, 0, size - 2 * h))
        px_per_mm = size / 6.0
        for j, im in enumerate(imgs + maps):
            for r, crop in enumerate([False, True]):
                ax = fig.add_subplot(gs[2 * k + r, j])
                img = im[y0:y0 + 2 * h, x0:x0 + 2 * h] if crop else im
                ax.imshow(img, cmap="gray" if img.ndim == 2 else None, vmin=0, vmax=255, interpolation="nearest")
                ax.set_xticks([]); ax.set_yticks([])
                for s in ax.spines.values(): s.set_linewidth(0.4)
                if not crop:
                    ax.add_patch(Rectangle((x0, y0), 2 * h, 2 * h, fill=False, ec="#ffd400", lw=0.7))
                    if j == 0:
                        ax.plot([size - 18 - px_per_mm, size - 18], [size - 20, size - 20], color="white", lw=1.6)
                    if k == 0:
                        ax.set_title(cols[j], fontsize=7, pad=3)
                if j == 0:
                    ax.set_ylabel("magnified" if crop else f"Case {a.first_case_number + k}\n6 × 6 mm", fontsize=6.5)
    fig.legend(handles=[Patch(color=np.array(GREEN) / 255, label="Vessel in both images"),
                        Patch(color=np.array(RED) / 255, label="Vessel only in the second image of the pair (missed)"),
                        Patch(color=np.array(BLUE) / 255, label="Vessel only in the first image of the pair (additional)")],
               loc="lower center", ncol=3, fontsize=6.5, frameon=False, handlelength=1.2, bbox_to_anchor=(0.53, 0.0))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out + ".tif", dpi=600); fig.savefig(a.out + ".png", dpi=200)


if __name__ == "__main__":
    main()
