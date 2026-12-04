# Deep-learning restoration of single-acquisition OCTA images (superficial capillary plexus)

Code accompanying the manuscript:

> Carreño E, *et al.* Development of a Deep Learning-Based Image Restoration Algorithm for the
> Superficial Capillary Plexus in Optical Coherence Tomography Angiography. *Scientific Reports* (under review).

The repository contains the training configuration of the restoration model, the evaluation
code used for all image-quality and vascular-fidelity results, and the scripts that generate
the corresponding figures. No patient images are included.

## Contents

| Folder | File | Purpose |
| --- | --- | --- |
| `training/` | `CARE_2D_ZeroCostDL4Mic.ipynb` | ZeroCostDL4Mic CARE 2D notebook used to train the model and generate restored images (Google Colab) |
| | `care2d_config.json` | Model and training configuration (2D residual U-Net, depth 3, 32 initial filters, kernel 5, Laplace loss, 100 epochs, batch size 16, initial learning rate 4 × 10⁻⁴, ReduceLROnPlateau factor 0.5 / patience 10) |
| | `weights_best.h5` | Trained weights (checkpoint with the lowest validation loss, epoch 27) |
| `evaluation/` | `common.py` | Data loading; intensity normalisation and SSIM/RMSE/PSNR exactly as in the ZeroCostDL4Mic quality-control module |
| | `image_quality.py` | SSIM, RMSE and PSNR of source, restored and conventionally filtered images (Gaussian, median, BM3D) against the reference; filter parameters tuned on development pairs |
| | `vascular.py` | Vessel density, vessel length density, fractal dimension, and Dice/Jaccard agreement with the reference |
| `segmentation/` | `octa_analisis_completo.py` | Conventional vessel segmentation (rolling-ball background subtraction, CLAHE, median filtering, Sato vesselness, hysteresis thresholding), vessel density and FAZ detection, applied identically to every image |
| | `octa_dice_jaccard.py` | Dice/Jaccard and colour-coded agreement maps between previously generated vessel masks |
| `figures/` | `fig_image_quality.py` | Box plots of SSIM, RMSE and PSNR per method (Figure 3) |
| | `fig_vessel_agreement.py` | Source/reference/restored images, magnified views and vessel-agreement maps (Figure 5, Supplementary Fig. S5) |

## Installation

Python 3.12 was used.

```bash
pip install -r requirements.txt
```

Training and inference were run in the ZeroCostDL4Mic CARE 2D notebook on Google Colab
(TensorFlow 2.20.0, CSBDeep 0.8.2). The evaluation code does not require TensorFlow.

## Data layout

Images are 8-bit, 500 × 500-pixel en face OCTA images of the superficial capillary plexus
(6 × 6 mm, CIRRUS 6000 AngioPlex), exported as TIFF. Source = single acquisition;
reference = registered average of six consecutive acquisitions (the source is the first of
the six); restored = model output.

```
data/
├── development/
│   ├── source/      001.tif ...
│   └── reference/   001.tif ...
└── testing/
    ├── source/      077.tif ...
    ├── reference/   077.tif ...
    ├── restored/    077.tif ...   (model output; 32-bit TIFF accepted)
    └── subsets.csv  optional, columns: id,subset
```

File names must match across folders. Patient images cannot be shared under the approved
ethics protocol; the code runs on any data organised in this way.

## Reproducing the results

```bash
# 1. Image quality (SSIM, RMSE, PSNR) and comparison with conventional filters
python evaluation/image_quality.py --data-root data --out results
#    (add --params results/filter_params.json to reuse previously tuned filter parameters)

# 2. Vascular fidelity (density, vessel length density, fractal dimension, Dice, Jaccard)
python evaluation/vascular.py --data-root data --out results

# 3. Figures
python figures/fig_image_quality.py --out results
python figures/fig_vessel_agreement.py --data-root data --cases 006,008,011 --out results/figure5
```

Outputs (per-image CSV files, summary tables with paired differences and 95% confidence
intervals, and figures) are written to `results/`.

## Notes on the metrics

* **Normalisation.** Following CSBDeep, the reference image is normalised to its
  0.1st–99.9th percentiles and the source, restored or filtered image is then affinely
  scaled to the reference by least squares before computing the metrics.
* **RMSE.** The ZeroCostDL4Mic quality-control module reports as "NRMSE" the square root of
  the mean *absolute* error. This repository reports the true root mean squared error of
  the normalised images (so that PSNR = 20·log10(1/RMSE)); the notebook quantity is kept in
  the output as `NRMSE_notebook` for comparison.
* **Conventional filters.** Gaussian σ, median kernel size and BM3D noise level are chosen
  as the values maximising mean PSNR against the reference in development pairs
  (`--n-dev`, default 12).

## Citation

If you use this code, please cite the article above and this software record
(DOI: 10.5281/zenodo.24757850). Citation metadata are provided in `CITATION.cff`.

## License

Released under the MIT License (see `LICENSE`). The ZeroCostDL4Mic notebook is distributed
under its own licence (https://github.com/HenriquesLab/ZeroCostDL4Mic).
