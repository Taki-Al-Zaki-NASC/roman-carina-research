# Roman Carina & Galactic Bulge Time-Domain Analysis Pipeline

[![JOSS status](https://joss.theoj.org/papers/380668df00b627b4234e1e9611cb2b7b/status.svg)](https://joss.theoj.org/papers/380668df00b627b4234e1e9611cb2b7b)

Multi-epoch FITS image differencing, infrared catalog cross-matching, and differentiable gravitational microlensing modeling built on public datasets from the Nancy Grace Roman Space Telescope, ESA Gaia DR3, NASA/IPAC IRSA (2MASS, AllWISE), OGLE-IV, and KMTNet.

## Overview

This project investigates two observational workflows using reproducible Python and PyTorch pipelines:

1. **Carina Nebula Multi-Epoch & Multi-Wavelength Survey**
   - **Targeted Region:** Centered on Roman pixel `#01729887` (`RA 10h 36m 56.3s, Dec -58d 33m 56s`, `x = 24,149, y = 19,523`), located `0.92 ly` from the ATLASGAL cold dust clump `AGAL G286.153-00.146`.
   - **Catalog Cross-Match:** Queries Gaia DR3 (`367` sources), 2MASS `fp_psc` (`213` sources), and AllWISE `allwise_p3as_psd` (`80` sources) within `2.0'`, applying Koenig & Leisawitz (2014) infrared color cuts (`25` YSO / embedded NIR-excess candidates; median `A_K = 0.79 mag`, max `A_K = 4.39 mag`).
   - **Full-Mosaic GPU Differencing (`45,680 x 28,406`):** Streams all `19,869` DeepZoom tiles (`179 x 111` grid at `0.11"/px`) in `150` RAM-safe `12 x 12` blocks on Google Colab T4 GPU, applies `arcsinh` dynamic-range matching and Gaussian PSF convolution, and compares against NASA SkyView 2MASS-K FITS cutouts.

2. **Galactic Bulge Gravitational Microlensing Anomaly Detection**
   - **Differentiable Physics Engine:** Implements batch-parallel Paczynski (1986) point-source point-lens (PSPL) fitting and localized caustic perturbation scoring (`Delta-chi^2`) in PyTorch (`06_pytorch_microlensing_solver.py`).
   - **Live 2026 OGLE-IV Scan & KMTNet Verification:** Downloads real-time `phot.dat` light curves from the OGLE-IV Early Warning System (`50` of `929` live 2026 events scanned), fits a 5-parameter PSPL model with blending (`t0, tE, u0, f_s, f_b`), and cross-checks residual outliers against KMTNet.

---

## Key Visual Diagnostics

### 1. Carina Nebula NIR Color-Color & Extinction Analysis (`2'` around `#01729887`)
![NIR Color-Color and Sky Map](outputs/carina_pixel_01729887_analysis.png)

### 2. Multi-Epoch FITS Differencing (`2MASS K ~2000` vs `NASA Roman Oct 2026`)
![2MASS vs Roman 2026 Differencing](outputs/roman_2026_vs_2mass_2000_diff.png)

### 3. Visual Blink Verification of Top Full-Mosaic Candidates
Visual inspection of the highest-significance `>12-sigma` full-mosaic peaks (`Block (9,7)` at `13.26-sigma` and `Block (12,1)` at `12.77-sigma`) confirms that both detections arise from Roman's 12-pointed mirror diffraction spikes and minor outer-block WCS drift rather than new astrophysical transients.

![Visual Blink Confirmation](outputs/final_confirmation_blink.png)

### 4. 2026 OGLE-IV Peak-Zoom Fitting & KMTNet Cross-Check
Peak-zoom 5-parameter PSPL fitting with blending across top 2026 OGLE-IV candidates (`2026/blg-0034`, `2026/blg-0020`, `2026/blg-0010`, `2026/blg-0028`). Cross-matching `2026/blg-0010` (`max = 24.7-sigma`) at `0.02"` separation with `KMT-2026-BLG-0006` confirmed an official KMTNet classification of `clear` (`tE = 55.75 d`, `u0 = 0.562`), ruling out a planetary caustic.

![2026 OGLE Peak Zoom](outputs/ogle_2026_peak_zoom_planets.png)

---

## Quickstart

```bash
git clone https://github.com/Taki-Al-Zaki-NASC/roman-carina-research.git
cd roman-carina-research
python -m venv .venv
source .venv/bin/activate  # Windows: .\.venv\Scripts\activate
pip install -r requirements.txt
```

Run the core workflows:

```bash
# 1. Catalog queries & NIR cross-match around Pixel #01729887
python 01_query_simbad_gaia.py
python 02_query_mast_irsa.py
python 03_crossmatch_yso_extinction.py

# 2. Local Roman (2026) vs 2MASS-K (2000) differencing
python 07_roman_2026_vs_2mass_wise.py

# 3. Live 2026 OGLE-IV Galactic Bulge scan & peak-zoom check
python 08_ogle_galactic_bulge_hunter.py
python 11_ogle_2026_peak_zoom_check.py
python 12_kmtnet_crosscheck_blg0010.py
```

For full-mosaic (`45,680 x 28,406`) GPU execution, upload `Roman_Full_Carina_45680x28406_Colab.ipynb` to Google Colab with a `T4 GPU` runtime.

---

## Repository Structure

| File | Description |
| :--- | :--- |
| `01_query_simbad_gaia.py` | Gaia DR3 and SIMBAD TAP cone queries around `RA 159.234583, Dec -58.565556`. |
| `02_query_mast_irsa.py` | Direct IRSA TAP queries (`fp_psc`, `allwise_p3as_psd`) and MAST CAOM lookup. |
| `03_crossmatch_yso_extinction.py` | 2MASS-AllWISE-Gaia cross-matching, YSO classification, and NIR diagnostic plots. |
| `04_roman_microlensing_fitter.py` | Wang & Chen (2019) Roman WFI extinction ratios and PSPL fitting utilities. |
| `05_image_differencing_pipeline.py` | Gaussian PSF-matched FITS differencing (`WISE W1 - 2MASS K`). |
| `06_pytorch_microlensing_solver.py` | PyTorch autograd batch PSPL and caustic anomaly solver. |
| `07_roman_2026_vs_2mass_wise.py` | DeepZoom Roman (2026) tile stitching, NCC alignment, and `arcsinh` 2MASS-K differencing. |
| `08_ogle_galactic_bulge_hunter.py` | Live OGLE-IV 2026 photometry downloader and `Delta-chi^2` ranking. |
| `09_verify_colab_candidates.py` | Automated 2MASS and AllWISE counterpart checks for high-sigma Colab detections. |
| `10_visual_blink_confirm.py` | Gaia DR3 cone check and side-by-side 2MASS/Roman visual blink verification. |
| `11_ogle_2026_peak_zoom_check.py` | 5-parameter PSPL fit with blending and residual outlier extraction. |
| `12_kmtnet_crosscheck_blg0010.py` | Coordinate cross-match and classification check against KMTNet 2026. |
| `Roman_Full_Carina_45680x28406_Colab.ipynb` | Standalone Colab notebook for full `45,680 x 28,406` mosaic differencing. |
| `outputs/` | Generated CSV catalogs and diagnostic plots. |

## Limitations & Data Notes

- Public Roman DeepZoom tiles are 8-bit color-stretched JPEGs; bright stars saturate at `255`, so quantitative transient photometry requires calibrated 32-bit FITS files from MAST.
- `12_kmtnet_crosscheck_blg0010.py` relies on KMTNet's live 2026 HTML table structure; changes to upstream KASI formatting may require regex updates.

## License

Copyright (c) 2026 Taki Al Zaki. All rights reserved.
