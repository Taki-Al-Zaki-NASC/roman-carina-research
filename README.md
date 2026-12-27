# Roman Carina & Galactic Bulge Time-Domain Analysis Pipeline

Archival cross-matching, multi-epoch FITS image differencing, and differentiable gravitational microlensing light-curve modeling built around public datasets from the Nancy Grace Roman Space Telescope, ESA Gaia DR3, NASA/IPAC IRSA (2MASS, AllWISE), OGLE-IV, and KMTNet.

## Scope

This repository implements two independent observational workflows:

1. **Carina Nebula Multi-Epoch & Multi-Wavelength Analysis** (`RA 10h 36m 56.3s, Dec -58d 33m 56s` and full `45,680 x 28,406` mosaic):
   - Cone-search ingestion from Gaia DR3, 2MASS (`fp_psc`), and AllWISE (`allwise_p3as_psd`).
   - Near- and mid-infrared YSO candidate selection following Koenig & Leisawitz (2014) color cuts and K-band extinction estimation (`A_K = 1.82 * E(H - K)`).
   - PSF-matched, `arcsinh`-stretched image differencing between NASA Roman (Oct 2026 DeepZoom tiles) and archival 2MASS-K (epoch ~2000) and WISE-W1 (epoch ~2010) FITS cutouts.
   - A block-wise (`12 x 12` tiles per block, 150 blocks total) PyTorch GPU notebook (`Roman_Full_Carina_45680x28406_Colab.ipynb`) for full-mosaic scanning.

2. **Galactic Bulge Gravitational Microlensing Anomaly Detection**:
   - Batch-parallel differentiable Paczynski (1986) point-source point-lens (PSPL) fitting and localized caustic perturbation scoring (`Delta-chi^2`) in PyTorch (`06_pytorch_microlensing_solver.py`).
   - Automated ingestion of live OGLE-IV Early Warning System (`phot.dat`) light curves (`08_ogle_galactic_bulge_hunter.py`), followed by 5-parameter PSPL fitting with blending (`t0, tE, u0, f_s, f_b`) and KMTNet cross-checking (`11_ogle_2026_peak_zoom_check.py`, `12_kmtnet_crosscheck_blg0010.py`).

## Repository Structure

| File | Purpose |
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

## Verification & Observed Limitations

- **8-bit JPEG Saturation & Diffraction Spikes:** The public Roman Carina DeepZoom tiles are 8-bit color-stretched JPEGs. Visual blink inspection (`10_visual_blink_confirm.py`) of the top `>12-sigma` full-mosaic candidates (`Block (9,7)` at `13.26-sigma` and `Block (12,1)` at `12.77-sigma`) confirmed that these peaks correspond to 12-pointed mirror diffraction spikes and minor outer-block WCS drift rather than new astrophysical transients. Quantitative photometry requires linear 32-bit calibrated FITS products from MAST.
- **KMTNet Cross-Check (`OGLE-2026-BLG-0010`):** Peak-zoom residual analysis of `2026/blg-0010` flagged post-peak outliers (`max = 24.7-sigma`). Cross-matching at `0.02"` separation with `KMT-2026-BLG-0006` showed an official KMTNet classification of `clear` (`tE = 55.75 d`, `u0 = 0.562`), ruling out a planetary caustic and attributing the OGLE residuals to single-site seeing/systematics.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # or .\.venv\Scripts\activate on Windows
pip install -r requirements.txt
```

## License

Copyright (c) 2026 Taki Al Zaki. All rights reserved.
