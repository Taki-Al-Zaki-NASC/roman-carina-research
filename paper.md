---
title: 'roman-carina-research: Multi-Epoch Infrared Differencing and Differentiable Microlensing Pipeline'
tags:
  - Python
  - astronomy
  - astrophysics
  - gravitational microlensing
  - Nancy Grace Roman Space Telescope
  - PyTorch
authors:
  - name: Taki Al Zaki
    orcid: 0009-0001-0605-8348
    affiliation: 1
affiliations:
  - name: United Youth Forum of Science and Research (UYFSR), Dhaka, Bangladesh
    index: 1
date: 30 December 2026
bibliography: paper.bib
---

# Summary

`roman-carina-research` is an open-source Python and PyTorch toolkit for reproducible multi-epoch infrared image differencing, near-infrared (NIR) dust extinction analysis, and batch-parallel gravitational microlensing modeling across public survey archives. The package combines `Astropy`/`Astroquery` catalog cross-matching (`Gaia DR3`, `2MASS`, `AllWISE`) with a differentiable `PyTorch` Paczyński (1986) point-source point-lens (PSPL) and caustic-perturbation solver designed for high-cadence Galactic Bulge time-domain surveys such as `OGLE-IV`, `KMTNet`, and the Nancy Grace Roman Space Telescope.

# Statement of Need

Upcoming wide-field infrared time-domain surveys from the Nancy Grace Roman Space Telescope will deliver gigapixel-scale mosaics and millions of crowded-field light curves. Researchers and students working without institutional cluster allocations need lightweight, reproducible tooling that can:

1. Stream and difference gigapixel DeepZoom/FITS mosaics in RAM-bounded blocks against legacy infrared baselines (`2MASS-K`, `WISE W1`) while auditing false positives caused by diffraction spikes and astrometric drift.
2. Compute near-infrared extinction ratios across Roman WFI bandpasses (`F106`–`F213`) using empirical power-law dust laws [@Wang2019] and classify young stellar object (YSO) candidates via infrared color cuts [@Koenig2014].
3. Fit blended 5-parameter PSPL microlensing models [@Paczynski1986] in parallel batches using `PyTorch` autograd [@Paszke2019] and score localized caustic residuals ($\Delta\chi^2$) against public early-warning light curves.

`roman-carina-research` provides both a pip-installable library (`roman_carina`) and end-to-end diagnostic workflows validated on NASA Roman's `45,680 × 28,406` Carina Nebula mosaic and live 2026 `OGLE-IV` / `KMTNet` Galactic Bulge events.

# Software Architecture

The reusable core is packaged under `src/roman_carina/`:

- `roman_carina.extinction`: Implements Roman WFI effective wavelengths and Wang & Chen (2019) near-infrared extinction ratios (`roman_extinction_ratios()`).
- `roman_carina.microlensing`: Provides the exact analytical Paczyński PSPL flux model (`paczynski_magnification()`), a `SciPy` non-linear least-squares fitter (`fit_lightcurve_scipy()`), and `PyTorch` differentiable batch solvers (`pspl_magnification_torch()`, `planetary_bump_model_torch()`, `fit_batch_pspl_torch()`).

Automated unit tests (`tests/test_roman_carina.py`) verify extinction monotonicity, PSPL symmetry, parameter recovery on synthetic light curves, and caustic anomaly sensitivity on CPU/GPU via GitHub Actions CI.

# Acknowledgements

This work makes use of public datasets and services from the Nancy Grace Roman Space Telescope, ESA Gaia DR3, NASA/IPAC IRSA, NASA SkyView, OGLE-IV Early Warning System, and KMTNet, as well as the `Astropy` ecosystem [@Astropy2022].

# References
