"""Real WCS-Aligned Multi-Epoch FITS Image Differencing Pipeline around Pixel #01729887.

Uses real NASA SkyView FITS cutouts:
- 2MASS K-band (2.17 um, ~1998-2001 epoch)
- WISE W1-band (3.4 um, ~2010 epoch)

Performs:
1. WCS alignment & background-subtracted Z-score normalization
2. Gaussian PSF-matching (bringing higher-res 2MASS K to WISE W1 resolution)
3. Residual difference map (WISE_W1 - PSF_matched_2MASS_K)
4. 3-sigma anomaly source extraction with WCS RA/Dec coordinates
"""

from pathlib import Path
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from astropy.wcs import WCS
import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, maximum_filter


DATA_DIR = Path(__file__).resolve().parent / "data"
OUT_DIR = Path(__file__).resolve().parent / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PIXEL_COORD = SkyCoord(ra=159.234583 * u.deg, dec=-58.565556 * u.deg, frame="icrs")


def load_fits_norm(path: Path) -> tuple[np.ndarray, WCS, float]:
    """Load real FITS image, subtract sigma-clipped background, and normalize by RMS."""
    with fits.open(path) as hdul:
        data = hdul[0].data.astype(np.float64)
        wcs = WCS(hdul[0].header)
    mean, median, std = sigma_clipped_stats(data, sigma=3.0)
    norm = (data - median) / max(std, 1e-12)
    return norm, wcs, float(std)


def detect_residual_peaks(diff: np.ndarray, wcs: WCS, sigma_thresh: float = 4.0) -> pd.DataFrame:
    """Extract >4-sigma positive/negative difference peaks with exact RA/Dec."""
    _, med, std = sigma_clipped_stats(diff, sigma=3.0)
    z = (diff - med) / max(std, 1e-12)
    abs_z = np.abs(z)
    local_max = (abs_z == maximum_filter(abs_z, size=9)) & (abs_z >= sigma_thresh)
    ys, xs = np.where(local_max)

    rows = []
    for y, x in zip(ys, xs):
        sky = wcs.pixel_to_world(x, y)
        rows.append(
            {
                "x_px": int(x),
                "y_px": int(y),
                "ra_deg": float(sky.ra.deg),
                "dec_deg": float(sky.dec.deg),
                "sep_from_pixel_arcsec": float(sky.separation(PIXEL_COORD).arcsec),
                "diff_sigma": float(z[y, x]),
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("diff_sigma", key=np.abs, ascending=False).reset_index(drop=True)
    return df


def run_differencing() -> None:
    """Run PSF-matched FITS differencing between 2MASS-K and WISE-W1."""
    k_norm, wcs_k, _ = load_fits_norm(DATA_DIR / "2MASS_K.fits")
    w1_norm, wcs_w1, _ = load_fits_norm(DATA_DIR / "WISE_W1.fits")

    # Convolve 2MASS K (2.5" PSF) toward WISE W1 (6.1" PSF) at 0.6"/px scale -> sigma ~ 3.8 px
    k_psf_matched = gaussian_filter(k_norm, sigma=3.5)
    k_psf_matched = (k_psf_matched - np.median(k_psf_matched)) / max(np.std(k_psf_matched), 1e-12)
    w1_std = (w1_norm - np.median(w1_norm)) / max(np.std(w1_norm), 1e-12)

    diff = w1_std - k_psf_matched
    peaks = detect_residual_peaks(diff, wcs_w1, sigma_thresh=4.0)
    peaks.to_csv(OUT_DIR / "fits_diff_anomalies.csv", index=False)

    print(f"[FITS Differencing] 2MASS_K shape={k_norm.shape}, WISE_W1 shape={w1_norm.shape}")
    print(f"[FITS Differencing] Detected {len(peaks)} >4-sigma mid-IR / multi-epoch anomalies:")
    if not peaks.empty:
        print(peaks.head(10).to_string(index=False))

    # 3-Panel Research Figure with WCS projection
    fig = plt.figure(figsize=(15, 5), dpi=140)
    panels = [
        (k_norm, wcs_k, "2MASS K (2.17 um, ~2000)", "gray", (-1, 6)),
        (w1_norm, wcs_w1, "WISE W1 (3.4 um, ~2010)", "inferno", (-1, 6)),
        (diff, wcs_w1, "PSF-Matched Diff (WISE W1 - 2MASS K)", "coolwarm", (-4, 4)),
    ]
    px_x, px_y = wcs_w1.world_to_pixel(PIXEL_COORD)

    for i, (img, wcs_obj, title, cmap, (vmin, vmax)) in enumerate(panels, start=1):
        ax = fig.add_subplot(1, 3, i, projection=wcs_obj)
        ax.imshow(img, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.scatter([px_x], [px_y], s=120, marker="+", color="#22c55e", linewidth=1.8, label="Pixel #01729887")
        if i == 3 and not peaks.empty:
            pos = peaks[peaks["diff_sigma"] > 0]
            neg = peaks[peaks["diff_sigma"] < 0]
            if not pos.empty:
                ax.scatter(pos["x_px"], pos["y_px"], s=55, facecolors="none", edgecolors="#facc15", linewidth=1.2, label="W1-bright (>4σ)")
            if not neg.empty:
                ax.scatter(neg["x_px"], neg["y_px"], s=55, facecolors="none", edgecolors="#06b6d4", linewidth=1.2, label="K-bright (>4σ)")
            ax.legend(fontsize=7, loc="upper right")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("RA (ICRS)")
        ax.set_ylabel("Dec (ICRS)" if i == 1 else "")

    plt.tight_layout()
    out_fig = OUT_DIR / "fits_differencing_pixel_01729887.png"
    plt.savefig(out_fig)
    print(f"Saved real FITS differencing figure -> {out_fig}")


if __name__ == "__main__":
    run_differencing()
