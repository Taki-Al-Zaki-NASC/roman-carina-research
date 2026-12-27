"""Real 2026 Roman vs. 2000 2MASS-K Multi-Epoch Image Differencing around Pixel #01729887.

Downloads the official NASA DeepZoom full-resolution (Level 16, 0.11"/px) tiles
from your-pixel-in-roman.sciencecloud.nasa.gov centered on:
  Pixel #1,729,887 -> (x=24149, y=19523) of 45680 x 28406
  Sky: RA 10h 36m 56.3s (159.234583 deg), Dec -58d 33m 56s (-58.565556 deg)

Stitches the 7x7 tile mosaic (~1792 x 1792 px), aligns it to 2MASS_K.fits WCS
(testing 0/90/180/270 deg + flip orientation via normalized cross-correlation),
and runs PSF-matched image differencing (Roman 2026 - 2MASS 2000) to detect
real 26-year variables, eruptive YSOs, or moving structures!
"""

from io import BytesIO
from pathlib import Path
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord
import astropy.units as u
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import requests
from scipy.ndimage import gaussian_filter, maximum_filter


DATA_DIR = Path(__file__).resolve().parent / "data"
OUT_DIR = Path(__file__).resolve().parent / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DZI_BASE = "https://your-pixel-in-roman.sciencecloud.nasa.gov/images/carina_FINAL_8bit_18Nov26_files/16"
TILE_SIZE = 256
OVERLAP = 1
PIXEL_X, PIXEL_Y = 24149, 19523
PIXEL_COORD = SkyCoord(ra=159.234583 * u.deg, dec=-58.565556 * u.deg, frame="icrs")


def fetch_roman_2026_mosaic(half_tiles: int = 3) -> tuple[np.ndarray, int, int]:
    """Download and stitch (2*half_tiles+1)^2 official NASA Roman tiles around Pixel #01729887."""
    c_center = PIXEL_X // TILE_SIZE
    r_center = PIXEL_Y // TILE_SIZE
    cols = range(c_center - half_tiles, c_center + half_tiles + 1)
    rows = range(r_center - half_tiles, r_center + half_tiles + 1)

    grid_w = len(cols) * TILE_SIZE
    grid_h = len(rows) * TILE_SIZE
    canvas = np.zeros((grid_h, grid_w, 3), dtype=np.uint8)

    session = requests.Session()
    for ri, r in enumerate(rows):
        for ci, c in enumerate(cols):
            url = f"{DZI_BASE}/{c}_{r}.jpeg"
            resp = session.get(url, timeout=20)
            resp.raise_for_status()
            tile = np.array(Image.open(BytesIO(resp.content)).convert("RGB"))
            # Trim 1px DeepZoom overlap on interior edges
            x_off = OVERLAP if c > 0 else 0
            y_off = OVERLAP if r > 0 else 0
            crop = tile[y_off : y_off + TILE_SIZE, x_off : x_off + TILE_SIZE]
            y0, x0 = ri * TILE_SIZE, ci * TILE_SIZE
            canvas[y0 : y0 + crop.shape[0], x0 : x0 + crop.shape[1]] = crop

    px_in_canvas_x = PIXEL_X - cols.start * TILE_SIZE
    px_in_canvas_y = PIXEL_Y - rows.start * TILE_SIZE
    Image.fromarray(canvas).save(DATA_DIR / "roman_2026_pixel_01729887_fullres.png")
    print(f"[Roman 2026] Stitched {len(cols)}x{len(rows)} tiles -> {canvas.shape}, Pixel at ({px_in_canvas_x}, {px_in_canvas_y})")
    return canvas, px_in_canvas_x, px_in_canvas_y


def run_2026_vs_2000_diff() -> None:
    """Align Roman 2026 full-res cutout to 2MASS_K.fits (2000) and detect >4-sigma changes."""
    roman_rgb, px_x, px_y = fetch_roman_2026_mosaic(half_tiles=3)
    # Use luminance / red+IR channel of Roman 2026
    roman_gray = roman_rgb.mean(axis=2).astype(np.float64)

    with fits.open(DATA_DIR / "2MASS_K.fits") as hdul:
        k_data = hdul[0].data.astype(np.float64)
        wcs_k = WCS(hdul[0].header)

    # 2MASS_K.fits is 300x300 at 0.05 deg = 180 arcsec -> 0.6 arcsec/px
    # Roman mosaic is ~0.11 arcsec/px (1792 px = 197 arcsec).
    # Crop Roman around (px_x, px_y) to 180 arcsec (~1636 px) and downsample to 300x300
    roman_scale = 0.11  # arcsec/px
    half_roman_px = int((90.0 / roman_scale))  # 90" radius = 180" box -> ~818 px
    y1, y2 = max(0, px_y - half_roman_px), min(roman_gray.shape[0], px_y + half_roman_px)
    x1, x2 = max(0, px_x - half_roman_px), min(roman_gray.shape[1], px_x + half_roman_px)
    roman_crop = roman_gray[y1:y2, x1:x2]

    # Note: FITS origin='lower' (North up, East left) vs image origin='upper' -> flip vertically first
    roman_flipped = np.flipud(roman_crop)
    roman_300 = cv2.resize(roman_flipped, (300, 300), interpolation=cv2.INTER_AREA)

    # Apply arcsinh stretch to linear 2MASS_K.fits so dynamic range matches Roman's 8-bit stretch
    _, med_k, std_k = sigma_clipped_stats(k_data, sigma=3.0)
    k_asinh = np.arcsinh((k_data - med_k) / max(3.0 * std_k, 1e-12))
    _, med_ka, std_ka = sigma_clipped_stats(k_asinh, sigma=3.0)
    k_norm = (k_asinh - med_ka) / max(std_ka, 1e-12)

    best_corr = -1e9
    best_img = roman_300
    best_tag = "none"
    for k_rot in range(4):
        for do_flip in [False, True]:
            cand = np.rot90(roman_300, k_rot)
            if do_flip:
                cand = np.fliplr(cand)
            cand_blur = gaussian_filter(cand, sigma=2.5)
            c_n = (cand_blur - np.median(cand_blur)) / max(np.std(cand_blur), 1e-12)
            corr = float(np.mean(c_n * np.clip(k_norm, -2, 8)))
            if corr > best_corr:
                best_corr = corr
                best_img = cand
                best_tag = f"rot90={k_rot}, flip={do_flip}"

    print(f"[Alignment] Best 2026-to-2000 orientation: {best_tag} (NCC={best_corr:.4f})")

    # PSF-match Roman 2026 down to 2MASS K (~2.5" PSF -> sigma ~ 1.8 px at 0.6"/px)
    roman_psf = gaussian_filter(best_img, sigma=1.8)
    _, med_r, std_r = sigma_clipped_stats(roman_psf, sigma=3.0)
    r_norm = (roman_psf - med_r) / max(std_r, 1e-12)

    diff = r_norm - k_norm
    _, med_d, std_d = sigma_clipped_stats(diff, sigma=3.0)
    z_diff = (diff - med_d) / max(std_d, 1e-12)

    abs_z = np.abs(z_diff)
    peaks_mask = (abs_z == maximum_filter(abs_z, size=9)) & (abs_z >= 5.0)
    ys, xs = np.where(peaks_mask)
    rows = []
    for y, x in zip(ys, xs):
        sky = wcs_k.pixel_to_world(x, y)
        rows.append(
            {
                "x_px": int(x),
                "y_px": int(y),
                "ra_deg": float(sky.ra.deg),
                "dec_deg": float(sky.dec.deg),
                "sep_arcsec": float(sky.separation(PIXEL_COORD).arcsec),
                "sigma_2026_minus_2000": float(z_diff[y, x]),
            }
        )
    peaks_df = pd.DataFrame(rows).sort_values("sigma_2026_minus_2000", key=np.abs, ascending=False) if rows else pd.DataFrame()
    peaks_df.to_csv(OUT_DIR / "roman_2026_vs_2mass_2000_anomalies.csv", index=False)
    print(f"[2026 vs 2000 Diff] Found {len(peaks_df)} >5-sigma difference candidates:")
    if not peaks_df.empty:
        print(peaks_df.head(12).to_string(index=False))

    # Plot 3-panel 2000 vs 2026 comparison
    fig = plt.figure(figsize=(15, 5), dpi=140)
    px_k_x, px_k_y = wcs_k.world_to_pixel(PIXEL_COORD)
    panels = [
        (k_norm, "2MASS K (~2000 Epoch)", "gray", (-1, 6)),
        (r_norm, "NASA Roman (Oct 2026 Epoch)", "magma", (-1, 6)),
        (z_diff, "26-Year Diff (Roman 2026 - 2MASS 2000)", "coolwarm", (-5, 5)),
    ]
    for i, (img, title, cmap, (vmin, vmax)) in enumerate(panels, start=1):
        ax = fig.add_subplot(1, 3, i, projection=wcs_k)
        ax.imshow(img, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.scatter([px_k_x], [px_k_y], s=120, marker="+", color="#22c55e", linewidth=1.8, label="Pixel #01729887")
        if i == 3 and not peaks_df.empty:
            top = peaks_df.head(15)
            ax.scatter(top["x_px"], top["y_px"], s=55, facecolors="none", edgecolors="#facc15", linewidth=1.1, label=">5σ Change/Excess")
            ax.legend(fontsize=7, loc="upper right")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("RA (ICRS)")
        ax.set_ylabel("Dec (ICRS)" if i == 1 else "")

    plt.tight_layout()
    out_fig = OUT_DIR / "roman_2026_vs_2mass_2000_diff.png"
    plt.savefig(out_fig)
    print(f"Saved 2026 vs 2000 diff figure -> {out_fig}")


if __name__ == "__main__":
    run_2026_vs_2000_diff()
