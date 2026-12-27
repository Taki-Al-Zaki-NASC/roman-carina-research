"""Final Visual Blink & Gaia DR3 Confirmation for Top ROMAN-ONLY Candidates.

Targets:
1. Block (9,7):  RA=158.94459 deg, Dec=-58.70947 deg (13.26-sigma)
2. Block (12,1): RA=158.36859 deg, Dec=-58.15348 deg (12.77-sigma)
"""

from io import BytesIO, StringIO
import math
from pathlib import Path
from urllib.parse import urlencode
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from astropy.wcs import WCS
import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import requests


OUT_DIR = Path(__file__).resolve().parent / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DZI_BASE = "https://your-pixel-in-roman.sciencecloud.nasa.gov/images/carina_FINAL_8bit_18Nov26_files/16"
TILE_SIZE = 256
OVERLAP = 1
ANCHOR_X, ANCHOR_Y = 24149, 19523
ANCHOR_RA, ANCHOR_DEC = 159.234583, -58.565556
PIXEL_SCALE_ARCSEC = 0.105

TARGETS = [
    ("Block (9,7) [13.26σ]", 158.94459, -58.70947),
    ("Block (12,1) [12.77σ]", 158.36859, -58.15348),
]


def radec_to_roman_xy(ra: float, dec: float) -> tuple[int, int]:
    scale_deg = PIXEL_SCALE_ARCSEC / 3600.0
    dx = (ANCHOR_RA - ra) * math.cos(math.radians(ANCHOR_DEC)) / scale_deg
    dy = (ANCHOR_DEC - dec) / scale_deg
    return int(round(ANCHOR_X + dx)), int(round(ANCHOR_Y + dy))


def fetch_roman_patch(cx: int, cy: int, half_px: int = 350) -> np.ndarray:
    c0, c1 = (cx - half_px) // TILE_SIZE, (cx + half_px) // TILE_SIZE
    r0, r1 = (cy - half_px) // TILE_SIZE, (cy + half_px) // TILE_SIZE
    canvas = np.zeros(((r1 - r0 + 1) * TILE_SIZE, (c1 - c0 + 1) * TILE_SIZE, 3), dtype=np.uint8)
    for r in range(r0, r1 + 1):
        for c in range(c0, c1 + 1):
            resp = requests.get(f"{DZI_BASE}/{c}_{r}.jpeg", timeout=15)
            if resp.status_code == 200:
                tile = np.array(Image.open(BytesIO(resp.content)).convert("RGB"))
                x_off = OVERLAP if c > 0 else 0
                y_off = OVERLAP if r > 0 else 0
                crop = tile[y_off : y_off + TILE_SIZE, x_off : x_off + TILE_SIZE]
                yy, xx = (r - r0) * TILE_SIZE, (c - c0) * TILE_SIZE
                canvas[yy : yy + crop.shape[0], xx : xx + crop.shape[1]] = crop
    lx, ly = cx - c0 * TILE_SIZE, cy - r0 * TILE_SIZE
    return canvas[max(0, ly - half_px) : ly + half_px, max(0, lx - half_px) : lx + half_px]


def query_gaia_nearest(ra: float, dec: float, radius_arcsec: float = 10.0) -> tuple[float, float]:
    r_deg = radius_arcsec / 3600.0
    adql = (
        f"SELECT TOP 5 source_id, ra, dec, phot_g_mean_mag FROM gaiadr3.gaia_source "
        f"WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra},{dec},{r_deg:.6f}))"
    )
    url = "https://gea.esac.esa.int/tap-server/tap/sync?" + urlencode(
        {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql}
    )
    resp = requests.get(url, timeout=20)
    resp.raise_for_status()
    df = pd.read_csv(StringIO(resp.text))
    if df.empty:
        return 999.0, float("nan")
    target = SkyCoord(ra=ra * u.deg, dec=dec * u.deg)
    coords = SkyCoord(ra=df["ra"].values * u.deg, dec=df["dec"].values * u.deg)
    seps = coords.separation(target).arcsec
    idx = int(np.argmin(seps))
    return float(seps[idx]), float(df.iloc[idx]["phot_g_mean_mag"])


def run_blink() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 9), dpi=140)
    for row_idx, (label, ra, dec) in enumerate(TARGETS):
        try:
            g_sep, g_mag = query_gaia_nearest(ra, dec, radius_arcsec=10.0)
        except Exception as e:
            g_sep, g_mag = -1.0, float("nan")
            print(f"{label} Gaia err: {e}")

        print(f"{label} -> Nearest Gaia DR3 within 10\": sep={g_sep:.2f}\" (G={g_mag})")

        # 2MASS-K 90" x 90" cutout (150x150 px at 0.6"/px)
        sv_url = f"https://skyview.gsfc.nasa.gov/current/cgi/runquery.pl?Position={ra},{dec}&Survey=2MASS-K&Pixels=150&Size=0.025&Return=FITS"
        r_sv = requests.get(sv_url, timeout=25)
        with fits.open(BytesIO(r_sv.content)) as hdul:
            k_data = hdul[0].data.astype(np.float64)
        _, med, std = sigma_clipped_stats(k_data, sigma=3.0)
        k_vis = np.arcsinh((k_data - med) / max(3.0 * std, 1e-12))

        cx, cy = radec_to_roman_xy(ra, dec)
        roman_patch = fetch_roman_patch(cx, cy, half_px=400)

        ax_k = axes[row_idx, 0]
        ax_k.imshow(k_vis, origin="lower", cmap="gray")
        ax_k.add_patch(plt.Circle((75, 75), 8.3, fill=False, edgecolor="#22c55e", linewidth=1.5))
        ax_k.set_title(f"{label} — 2MASS K (2000)", fontsize=10)
        ax_k.set_xticks([])
        ax_k.set_yticks([])

        ax_r = axes[row_idx, 1]
        ax_r.imshow(roman_patch)
        ax_r.add_patch(plt.Circle((roman_patch.shape[1] // 2, roman_patch.shape[0] // 2), 45, fill=False, edgecolor="#22c55e", linewidth=1.5))
        ax_r.set_title(f"{label} — NASA Roman (Oct 2026) | Gaia sep={g_sep:.1f}\"", fontsize=10)
        ax_r.set_xticks([])
        ax_r.set_yticks([])

    plt.tight_layout()
    out_fig = OUT_DIR / "final_confirmation_blink.png"
    plt.savefig(out_fig)
    print(f"Saved visual blink confirmation -> {out_fig}")


if __name__ == "__main__":
    run_blink()
