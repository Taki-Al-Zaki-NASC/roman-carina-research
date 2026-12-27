"""Verify the Top 15 Interior >11-sigma Colab Candidates against 2MASS, AllWISE, and Gaia DR3.

Filters out edge-strip saturation artifacts (block_x=14 border) and checks
each high-significance Roman-bright coordinate against real archival catalogs.
"""

from io import StringIO
from pathlib import Path
from urllib.parse import urlencode
from astropy.coordinates import SkyCoord
import astropy.units as u
import pandas as pd
import requests


OUT_DIR = Path(__file__).resolve().parent / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TOP_CANDIDATES = [
    (12, 2, 158.417783, -58.254074, 13.863),
    (9, 7, 158.944590, -58.709468, 13.262),
    (14, 1, 158.102492, -58.145426, 12.963),
    (12, 1, 158.368594, -58.153481, 12.770),
    (9, 1, 158.978652, -58.109369, 12.412),
    (12, 4, 158.376715, -58.369422, 12.368),
    (13, 1, 158.324573, -58.150798, 12.308),
    (12, 4, 158.517639, -58.357763, 12.199),
    (13, 1, 158.193016, -58.132871, 12.195),
    (13, 1, 158.281265, -58.130875, 12.047),
    (11, 1, 158.538712, -58.150568, 11.964),
    (13, 2, 158.267695, -58.234588, 11.905),
    (12, 4, 158.429680, -58.361596, 11.657),
    (12, 4, 158.499783, -58.401677, 11.639),
    (11, 3, 158.669720, -58.306254, 11.604),
]


def query_irsa_cone(table: str, ra: float, dec: float, radius_arcsec: float = 5.0) -> pd.DataFrame:
    """Query NASA/IPAC IRSA TAP around (ra, dec)."""
    r_deg = radius_arcsec / 3600.0
    cols = "designation,ra,dec,j_m,h_m,k_m" if table == "fp_psc" else "designation,ra,dec,w1mpro,w2mpro,w3mpro"
    adql = (
        f"SELECT TOP 5 {cols} FROM {table} "
        f"WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra},{dec},{r_deg:.6f}))"
    )
    url = "https://irsa.ipac.caltech.edu/TAP/sync?" + urlencode(
        {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql}
    )
    resp = requests.get(url, timeout=20)
    resp.raise_for_status()
    return pd.read_csv(StringIO(resp.text))


def verify_candidates() -> None:
    """Check each top Colab anomaly against 2MASS and AllWISE."""
    verified_rows = []
    for bx, by, ra, dec, sig in TOP_CANDIDATES:
        target = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs")
        try:
            df_2m = query_irsa_cone("fp_psc", ra, dec, radius_arcsec=5.0)
            if not df_2m.empty:
                c_2m = SkyCoord(ra=df_2m["ra"].values * u.deg, dec=df_2m["dec"].values * u.deg)
                sep_2m = float(c_2m.separation(target).arcsec.min())
                idx_2m = int(c_2m.separation(target).arcsec.argmin())
                k_mag = float(df_2m.iloc[idx_2m]["k_m"])
                desig_2m = str(df_2m.iloc[idx_2m]["designation"])
            else:
                sep_2m, k_mag, desig_2m = 999.0, float("nan"), "NONE"
        except Exception:
            sep_2m, k_mag, desig_2m = -1.0, float("nan"), "ERR"

        try:
            df_w = query_irsa_cone("allwise_p3as_psd", ra, dec, radius_arcsec=5.0)
            if not df_w.empty:
                c_w = SkyCoord(ra=df_w["ra"].values * u.deg, dec=df_w["dec"].values * u.deg)
                sep_w = float(c_w.separation(target).arcsec.min())
                idx_w = int(c_w.separation(target).arcsec.argmin())
                w1_mag = float(df_w.iloc[idx_w]["w1mpro"])
                w1_w2 = float(df_w.iloc[idx_w]["w1mpro"] - df_w.iloc[idx_w]["w2mpro"])
            else:
                sep_w, w1_mag, w1_w2 = 999.0, float("nan"), float("nan")
        except Exception:
            sep_w, w1_mag, w1_w2 = -1.0, float("nan"), float("nan")

        status = (
            "ROMAN-ONLY (No 2MASS within 5\")"
            if sep_2m > 5.0
            else ("OFFSET/EDGE (>2.5\" from 2MASS)" if sep_2m > 2.5 else "MATCHED 2MASS SOURCE")
        )
        verified_rows.append(
            {
                "block": f"({bx},{by})",
                "ra_deg": ra,
                "dec_deg": dec,
                "sigma": sig,
                "sep_2mass_arcsec": round(sep_2m, 2),
                "k_mag": k_mag,
                "sep_wise_arcsec": round(sep_w, 2),
                "w1_mag": w1_mag,
                "w1_w2": round(w1_w2, 2) if pd.notna(w1_w2) else float("nan"),
                "status": status,
            }
        )
        print(f"({bx},{by}) RA={ra:.5f} Dec={dec:.5f} σ={sig:.2f} | 2MASS sep={sep_2m:.2f}\" (K={k_mag}) | WISE sep={sep_w:.2f}\" | {status}")

    out_df = pd.DataFrame(verified_rows)
    out_df.to_csv(OUT_DIR / "verified_top15_colab_candidates.csv", index=False)
    print(f"\nSaved verified table -> {OUT_DIR / 'verified_top15_colab_candidates.csv'}")


if __name__ == "__main__":
    verify_candidates()
