"""Query real NASA/IPAC IRSA (2MASS, AllWISE) and MAST archival data around Pixel #01729887.

Exact Sky Coordinates (ICRS): RA 10h 36m 56.3s (159.234583 deg), Dec -58d 33m 56s (-58.565556 deg)
"""

from io import StringIO
from pathlib import Path
from urllib.parse import urlencode
from astropy.coordinates import SkyCoord
import astropy.units as u
import pandas as pd
import requests


RA_DEG = 159.234583
DEC_DEG = -58.565556
PIXEL_COORD = SkyCoord(ra=RA_DEG * u.deg, dec=DEC_DEG * u.deg, frame="icrs")
DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def query_irsa_tap(table_name: str, columns: str, radius_arcmin: float = 2.0, out_name: str = "") -> pd.DataFrame:
    """Query NASA/IPAC IRSA TAP directly and save real CSV results."""
    radius_deg = radius_arcmin / 60.0
    adql = (
        f"SELECT TOP 2000 {columns} FROM {table_name} "
        f"WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{RA_DEG},{DEC_DEG},{radius_deg:.6f}))"
    )
    url = "https://irsa.ipac.caltech.edu/TAP/sync?" + urlencode(
        {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql}
    )
    resp = requests.get(url, timeout=45)
    resp.raise_for_status()
    df = pd.read_csv(StringIO(resp.text))
    if not df.empty:
        coords = SkyCoord(ra=df["ra"].values * u.deg, dec=df["dec"].values * u.deg, frame="icrs")
        df["sep_arcsec"] = coords.separation(PIXEL_COORD).arcsec
        df = df.sort_values("sep_arcsec").reset_index(drop=True)
    out_path = DATA_DIR / out_name
    df.to_csv(out_path, index=False)
    print(f"[IRSA {table_name}] Saved {len(df)} real sources within {radius_arcmin}' -> {out_path.name}")
    return df


def query_mast_cone(radius_arcmin: float = 2.0) -> pd.DataFrame:
    """Query NASA MAST CAOM cone search with graceful timeout."""
    radius_deg = radius_arcmin / 60.0
    payload = {
        "service": "Mast.Caom.Cone",
        "params": {"ra": RA_DEG, "dec": DEC_DEG, "radius": radius_deg},
        "format": "json",
        "pagesize": 500,
    }
    try:
        resp = requests.post("https://mast.stsci.edu/api/v0/invoke", json=payload, timeout=30)
        resp.raise_for_status()
        data = resp.json().get("data", [])
        df = pd.DataFrame(data)
        out_path = DATA_DIR / "mast_observations_carina.csv"
        df.to_csv(out_path, index=False)
        print(f"[MAST] Saved {len(df)} real observations -> {out_path.name}")
        if not df.empty and "obs_collection" in df.columns:
            print(df["obs_collection"].value_counts().to_string())
        return df
    except Exception as exc:
        print(f"[MAST] Timed out / unavailable ({exc}); continuing with IRSA & Gaia data.")
        return pd.DataFrame()


if __name__ == "__main__":
    query_irsa_tap(
        "fp_psc",
        "designation,ra,dec,j_m,j_msigcom,h_m,h_msigcom,k_m,k_msigcom,ph_qual",
        radius_arcmin=2.0,
        out_name="irsa_2mass_carina.csv",
    )
    query_irsa_tap(
        "allwise_p3as_psd",
        "designation,ra,dec,w1mpro,w1sigmpro,w2mpro,w2sigmpro,w3mpro,w3sigmpro,w4mpro,w4sigmpro,cc_flags",
        radius_arcmin=2.0,
        out_name="irsa_allwise_carina.csv",
    )
    query_mast_cone(radius_arcmin=2.0)
