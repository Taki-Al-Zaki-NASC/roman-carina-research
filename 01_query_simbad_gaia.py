"""Query real SIMBAD and Gaia DR3 archival data around Roman Pixel #01729887.

Exact Sky Coordinates (ICRS): RA 10h 36m 56.3s, Dec -58d 33m 56s
"""

from pathlib import Path
from astropy.coordinates import SkyCoord
import astropy.units as u
from astroquery.simbad import Simbad
from astroquery.gaia import Gaia
import pandas as pd


PIXEL_COORD = SkyCoord("10h36m56.3s", "-58d33m56s", frame="icrs")
DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def query_simbad(radius_arcmin: float = 4.0) -> pd.DataFrame:
    """Query SIMBAD objects around Pixel #01729887 using CfA or CDS TAP."""
    import pyvo

    radius_deg = radius_arcmin / 60.0
    adql = f"""
    SELECT TOP 500
        main_id, ra, dec, otype, sp_type
    FROM basic
    WHERE 1 = CONTAINS(
        POINT('ICRS', ra, dec),
        CIRCLE('ICRS', {PIXEL_COORD.ra.deg:.6f}, {PIXEL_COORD.dec.deg:.6f}, {radius_deg:.6f})
    )
    """
    for tap_url in [
        "https://simbad.harvard.edu/simbad/sim-tap",
        "https://simbad.cds.unistra.fr/simbad/sim-tap",
    ]:
        try:
            tap = pyvo.dal.TAPService(tap_url)
            df = tap.search(adql).to_table().to_pandas()
            if len(df) > 0:
                coords = SkyCoord(ra=df["ra"].values * u.deg, dec=df["dec"].values * u.deg, frame="icrs")
                df["sep_arcsec"] = coords.separation(PIXEL_COORD).arcsec
                df = df.sort_values("sep_arcsec").reset_index(drop=True)
                out_path = DATA_DIR / "simbad_carina_pixel.csv"
                df.to_csv(out_path, index=False)
                print(f"[SIMBAD] Saved {len(df)} real objects within {radius_arcmin}' from {tap_url}")
                return df
        except Exception as exc:
            print(f"[SIMBAD] Mirror {tap_url} failed: {exc}")

    print("[SIMBAD] All TAP mirrors failed.")
    return pd.DataFrame()


def query_gaia_dr3(radius_arcmin: float = 2.0) -> pd.DataFrame:
    """Query Gaia DR3 astrometry & photometry around Pixel #01729887."""
    radius_deg = radius_arcmin / 60.0
    adql = f"""
    SELECT TOP 1000
        source_id, ra, dec, parallax, parallax_error,
        pmra, pmdec, phot_g_mean_mag, phot_bp_mean_mag, phot_rp_mean_mag,
        bp_rp, ruwe, astrometric_excess_noise
    FROM gaiadr3.gaia_source
    WHERE 1 = CONTAINS(
        POINT('ICRS', ra, dec),
        CIRCLE('ICRS', {PIXEL_COORD.ra.deg:.6f}, {PIXEL_COORD.dec.deg:.6f}, {radius_deg:.6f})
    )
    """
    job = Gaia.launch_job_async(adql)
    df = job.get_results().to_pandas()
    if len(df) > 0:
        coords = SkyCoord(ra=df["ra"].values * u.deg, dec=df["dec"].values * u.deg, frame="icrs")
        df["sep_arcsec"] = coords.separation(PIXEL_COORD).arcsec
        df = df.sort_values("sep_arcsec").reset_index(drop=True)

    out_path = DATA_DIR / "gaia_dr3_carina_pixel.csv"
    df.to_csv(out_path, index=False)
    print(f"[Gaia DR3] Saved {len(df)} real stars within {radius_arcmin}' to {out_path}")
    return df


if __name__ == "__main__":
    print(f"Target Pixel #01729887 -> RA={PIXEL_COORD.ra.deg:.6f} deg, Dec={PIXEL_COORD.dec.deg:.6f} deg")
    simbad_df = query_simbad(radius_arcmin=4.0)
    if not simbad_df.empty:
        print("\nTop 15 Nearest SIMBAD Objects:")
        cols = [c for c in ["main_id", "otype", "sep_arcsec", "sp_type", "J", "H", "K"] if c in simbad_df.columns]
        print(simbad_df[cols].head(15).to_string(index=False))

    gaia_df = query_gaia_dr3(radius_arcmin=2.0)
    if not gaia_df.empty:
        print("\nTop 10 Nearest Gaia DR3 Sources:")
        cols = ["source_id", "sep_arcsec", "parallax", "pmra", "pmdec", "phot_g_mean_mag", "bp_rp", "ruwe"]
        print(gaia_df[cols].head(10).to_string(index=False))
