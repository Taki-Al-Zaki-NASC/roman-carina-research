"""Cross-match real Gaia DR3, 2MASS, AllWISE, and SIMBAD catalogs around Pixel #01729887.

Identifies:
1. Infrared-excess Young Stellar Object (YSO) candidates via Koenig & Leisawitz (2014) criteria
2. High-RUWE / astrometric anomaly stars (potential unresolved binaries or protoplanetary disks)
3. Sources closest to Pixel #01729887 and cold dust clump AGAL G286.153-00.146
4. Generates a real sky map & NIR/MIR color-color diagnostic plot
"""

from pathlib import Path
from astropy.coordinates import SkyCoord, match_coordinates_sky
import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PIXEL_COORD = SkyCoord("10h36m56.3s", "-58d33m56s", frame="icrs")
DATA_DIR = Path(__file__).resolve().parent / "data"
OUT_DIR = Path(__file__).resolve().parent / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_crossmatch() -> None:
    """Cross-match real archival catalogs and classify YSO/extinction candidates."""
    gaia = pd.read_csv(DATA_DIR / "gaia_dr3_carina_pixel.csv")
    twomass = pd.read_csv(DATA_DIR / "irsa_2mass_carina.csv")
    wise = pd.read_csv(DATA_DIR / "irsa_allwise_carina.csv")
    simbad_path = DATA_DIR / "simbad_carina_pixel.csv"
    simbad = pd.read_csv(simbad_path) if simbad_path.exists() else pd.DataFrame()

    print(f"Loaded real rows -> Gaia: {len(gaia)}, 2MASS: {len(twomass)}, AllWISE: {len(wise)}, SIMBAD: {len(simbad)}")

    # 1. Cross-match 2MASS with AllWISE (within 2.0 arcsec)
    c_2m = SkyCoord(ra=twomass["ra"].values * u.deg, dec=twomass["dec"].values * u.deg)
    c_wise = SkyCoord(ra=wise["ra"].values * u.deg, dec=wise["dec"].values * u.deg)
    idx_w, sep_w, _ = match_coordinates_sky(c_2m, c_wise)
    matched_mask = sep_w.arcsec <= 2.0

    xm = twomass.loc[matched_mask].copy().reset_index(drop=True)
    wise_matched = wise.iloc[idx_w[matched_mask]].reset_index(drop=True)
    xm["w1mpro"] = wise_matched["w1mpro"]
    xm["w2mpro"] = wise_matched["w2mpro"]
    xm["w3mpro"] = wise_matched["w3mpro"]
    xm["w4mpro"] = wise_matched["w4mpro"]
    xm["wise_sep_arcsec"] = sep_w.arcsec[matched_mask]

    # Compute NIR & MIR colors
    xm["J_H"] = xm["j_m"] - xm["h_m"]
    xm["H_K"] = xm["h_m"] - xm["k_m"]
    xm["W1_W2"] = xm["w1mpro"] - xm["w2mpro"]
    xm["W2_W3"] = xm["w2mpro"] - xm["w3mpro"]

    # Koenig & Leisawitz (2014) AllWISE YSO color criteria (simplified clean cut)
    class_i = (xm["W1_W2"] > 0.8) & (xm["W2_W3"] > 2.2)
    class_ii = (xm["W1_W2"] > 0.25) & (xm["W1_W2"] <= 0.8) & (xm["W2_W3"] > 1.0)
    nir_excess = (xm["H_K"] > 0.6) & (xm["J_H"] > 0.6)
    xm["yso_class"] = np.where(
        class_i, "Class I YSO Candidate",
        np.where(class_ii, "Class II YSO Candidate",
                 np.where(nir_excess, "NIR-Excess / Embedded Candidate", "Field / Main Sequence"))
    )

    # Cross-match with Gaia DR3 (within 1.5 arcsec)
    c_xm = SkyCoord(ra=xm["ra"].values * u.deg, dec=xm["dec"].values * u.deg)
    c_gaia = SkyCoord(ra=gaia["ra"].values * u.deg, dec=gaia["dec"].values * u.deg)
    idx_g, sep_g, _ = match_coordinates_sky(c_xm, c_gaia)
    in_gaia = sep_g.arcsec <= 1.5
    xm["gaia_source_id"] = np.where(in_gaia, gaia.iloc[idx_g]["source_id"].values, np.nan)
    xm["gaia_g_mag"] = np.where(in_gaia, gaia.iloc[idx_g]["phot_g_mean_mag"].values, np.nan)
    xm["gaia_ruwe"] = np.where(in_gaia, gaia.iloc[idx_g]["ruwe"].values, np.nan)
    xm["gaia_parallax"] = np.where(in_gaia, gaia.iloc[idx_g]["parallax"].values, np.nan)

    # Check if already in SIMBAD (within 2.5 arcsec)
    if not simbad.empty:
        c_sim = SkyCoord(ra=simbad["ra"].values * u.deg, dec=simbad["dec"].values * u.deg)
        idx_s, sep_s, _ = match_coordinates_sky(c_xm, c_sim)
        xm["in_simbad"] = sep_s.arcsec <= 2.5
        xm["simbad_id"] = np.where(xm["in_simbad"], simbad.iloc[idx_s]["main_id"].values, "")
        xm["simbad_otype"] = np.where(xm["in_simbad"], simbad.iloc[idx_s]["otype"].values, "")
    else:
        xm["in_simbad"] = False
        xm["simbad_id"] = ""
        xm["simbad_otype"] = ""

    xm.to_csv(OUT_DIR / "crossmatched_2mass_wise_simbad.csv", index=False)

    yso_cands = xm[xm["yso_class"] != "Field / Main Sequence"].copy()
    uncatalogued_yso = yso_cands[~yso_cands["in_simbad"]]
    print(f"\n[Cross-Match Results] Total 2MASS-AllWISE matches (<=2\"): {len(xm)}")
    print(f"  -> YSO / NIR-Excess Candidates found: {len(yso_cands)}")
    print(f"  -> NOT yet cataloged in SIMBAD (prime Roman follow-up targets!): {len(uncatalogued_yso)}")
    if not uncatalogued_yso.empty:
        cols = ["designation", "ra", "dec", "sep_arcsec", "j_m", "h_m", "k_m", "W1_W2", "W2_W3", "yso_class"]
        print("\nTop Uncatalogued YSO / NIR-Excess Candidates:")
        print(uncatalogued_yso[cols].head(10).to_string(index=False))

    # 2. High-RUWE Gaia DR3 stars (astrometric anomalies: binaries / circumstellar disks)
    high_ruwe = gaia[gaia["ruwe"] > 1.4].sort_values("ruwe", ascending=False)
    high_ruwe.to_csv(OUT_DIR / "gaia_high_ruwe_anomalies.csv", index=False)
    print(f"\n[Gaia DR3 Astrometry] High-RUWE (>1.4) anomaly stars within 2': {len(high_ruwe)}")

    # 3. Diagnostic Plot: Sky Map + NIR Color-Color Diagram
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), dpi=140)

    # Left: Sky Map centered on Pixel #01729887
    ax1 = axes[0]
    ax1.scatter(
        (gaia["ra"] - PIXEL_COORD.ra.deg) * 3600 * np.cos(PIXEL_COORD.dec.rad),
        (gaia["dec"] - PIXEL_COORD.dec.deg) * 3600,
        s=8, alpha=0.35, color="#6b7280", label=f"Gaia DR3 ({len(gaia)})"
    )
    if not yso_cands.empty:
        ax1.scatter(
            (yso_cands["ra"] - PIXEL_COORD.ra.deg) * 3600 * np.cos(PIXEL_COORD.dec.rad),
            (yso_cands["dec"] - PIXEL_COORD.dec.deg) * 3600,
            s=45, color="#ef4444", edgecolor="black", linewidth=0.6,
            label=f"YSO / NIR-Excess ({len(yso_cands)})", zorder=4
        )
    ax1.scatter([0], [0], s=140, marker="*", color="#7c3aed", edgecolor="black", label="Pixel #01729887", zorder=5)
    ax1.set_xlabel("ΔRA cos(Dec) [arcsec]")
    ax1.set_ylabel("ΔDec [arcsec]")
    ax1.set_title("Real Sky Map Around Pixel #01729887 (2' Radius)")
    ax1.invert_xaxis()
    ax1.legend(fontsize=8, loc="upper right")
    ax1.grid(alpha=0.2)

    # Right: 2MASS NIR Color-Color Diagram (H-K vs J-H)
    ax2 = axes[1]
    field = xm[xm["yso_class"] == "Field / Main Sequence"]
    ax2.scatter(field["H_K"], field["J_H"], s=14, alpha=0.5, color="#64748b", label="Field / MS")
    if not yso_cands.empty:
        ax2.scatter(yso_cands["H_K"], yso_cands["J_H"], s=45, color="#ef4444", edgecolor="black", linewidth=0.6, label="YSO / NIR-Excess")
    ax2.set_xlabel("H - K [mag]")
    ax2.set_ylabel("J - H [mag]")
    ax2.set_title("2MASS Near-IR Color-Color Diagram (Extinction & YSOs)")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.2)

    plt.tight_layout()
    plot_path = OUT_DIR / "carina_pixel_01729887_analysis.png"
    plt.savefig(plot_path)
    print(f"\nSaved real diagnostic plot to {plot_path}")


if __name__ == "__main__":
    run_crossmatch()
