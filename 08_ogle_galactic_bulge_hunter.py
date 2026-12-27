"""Real OGLE-IV Galactic Bulge Microlensing & Planetary Anomaly Hunter.

Fetches live real-time microlensing photometry (phot.dat) from the official
OGLE-IV Early Warning System (https://ogle.astrouw.edu.pl/ogle4/ews/ews.html),
converts I-band magnitudes to normalized flux, and runs the PyTorch
differentiable PSPL vs. Planetary Caustic solver (Delta-chi^2 ranking).
"""

from pathlib import Path
import importlib.util
import re
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests


DATA_DIR = Path(__file__).resolve().parent / "data" / "ogle"
OUT_DIR = Path(__file__).resolve().parent / "outputs"
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Import 06_pytorch_microlensing_solver.py cleanly
spec = importlib.util.spec_from_file_location(
    "ml_solver", Path(__file__).resolve().parent / "06_pytorch_microlensing_solver.py"
)
ml_solver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ml_solver)


EWS_INDEX = "https://ogle.astrouw.edu.pl/ogle4/ews/2026/ews.html"
EWS_DATA_BASE = "https://ogle.astrouw.edu.pl/ogle4/ews"


def fetch_ogle_event_ids(limit: int = 50) -> list[str]:
    """Parse real 2026 OGLE-IV EWS event IDs (e.g. '2026/blg-0001') from the live index."""
    html = requests.get(EWS_INDEX, timeout=20).text
    matches = [m.lower() for m in re.findall(r"(blg-\d{4})", html, re.I)]
    unique_ids = [f"2026/{m}" for m in dict.fromkeys(matches)]
    print(f"[OGLE-IV 2026 EWS] Found {len(unique_ids)} live 2026 Galactic Bulge events; scanning top {limit}...")
    return unique_ids[:limit]


def download_ogle_phot(event_id: str) -> pd.DataFrame:
    """Download real OGLE-IV phot.dat (HJD, I_mag, I_err, seeing, sky)."""
    url = f"{EWS_DATA_BASE}/data/{event_id}/phot.dat"
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()
    rows = []
    for line in resp.text.splitlines():
        parts = line.split()
        if len(parts) >= 3:
            try:
                hjd = float(parts[0])
                mag = float(parts[1])
                err = float(parts[2])
                if 10.0 < mag < 22.5 and 0.0 < err < 0.5:
                    rows.append((hjd, mag, err))
            except ValueError:
                continue
    df = pd.DataFrame(rows, columns=["hjd", "mag", "mag_err"])
    if not df.empty:
        safe_name = event_id.replace("/", "_")
        df.to_csv(DATA_DIR / f"{safe_name}.csv", index=False)
    return df


def run_ogle_hunt(limit: int = 20) -> None:
    """Download real OGLE-IV light curves and rank by PyTorch planetary Delta-chi^2."""
    event_ids = fetch_ogle_event_ids(limit=limit)
    results = []
    best_event = None
    best_dchi2 = -1.0

    for eid in event_ids:
        try:
            df = download_ogle_phot(eid)
            if len(df) < 40:
                continue
            # Convert I-band mag -> normalized linear flux relative to baseline (faintest 30%)
            i_base = float(np.percentile(df["mag"], 70))
            flux = 10.0 ** (-0.4 * (df["mag"].to_numpy() - i_base))
            flux_err = flux * (0.4 * np.log(10.0) * df["mag_err"].to_numpy())
            t = df["hjd"].to_numpy() - 2460000.0

            fit = ml_solver.detect_planetary_anomaly_torch(t, flux, flux_err, steps=300)
            fit["event_id"] = eid
            fit["n_epochs"] = len(df)
            fit["peak_amp"] = float(np.max(flux))
            results.append(fit)

            if fit["delta_chi2"] > best_dchi2:
                best_dchi2 = fit["delta_chi2"]
                best_event = (eid, t, flux, flux_err, fit)
            print(f"  {eid} (N={len(df)}): tE={fit['tE_days']:.1f}d, u0={fit['u0']:.3f}, Delta-chi2={fit['delta_chi2']:.1f}")
        except Exception as exc:
            print(f"  {eid} skipped: {exc}")

    if not results:
        print("No valid OGLE light curves processed.")
        return

    res_df = pd.DataFrame(results).sort_values("delta_chi2", ascending=False).reset_index(drop=True)
    res_df.to_csv(OUT_DIR / "ogle_2026_planetary_anomaly_ranking.csv", index=False)
    print("\nTop 2026 OGLE Galactic Bulge Planetary/Binary Anomaly Candidates (by Delta-chi^2):")
    print(res_df[["event_id", "n_epochs", "tE_days", "u0", "chi2_pspl", "chi2_planet", "delta_chi2"]].head(10).to_string(index=False))

    # Plot the top anomaly event
    if best_event is not None:
        eid, t, flux, flux_err, fit = best_event
        import torch
        t_grid = np.linspace(t.min(), t.max(), 800)
        t_g_t = torch.tensor(t_grid, device=ml_solver.DEVICE, dtype=torch.float64)
        with torch.no_grad():
            f_pspl = ml_solver.pspl_magnification_torch(
                t_g_t,
                torch.tensor(fit["t0"], device=ml_solver.DEVICE, dtype=torch.float64),
                torch.log(torch.tensor(fit["tE_days"], device=ml_solver.DEVICE, dtype=torch.float64)),
                torch.tensor(fit["u0"], device=ml_solver.DEVICE, dtype=torch.float64),
            ).cpu().numpy()
            f_planet = ml_solver.planetary_bump_model_torch(
                t_g_t,
                torch.tensor(fit["t0"], device=ml_solver.DEVICE, dtype=torch.float64),
                torch.log(torch.tensor(fit["tE_days"], device=ml_solver.DEVICE, dtype=torch.float64)),
                torch.tensor(fit["u0"], device=ml_solver.DEVICE, dtype=torch.float64),
                torch.tensor(fit["t_planet_anomaly"], device=ml_solver.DEVICE, dtype=torch.float64),
                torch.log(torch.tensor(max(fit["dt_planet_days"], 0.05), device=ml_solver.DEVICE, dtype=torch.float64)),
                torch.tensor(fit["anomaly_amp"], device=ml_solver.DEVICE, dtype=torch.float64),
            ).cpu().numpy()

        fig, ax = plt.subplots(figsize=(10, 5), dpi=140)
        ax.errorbar(t, flux, yerr=flux_err, fmt="o", markersize=3, color="#334155", alpha=0.6, label=f"Real OGLE-IV Data ({eid})")
        ax.plot(t_grid, f_pspl, "--", color="#3b82f6", linewidth=1.6, label=f"Single-Lens PSPL (chi2={fit['chi2_pspl']:.1f})")
        ax.plot(t_grid, f_planet, "-", color="#ef4444", linewidth=2.0, label=f"PSPL + Anomaly (Delta-chi2={fit['delta_chi2']:.1f})")
        ax.set_xlabel("HJD - 2460000 [days]")
        ax.set_ylabel("Normalized Flux")
        ax.set_title(f"Real OGLE-IV Galactic Bulge Microlensing Anomaly: {eid}")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
        plt.tight_layout()
        out_fig = OUT_DIR / "ogle_2026_top_anomaly_fit.png"
        plt.savefig(out_fig)
        print(f"\nSaved top 2026 OGLE anomaly plot -> {out_fig}")


if __name__ == "__main__":
    run_ogle_hunt(limit=50)
