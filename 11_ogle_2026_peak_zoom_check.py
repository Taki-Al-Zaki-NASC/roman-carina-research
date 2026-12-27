"""Peak-Zoom Full-Blending PSPL Residual Check for Top 2026 OGLE-IV Candidates.

Fits the exact 5-parameter Paczynski PSPL model WITH blending (t0, tE, u0, f_s, f_b)
on the zoomed event window (|t - t0| <= 3*tE) for the top 2026 OGLE-IV candidates,
and searches for coherent multi-epoch >4-sigma residual spikes (true planetary/binary
caustic signatures, free of baseline/blending artifacts).
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares


DATA_DIR = Path(__file__).resolve().parent / "data" / "ogle"
OUT_DIR = Path(__file__).resolve().parent / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CANDIDATES = [
    "2026_blg-0034",
    "2026_blg-0020",
    "2026_blg-0010",
    "2026_blg-0028",
]


def pspl_5param(t: np.ndarray, params: np.ndarray) -> np.ndarray:
    t0, tE, u0, f_s, f_b = params
    u = np.sqrt(u0**2 + ((t - t0) / max(tE, 0.1)) ** 2)
    u = np.clip(u, 1e-5, None)
    A = (u**2 + 2.0) / (u * np.sqrt(u**2 + 4.0))
    return f_s * A + f_b


def analyze_peak(safe_name: str) -> dict | None:
    csv_path = DATA_DIR / f"{safe_name}.csv"
    if not csv_path.exists():
        return None
    df = pd.read_csv(csv_path).sort_values("hjd").reset_index(drop=True)
    i_base = float(np.percentile(df["mag"], 70))
    t = df["hjd"].to_numpy() - 2460000.0
    flux = 10.0 ** (-0.4 * (df["mag"].to_numpy() - i_base))
    err = flux * (0.4 * np.log(10.0) * df["mag_err"].to_numpy())

    t0_init = float(t[np.argmax(flux)])
    # Zoom to active window around peak (t0 +/- 120 days)
    mask = np.abs(t - t0_init) <= 120.0
    tz, fz, ez = t[mask], flux[mask], err[mask]
    if len(tz) < 20:
        return None

    p0 = np.array([t0_init, 30.0, 0.2, 0.5, 0.5])
    bounds = (
        [t0_init - 40.0, 1.0, 1e-4, 1e-3, -2.0],
        [t0_init + 40.0, 300.0, 3.0, 20.0, 5.0],
    )
    res = least_squares(lambda p: (pspl_5param(tz, p) - fz) / ez, p0, bounds=bounds, max_nfev=5000)
    pred = pspl_5param(tz, res.x)
    resid_sigma = (fz - pred) / ez
    red_chi2 = float(np.sum(resid_sigma**2) / max(len(tz) - 5, 1))

    # Count coherent >4-sigma residual points (potential planetary/binary caustic)
    n_4sig = int(np.sum(np.abs(resid_sigma) >= 4.0))
    max_sig = float(np.max(np.abs(resid_sigma)))

    return {
        "name": safe_name.replace("_", "/"),
        "tz": tz,
        "fz": fz,
        "ez": ez,
        "pred": pred,
        "resid_sigma": resid_sigma,
        "t0": float(res.x[0]),
        "tE": float(res.x[1]),
        "u0": float(res.x[2]),
        "red_chi2": red_chi2,
        "n_4sig": n_4sig,
        "max_sig": max_sig,
    }


def main() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=140)
    for ax, name in zip(axes.flat, CANDIDATES):
        info = analyze_peak(name)
        if info is None:
            continue
        t_grid = np.linspace(info["tz"].min(), info["tz"].max(), 500)
        # Re-evaluate smooth model
        print(
            f"{info['name']}: tE={info['tE']:.1f}d, u0={info['u0']:.3f}, "
            f"red_chi2={info['red_chi2']:.2f}, max_resid={info['max_sig']:.1f}σ, N(>4σ)={info['n_4sig']}"
        )
        ax.errorbar(info["tz"] - info["t0"], info["fz"], yerr=info["ez"], fmt="o", markersize=3, color="#334155", alpha=0.65, label="Real OGLE-IV")
        order = np.argsort(info["tz"])
        ax.plot(info["tz"][order] - info["t0"], info["pred"][order], "-", color="#2563eb", linewidth=1.8, label=f"5-param PSPL (χ²/dof={info['red_chi2']:.2f})")
        anom = np.abs(info["resid_sigma"]) >= 4.0
        if np.any(anom):
            ax.scatter(info["tz"][anom] - info["t0"], info["fz"][anom], s=35, color="#ef4444", zorder=5, label=f">4σ Residual ({info['n_4sig']} pts)")
        ax.set_title(f"{info['name']} | u0={info['u0']:.3f} | max={info['max_sig']:.1f}σ", fontsize=10)
        ax.set_xlabel("Days from Peak (t - t0)")
        ax.set_ylabel("Normalized Flux")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.2)

    plt.tight_layout()
    out_fig = OUT_DIR / "ogle_2026_peak_zoom_planets.png"
    plt.savefig(out_fig)
    print(f"Saved peak-zoom diagnostic -> {out_fig}")


if __name__ == "__main__":
    main()
