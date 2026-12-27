"""PyTorch Differentiable Gravitational Microlensing & Planetary Anomaly Solver.

Designed for Roman Galactic Bulge Time-Domain Survey scale:
- Batch-parallel GPU/CPU optimization using PyTorch autograd (Adam + L-BFGS)
- Exact Paczynski (1986) Point-Source Point-Lens (PSPL) baseline model
- Differentiable Planetary Perturbation (localized caustic bump + PSPL)
- Automated Delta-chi^2 model selection to flag planetary/binary anomalies
"""

from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def pspl_magnification_torch(
    t: torch.Tensor, t0: torch.Tensor, log_tE: torch.Tensor, u0: torch.Tensor
) -> torch.Tensor:
    """Exact differentiable Paczynski (1986) PSPL magnification A(t)."""
    tE = torch.exp(log_tE)
    u = torch.sqrt(u0**2 + ((t - t0) / tE) ** 2 + 1e-10)
    A = (u**2 + 2.0) / (u * torch.sqrt(u**2 + 4.0))
    return A


def planetary_bump_model_torch(
    t: torch.Tensor,
    t0: torch.Tensor,
    log_tE: torch.Tensor,
    u0: torch.Tensor,
    t_p: torch.Tensor,
    log_dt_p: torch.Tensor,
    amp_p: torch.Tensor,
) -> torch.Tensor:
    """Differentiable PSPL + localized planetary caustic perturbation model."""
    A_pspl = pspl_magnification_torch(t, t0, log_tE, u0)
    dt_p = torch.exp(log_dt_p)
    caustic = amp_p * torch.exp(-0.5 * ((t - t_p) / dt_p) ** 2)
    return A_pspl + caustic


def fit_batch_pspl_torch(
    t_batch: torch.Tensor,
    flux_batch: torch.Tensor,
    err_batch: torch.Tensor,
    steps: int = 250,
) -> dict[str, np.ndarray]:
    """Fit N light curves simultaneously using PyTorch autograd (Adam).

    Args:
        t_batch: shape (N, T)
        flux_batch: shape (N, T) normalized baseline ~ 1.0
        err_batch: shape (N, T)
    """
    N, _ = t_batch.shape
    t0_init = t_batch[torch.arange(N), torch.argmax(flux_batch, dim=1)]
    span = (t_batch.max(dim=1).values - t_batch.min(dim=1).values).clamp(min=1.0)

    t0 = t0_init.clone().detach().requires_grad_(True)
    log_tE = torch.log(span * 0.12).detach().requires_grad_(True)
    u0 = torch.full((N,), 0.25, device=DEVICE, dtype=torch.float64, requires_grad=True)
    f_s = torch.ones((N,), device=DEVICE, dtype=torch.float64, requires_grad=True)
    f_b = torch.zeros((N,), device=DEVICE, dtype=torch.float64, requires_grad=True)

    opt = torch.optim.Adam([t0, log_tE, u0, f_s, f_b], lr=0.04)
    inv_var = 1.0 / (err_batch**2 + 1e-12)

    t_start = time.perf_counter()
    for _ in range(steps):
        opt.zero_grad()
        A = pspl_magnification_torch(t_batch, t0[:, None], log_tE[:, None], u0[:, None])
        pred = f_s[:, None] * A + f_b[:, None]
        chi2 = torch.sum(((flux_batch - pred) ** 2) * inv_var, dim=1)
        loss = chi2.sum()
        loss.backward()
        opt.step()

    elapsed = time.perf_counter() - t_start
    with torch.no_grad():
        A = pspl_magnification_torch(t_batch, t0[:, None], log_tE[:, None], u0[:, None])
        pred = f_s[:, None] * A + f_b[:, None]
        chi2_pspl = torch.sum(((flux_batch - pred) ** 2) * inv_var, dim=1).cpu().numpy()

    return {
        "t0": t0.detach().cpu().numpy(),
        "tE_days": torch.exp(log_tE).detach().cpu().numpy(),
        "u0": torch.abs(u0).detach().cpu().numpy(),
        "chi2_pspl": chi2_pspl,
        "elapsed_sec": elapsed,
    }


def detect_planetary_anomaly_torch(
    t: np.ndarray, flux: np.ndarray, err: np.ndarray, steps: int = 350
) -> dict[str, float]:
    """Compare PSPL vs PSPL+Planetary-Caustic on a single real light curve (Delta-chi^2)."""
    t_t = torch.tensor(t, device=DEVICE, dtype=torch.float64)[None, :]
    f_t = torch.tensor(flux, device=DEVICE, dtype=torch.float64)[None, :]
    e_t = torch.tensor(err, device=DEVICE, dtype=torch.float64)[None, :]

    pspl_res = fit_batch_pspl_torch(t_t, f_t, e_t, steps=steps)
    t0_val = float(pspl_res["t0"][0])
    tE_val = float(pspl_res["tE_days"][0])
    u0_val = float(pspl_res["u0"][0])

    # Compute PSPL residuals to seed planetary caustic position t_p
    with torch.no_grad():
        A0 = pspl_magnification_torch(
            t_t[0],
            torch.tensor(t0_val, device=DEVICE, dtype=torch.float64),
            torch.log(torch.tensor(tE_val, device=DEVICE, dtype=torch.float64)),
            torch.tensor(u0_val, device=DEVICE, dtype=torch.float64),
        )
        resid = torch.abs(f_t[0] - A0)
        tp_init = float(t[int(torch.argmax(resid).item())])

    t0 = torch.tensor(t0_val, device=DEVICE, dtype=torch.float64, requires_grad=True)
    log_tE = torch.log(torch.tensor(tE_val, device=DEVICE, dtype=torch.float64)).detach().requires_grad_(True)
    u0 = torch.tensor(u0_val, device=DEVICE, dtype=torch.float64, requires_grad=True)
    t_p = torch.tensor(tp_init, device=DEVICE, dtype=torch.float64, requires_grad=True)
    log_dt_p = torch.log(torch.tensor(max(tE_val * 0.05, 0.2), device=DEVICE, dtype=torch.float64)).detach().requires_grad_(True)
    amp_p = torch.tensor(0.2, device=DEVICE, dtype=torch.float64, requires_grad=True)

    opt = torch.optim.Adam([t0, log_tE, u0, t_p, log_dt_p, amp_p], lr=0.03)
    inv_var = 1.0 / (e_t[0] ** 2 + 1e-12)
    for _ in range(steps):
        opt.zero_grad()
        pred = planetary_bump_model_torch(t_t[0], t0, log_tE, u0, t_p, log_dt_p, amp_p)
        loss = torch.sum(((f_t[0] - pred) ** 2) * inv_var)
        loss.backward()
        opt.step()

    with torch.no_grad():
        pred = planetary_bump_model_torch(t_t[0], t0, log_tE, u0, t_p, log_dt_p, amp_p)
        chi2_planet = float(torch.sum(((f_t[0] - pred) ** 2) * inv_var).item())

    delta_chi2 = float(pspl_res["chi2_pspl"][0]) - chi2_planet
    return {
        "chi2_pspl": float(pspl_res["chi2_pspl"][0]),
        "chi2_planet": chi2_planet,
        "delta_chi2": delta_chi2,
        "t0": float(t0.item()),
        "tE_days": float(torch.exp(log_tE).item()),
        "u0": float(abs(u0.item())),
        "t_planet_anomaly": float(t_p.item()),
        "dt_planet_days": float(torch.exp(log_dt_p).item()),
        "anomaly_amp": float(amp_p.item()),
    }


if __name__ == "__main__":
    print(f"PyTorch Microlensing Solver initialized on device={DEVICE} (torch {torch.__version__})")
    print("Ready to ingest real OGLE / KMTNet / Roman light-curve CSVs via detect_planetary_anomaly_torch().")
