"""Paczynski (1986) PSPL and PyTorch differentiable microlensing solvers."""

import time
import numpy as np
import torch
from scipy.optimize import curve_fit


def paczynski_magnification(
    t: np.ndarray, t0: float, tE: float, u0: float, f_base: float, f_blend: float
) -> np.ndarray:
    """Exact Paczynski (1986) point-source point-lens (PSPL) flux model."""
    u = np.sqrt(u0**2 + ((t - t0) / tE) ** 2)
    u = np.clip(u, 1e-6, None)
    A = (u**2 + 2.0) / (u * np.sqrt(u**2 + 4.0))
    return f_base * A + f_blend


def fit_lightcurve_scipy(
    t: np.ndarray, flux: np.ndarray, sigma: np.ndarray | None = None
) -> dict[str, float]:
    """Fit a 5-parameter blended PSPL model using scipy.optimize.curve_fit."""
    t = np.asarray(t, dtype=float)
    flux = np.asarray(flux, dtype=float)
    t0_init = float(t[np.argmax(flux)])
    tE_init = max(float(t.max() - t.min()) * 0.1, 1.0)
    f_base_init = float(np.median(flux))
    p0 = [t0_init, tE_init, 0.3, f_base_init, 0.0]

    popt, _ = curve_fit(
        paczynski_magnification,
        t,
        flux,
        p0=p0,
        sigma=sigma,
        absolute_sigma=(sigma is not None),
        maxfev=10000,
    )
    pred = paczynski_magnification(t, *popt)
    err = sigma if sigma is not None else np.ones_like(flux)
    chi2 = float(np.sum(((flux - pred) / err) ** 2))
    dof = max(len(t) - len(popt), 1)
    return {
        "t0": float(popt[0]),
        "tE_days": float(abs(popt[1])),
        "u0": float(abs(popt[2])),
        "f_base": float(popt[3]),
        "f_blend": float(popt[4]),
        "chi2": chi2,
        "reduced_chi2": chi2 / dof,
    }


def pspl_magnification_torch(
    t: torch.Tensor, t0: torch.Tensor, log_tE: torch.Tensor, u0: torch.Tensor
) -> torch.Tensor:
    """Differentiable Paczynski (1986) PSPL magnification A(t)."""
    tE = torch.exp(log_tE)
    u = torch.sqrt(u0**2 + ((t - t0) / tE) ** 2 + 1e-10)
    return (u**2 + 2.0) / (u * torch.sqrt(u**2 + 4.0))


def planetary_bump_model_torch(
    t: torch.Tensor,
    t0: torch.Tensor,
    log_tE: torch.Tensor,
    u0: torch.Tensor,
    t_p: torch.Tensor,
    log_dt_p: torch.Tensor,
    amp_p: torch.Tensor,
) -> torch.Tensor:
    """Differentiable PSPL + localized Gaussian caustic perturbation model."""
    A_pspl = pspl_magnification_torch(t, t0, log_tE, u0)
    dt_p = torch.exp(log_dt_p)
    caustic = amp_p * torch.exp(-0.5 * ((t - t_p) / dt_p) ** 2)
    return A_pspl + caustic


def fit_batch_pspl_torch(
    t_batch: torch.Tensor,
    flux_batch: torch.Tensor,
    err_batch: torch.Tensor,
    steps: int = 250,
    lr: float = 0.04,
) -> dict[str, np.ndarray | float]:
    """Fit N light curves simultaneously using PyTorch autograd (Adam)."""
    device = t_batch.device
    dtype = t_batch.dtype
    N, _ = t_batch.shape
    t0_init = t_batch[torch.arange(N, device=device), torch.argmax(flux_batch, dim=1)]
    span = (t_batch.max(dim=1).values - t_batch.min(dim=1).values).clamp(min=1.0)

    t0 = t0_init.clone().detach().requires_grad_(True)
    log_tE = torch.log(span * 0.12).detach().requires_grad_(True)
    u0 = torch.full((N,), 0.25, device=device, dtype=dtype, requires_grad=True)
    f_s = torch.ones((N,), device=device, dtype=dtype, requires_grad=True)
    f_b = torch.zeros((N,), device=device, dtype=dtype, requires_grad=True)

    opt = torch.optim.Adam([t0, log_tE, u0, f_s, f_b], lr=lr)
    inv_var = 1.0 / (err_batch**2 + 1e-12)

    t_start = time.perf_counter()
    chi2 = torch.zeros((N,), device=device, dtype=dtype)
    for _ in range(steps):
        opt.zero_grad()
        A = pspl_magnification_torch(t_batch, t0[:, None], log_tE[:, None], u0[:, None])
        pred = f_s[:, None] * A + f_b[:, None]
        chi2 = torch.sum(((flux_batch - pred) ** 2) * inv_var, dim=1)
        chi2.sum().backward()
        opt.step()

    return {
        "t0": t0.detach().cpu().numpy(),
        "tE": torch.exp(log_tE).detach().cpu().numpy(),
        "u0": torch.abs(u0).detach().cpu().numpy(),
        "f_s": f_s.detach().cpu().numpy(),
        "f_b": f_b.detach().cpu().numpy(),
        "chi2": chi2.detach().cpu().numpy(),
        "elapsed_s": time.perf_counter() - t_start,
    }
