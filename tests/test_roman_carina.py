import numpy as np
import torch

from roman_carina import (
    fit_batch_pspl_torch,
    fit_lightcurve_scipy,
    paczynski_magnification,
    planetary_bump_model_torch,
    pspl_magnification_torch,
    roman_extinction_ratios,
)


def test_roman_extinction_ratios_monotonic():
    ratios = roman_extinction_ratios()
    assert set(ratios.keys()) == {"F106", "F129", "F158", "F184", "F213"}
    assert ratios["F106"] > ratios["F129"] > ratios["F158"] > ratios["F184"] > ratios["F213"]
    assert abs(ratios["F213"] - 1.023) < 0.01


def test_paczynski_symmetry_and_peak():
    t = np.array([90.0, 100.0, 110.0])
    flux = paczynski_magnification(t, t0=100.0, tE=20.0, u0=0.2, f_base=1.0, f_blend=0.0)
    assert np.isclose(flux[0], flux[2])
    assert flux[1] > flux[0]


def test_scipy_pspl_parameter_recovery():
    t = np.linspace(0.0, 200.0, 401)
    true_flux = paczynski_magnification(t, t0=105.0, tE=25.0, u0=0.35, f_base=1.2, f_blend=0.1)
    fit = fit_lightcurve_scipy(t, true_flux)
    assert abs(fit["t0"] - 105.0) < 1e-3
    assert abs(fit["tE_days"] - 25.0) < 1e-2
    assert abs(fit["u0"] - 0.35) < 1e-3
    assert fit["reduced_chi2"] < 1e-6


def test_torch_batch_pspl_and_caustic_bump():
    t_np = np.linspace(0.0, 200.0, 250)
    f1 = paczynski_magnification(t_np, t0=90.0, tE=22.0, u0=0.3, f_base=1.0, f_blend=0.0)
    f2 = paczynski_magnification(t_np, t0=120.0, tE=30.0, u0=0.4, f_base=1.0, f_blend=0.0)

    t_batch = torch.tensor(np.stack([t_np, t_np]), dtype=torch.float64)
    flux_batch = torch.tensor(np.stack([f1, f2]), dtype=torch.float64)
    err_batch = torch.full_like(flux_batch, 0.01)

    res = fit_batch_pspl_torch(t_batch, flux_batch, err_batch, steps=350, lr=0.05)
    assert abs(res["t0"][0] - 90.0) < 1.0
    assert abs(res["t0"][1] - 120.0) < 1.0

    t_t = torch.tensor(t_np, dtype=torch.float64)
    base_a = pspl_magnification_torch(t_t, torch.tensor(100.0), torch.log(torch.tensor(20.0)), torch.tensor(0.3))
    bump_a = planetary_bump_model_torch(
        t_t,
        torch.tensor(100.0),
        torch.log(torch.tensor(20.0)),
        torch.tensor(0.3),
        torch.tensor(112.0),
        torch.log(torch.tensor(1.5)),
        torch.tensor(0.8),
    )
    assert float((bump_a - base_a).max()) > 0.75
