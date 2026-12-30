"""Near-infrared dust extinction utilities for Nancy Grace Roman WFI bands."""

ROMAN_WFI_FILTERS_UM: dict[str, float] = {
    "F062": 0.620,
    "F087": 0.869,
    "F106": 1.060,
    "F129": 1.293,
    "F158": 1.577,
    "F184": 1.842,
    "F213": 2.125,
}

# Wang & Chen (2019) NIR power-law extinction: A_lambda / A_Ks = (lambda / 2.149)^(-alpha)
WANG_CHEN_ALPHA = 2.07
LAMBDA_KS_UM = 2.149


def roman_extinction_ratios() -> dict[str, float]:
    """Return A_lambda / A_Ks extinction ratios for Roman WFI NIR filters (>= 1.0 um)."""
    return {
        name: float((lam / LAMBDA_KS_UM) ** (-WANG_CHEN_ALPHA))
        for name, lam in ROMAN_WFI_FILTERS_UM.items()
        if lam >= 1.0
    }
