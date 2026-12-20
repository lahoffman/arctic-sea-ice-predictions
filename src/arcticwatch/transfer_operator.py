"""Transfer operator: probability of each September state given the state of an earlier month.

States are bins of the standardized residual (extent minus forced component,
scaled by the CMIP6 training mean and sigma). T is the averaging time in years.
"""
from functools import lru_cache

import numpy as np

from .config import MODELS_DIR, SEPTEMBER


@lru_cache
def _model():
    with np.load(MODELS_DIR / "transfer_operator.npz") as f:
        return {k: f[k].astype(float) for k in ("transfer_operator", "bin_edges", "mu", "sigma")}


def bin_values():
    """Value of each of the 22 bins: midpoints, outer bins one half width past the last edge."""
    edges = _model()["bin_edges"][:, 0]
    width = edges[2] - edges[1]
    values = (edges[:-1] + edges[1:]) / 2
    values[0], values[-1] = edges[1] - width / 2, edges[-2] + width / 2
    return values


def standardize(residual, month, T=1):
    """Residual in Mkm2 to standardized units for `month` (1 to 12)."""
    m = _model()
    return (residual - m["mu"][month + 4, T - 1]) / m["sigma"][month + 4, T - 1]


def september_scale(T=1):
    """(mean, sigma) in Mkm2 that turn a standardized September residual back into extent."""
    m = _model()
    return m["mu"][SEPTEMBER + 4, T - 1], m["sigma"][SEPTEMBER + 4, T - 1]


def september_pdf(month, tau, z, T=1):
    """Probabilities of the 22 September bins.

    Args:
        month: initialization month, 1 to 12.
        tau: lag index, 0 to 9 (see forecast.target_year).
        z: standardized residual of the initialization month.
        T: averaging time in years.
    """
    m = _model()
    state = np.searchsorted(m["bin_edges"][:, month + 4], z, side="right") - 1
    return m["transfer_operator"][month + 4, T - 1, tau, state]


def summarize(pdf, level=0.95):
    """Mean, sd, median and central interval of a binned forecast (standardized units).

    Median and bounds are the values of the bins where the cumulative probability
    first reaches 0.5, (1 - level) / 2 and 1 - (1 - level) / 2.
    """
    x = bin_values()
    mean = float((x * pdf).sum())
    cdf = np.cumsum(pdf)
    at = lambda q: float(x[min(np.searchsorted(cdf, q - 1e-9), len(x) - 1)])
    return dict(mean=mean, sd=float(np.sqrt(((x - mean) ** 2 * pdf).sum())), median=at(0.5),
                low=at((1 - level) / 2), high=at(1 - (1 - level) / 2),
                p_above_forced=float(pdf[x > 0].sum()))
