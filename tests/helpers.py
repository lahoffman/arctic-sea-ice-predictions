"""Minimal inference used by the regression tests (T = 1, numpy only).

month: 1 to 12, last complete observed month. tau: 0 to 9.
z: standardized residual of that month. Forecasts are for September.
"""
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def load(*parts):
    """npz as a dict, read once."""
    with np.load(os.path.join(ROOT, *parts)) as f:
        return {k: f[k] for k in f.files}


TO = load("models", "transfer_operator.npz")
NN = load("models", "nn1d_weights.npz")
REF = load("tests", "reference", "reference.npz")
MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
SEP = 13  # time-frame index of September; month m has index m + 4


def target_year(init_year, month, tau):
    """September being forecast. Jan to Aug target the same year, Sep to Dec the next."""
    return init_year + tau + (1 if month >= 9 else 0)


def lead_months(month, tau):
    return (9 - month if month <= 8 else 21 - month) + 12 * tau


def to_bin_values():
    """Bin midpoints; open outer bins use edge -/+ half a bin width."""
    e = TO["bin_edges"][:, 0].astype(float)
    w = e[2] - e[1]
    x = (e[:-1] + e[1:]) / 2
    x[0], x[-1] = e[1] - w / 2, e[-2] + w / 2
    return x


def to_forecast(month, tau, z):
    """Transfer operator. Returns (mean, sd, pdf) in standardized units."""
    tf = month + 4
    k = np.searchsorted(TO["bin_edges"][:, tf], z, side="right") - 1
    pdf = TO["transfer_operator"][tf, 0, tau, k].astype(float)
    x = to_bin_values()
    mean = (x * pdf).sum()
    return mean, np.sqrt(((x - mean) ** 2 * pdf).sum()), pdf


def nn_pdf(month, tau, z):
    """1D neural network. z may be an array. Returns pdf [n, 23]."""
    key = f"{MONTHS[month - 1]}_tau{tau}_T0"
    h = np.atleast_1d(np.asarray(z, dtype=float))[:, None]
    for i in range(3):
        h = h @ NN[f"{key}/W{i}"].astype(float) + NN[f"{key}/b{i}"].astype(float)
        if i < 2:
            h = np.maximum(h, 0)
    e = np.exp(h - h.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def nn_forecast(month, tau, z):
    """Returns (mean, sd, pdf) in standardized units for one input."""
    pdf = nn_pdf(month, tau, z)[0]
    x = NN["bin_centers"].astype(float)
    mean = (x * pdf).sum()
    return mean, np.sqrt(((x - mean) ** 2 * pdf).sum()), pdf


def standardize(residual, month, model=TO):
    return (residual - model["mu"][month + 4, 0]) / model["sigma"][month + 4, 0]


def to_september_sie(mean, sd, forced_september):
    """Standardized September forecast to Mkm2 (September mean and sigma)."""
    return mean * TO["sigma"][SEP, 0] + TO["mu"][SEP, 0] + forced_september, sd * TO["sigma"][SEP, 0]
