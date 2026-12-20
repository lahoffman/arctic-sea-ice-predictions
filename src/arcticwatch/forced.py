"""Forced component of sea ice extent, calibrated to observations.

The CMIP6 multi-model mean keeps its year-to-year shape, but its linear trend
(and with it its mean) is replaced by the observed one:

    forced(t) = mmm(t) - line_fit_to_mmm(t) + line_fit_to_obs(t)

All values are in Mkm2. One calendar month at a time, annual series.
With T > 1 everything is a trailing T-year mean (the mean of years t-T+1 to t).
"""
from functools import lru_cache

import numpy as np

from .config import FIRST_FIT_YEAR, MODELS_DIR


@lru_cache
def _ensemble_means():
    with np.load(MODELS_DIR / "forced_sie_ensemble_mean.npz") as f:
        return f["ensemble_mean"].astype(float), f["years"], f["members"].astype(float)


def trailing_mean(values, T):
    """Mean over each year and the T-1 before it; NaN until T years are available."""
    values = np.asarray(values, dtype=float)
    if T == 1:
        return values
    out = np.full(len(values), np.nan)
    for i in range(T - 1, len(values)):
        out[i] = values[i - T + 1:i + 1].mean()
    return out


def multi_model_mean(month, T=1):
    """CMIP6 mean for a calendar month, weighted by ensemble size.

    Returns (years 1850..2100, extent).
    """
    means, years, members = _ensemble_means()
    return years, (means[:, month + 4, :, T - 1] * (members / members.sum())[:, None]).sum(axis=0)


def forced_component(obs_years, obs, month, last_fit_year, out_years, T=1):
    """Forced extent for `month` in each of `out_years`.

    Args:
        obs_years, obs: observed extent for this month, NaN where missing.
            Pass only what was known at forecast time.
        month: 1 to 12.
        last_fit_year: end of the calibration window (starts in 1978).
        out_years: years to evaluate; may lie beyond the window.
        T: averaging time in years.
    """
    obs_years, obs, out_years = np.asarray(obs_years), trailing_mean(obs, T), np.asarray(out_years)
    years, mmm = multi_model_mean(month, T)

    in_window = (years >= FIRST_FIT_YEAR) & (years <= last_fit_year)
    mmm_line = np.polyfit(years[in_window], mmm[in_window], 1)

    known = (obs_years >= FIRST_FIT_YEAR) & (obs_years <= last_fit_year) & np.isfinite(obs)
    obs_line = np.polyfit(obs_years[known], obs[known], 1)

    mmm_out = mmm[np.searchsorted(years, out_years)]
    return mmm_out - np.polyval(mmm_line, out_years) + np.polyval(obs_line, out_years)
