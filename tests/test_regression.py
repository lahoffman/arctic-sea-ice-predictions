"""Frozen models reproduce the outputs of the original code."""
import hashlib
import json
import os

import numpy as np
import pytest

from helpers import (NN, REF, ROOT, SEP, TO, lead_months, nn_forecast, nn_pdf, standardize,
                     target_year, to_forecast, to_september_sie)

YEARS = REF["years"]


def residual(year, month):
    return REF["residual"][month + 4, year - YEARS[0]] if YEARS[0] <= year <= YEARS[-1] else np.nan


def hindcasts(forecast, model, month, tau, ref, first_year):
    """Pairs (ours, reference) for every target year with a reference value."""
    ours, theirs = [], []
    for i, value in enumerate(ref):
        init = first_year + i - tau - (1 if month >= 9 else 0)
        z = standardize(residual(init, month), month, model)
        if np.isfinite(value) and np.isfinite(z):
            ours.append(forecast(month, tau, z)[:2])
            theirs.append(value)
    return np.array(ours), np.array(theirs)


def test_checksums():
    manifest = json.load(open(os.path.join(ROOT, "models", "MANIFEST.json")))
    for name, entry in manifest.items():
        data = open(os.path.join(ROOT, "models", name), "rb").read()
        assert hashlib.sha256(data).hexdigest() == entry["sha256"], name


def test_shapes_and_probabilities():
    assert TO["transfer_operator"].shape == (17, 10, 10, 22, 22)
    assert np.allclose(TO["transfer_operator"].sum(-1), 1, atol=1e-5)
    assert np.allclose(nn_pdf(7, 0, [-3, 0, 3]).sum(1), 1)
    assert NN["bin_centers"].shape == (23,)


def test_lead_time_mapping():
    assert (target_year(2024, 7, 0), lead_months(7, 0)) == (2024, 2)
    assert (target_year(2024, 9, 0), lead_months(9, 0)) == (2025, 12)   # September init is never a nowcast
    assert (target_year(2024, 5, 0), lead_months(5, 0)) == (2024, 4)    # SIO June report
    assert lead_months(9, 9) == 120


@pytest.mark.parametrize("month", range(1, 13))
def test_to_hindcasts(month):
    for tau in range(10):
        ours, mean = hindcasts(to_forecast, TO, month, tau, REF["to_mean"][month - 1, tau], 1978)
        _, sd = hindcasts(to_forecast, TO, month, tau, REF["to_sd"][month - 1, tau], 1978)
        assert len(mean) >= 30
        assert np.allclose(ours[:, 0], mean, atol=1e-5) and np.allclose(ours[:, 1], sd, atol=1e-5)


@pytest.mark.parametrize("month", range(1, 13))
def test_nn_hindcasts(month):
    for tau in range(10):
        ours, mean = hindcasts(nn_forecast, NN, month, tau, REF["nn_mean"][month - 1, tau], 1980)
        _, sd = hindcasts(nn_forecast, NN, month, tau, REF["nn_sd"][month - 1, tau], 1980)
        assert len(mean) >= 30
        assert np.allclose(ours[:, 0], mean, atol=1e-5) and np.allclose(ours[:, 1], sd, atol=1e-5)


def test_nn_prescribed_inputs():
    for month in range(1, 13):
        for tau in range(10):
            assert np.allclose(nn_pdf(month, tau, REF["nn_ic_x"]), REF["nn_ic_pdf"][month - 1, tau], atol=1e-6)


def test_paper_fig7_absolute_extent():
    """July inits 0 to 9 years before 2012 and 2020, September sigma, target-year forced."""
    for e, year in enumerate(REF["fig7_years"]):
        for tau in range(10):
            mean, sd, _ = to_forecast(7, tau, standardize(residual(year - tau, 7), 7))
            sie, sie_sd = to_september_sie(mean, sd, REF["forced"][SEP, year - YEARS[0]])
            assert abs(sie - REF["fig7_mean"][e, tau]) < 1e-4 and abs(sie_sd - REF["fig7_sd"][e, tau]) < 1e-4


def test_legacy_time_series():
    """Saved 1979 to 2024 series: input-month sigma and init-year forced (kept for traceability only)."""
    for month in range(1, 13):
        tf = month + 4
        for i, year in enumerate(range(1979, 2025)):
            z = standardize(residual(year, month), month)
            mean = to_forecast(month, 0, z)[0]
            assert abs(mean - REF["legacy_series_std"][month - 1, i]) < 1e-5
            legacy = mean * TO["sigma"][tf, 0] + TO["mu"][tf, 0] + REF["forced"][SEP, year - YEARS[0]]
            assert abs(legacy - REF["legacy_series_abs"][month - 1, i]) < 1e-4
