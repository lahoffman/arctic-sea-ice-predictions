"""Observation reader and end-to-end forecast."""
import os

import numpy as np

from arcticwatch import transfer_operator as to
from arcticwatch.forecast import forecast, lead_months, target_year
from arcticwatch.observations import latest_month, read_monthly_extent
from helpers import REF, ROOT, to_forecast

JAN_2025 = os.path.join(ROOT, "tests", "reference", "nsidc_v3_2025-01-28.xlsx")
JUN_2025 = os.path.join(ROOT, "tests", "reference", "nsidc_v3_2025-06-16.xlsx")


def test_reader_matches_original_preprocessing():
    years, extent = read_monthly_extent(JAN_2025)
    for month in range(1, 13):
        ref = REF["sie_obs"][month + 4]
        ours = extent[np.searchsorted(years, REF["years"]), month - 1]
        assert np.allclose(ours[np.isfinite(ref)], ref[np.isfinite(ref)], atol=1e-5)
    assert latest_month(years, extent) == (2024, 12)
    assert latest_month(*read_monthly_extent(JUN_2025)) == (2025, 5)


def test_lead_times():
    assert [lead_months(m, 0) for m in range(1, 13)] == [8, 7, 6, 5, 4, 3, 2, 1, 12, 11, 10, 9]
    assert target_year(2024, 9, 0) == 2025 and target_year(2024, 8, 0) == 2024


def test_pdf_matches_frozen_model():
    for month, tau, z in [(7, 0, 1.06), (5, 3, -0.4), (10, 9, 2.9), (1, 0, -3.5)]:
        pdf = to.september_pdf(month, tau, z)
        mean, sd, ref = to_forecast(month, tau, z)
        s = to.summarize(pdf)
        assert np.allclose(pdf, ref) and abs(s["mean"] - mean) < 1e-9 and abs(s["sd"] - sd) < 1e-9
        assert s["low"] <= s["median"] <= s["high"]


def test_forecast_uses_nothing_after_init():
    years, extent = read_monthly_extent(JUN_2025)
    changed = extent.copy()
    changed[years == 2024, 7:] += 1.0          # alter August 2024 onward
    a, b = forecast(years, extent, 2024, 7), forecast(years, changed, 2024, 7)
    assert a == b and len(a) == 10 and a[0]["target_year"] == 2024 and a[9]["target_year"] == 2033
