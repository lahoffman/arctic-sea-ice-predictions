"""Forced component matches the published 1978 to 2024 calibration."""
import numpy as np

from arcticwatch.forced import forced_component
from helpers import REF


def test_published_calibration():
    years = REF["years"]
    for month in range(1, 13):
        ours = forced_component(years, REF["sie_obs"][month + 4], month, 2024, years)
        assert np.allclose(ours, REF["forced"][month + 4], atol=1e-5)


def test_only_past_observations_are_used():
    years, sep = REF["years"], REF["sie_obs"][13].astype(float)
    known = np.where(years <= 2010, sep, np.nan)
    a = forced_component(years, known, 9, 2010, [2010, 2015])
    b = forced_component(years, sep, 9, 2010, [2010, 2015])
    assert np.allclose(a, b)
