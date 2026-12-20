"""T-year means reproduce the published calibration and the saved TO hindcasts."""
import numpy as np

from arcticwatch import transfer_operator as to
from arcticwatch.forced import forced_component
from helpers import load

REF = load("tests", "reference", "reference_multiyear.npz")
YEARS = np.arange(1978, 2025)


def test_forced_component_for_multiyear_means():
    one_year = REF["sie_obs"][0]
    for T in (2, 3, 5, 10):
        for month in (3, 7, 9, 11):
            ours = forced_component(YEARS, one_year[month + 4], month, 2024, YEARS, T)
            assert np.allclose(ours, REF["forced"][T - 1, month + 4], atol=2e-4)


def test_to_hindcasts_of_multiyear_means():
    for T in (2, 3, 5):
        for month in range(1, 13):
            ref, checked = REF["to_mean"][month - 1, T - 1], 0
            for i, value in enumerate(ref):
                init = YEARS[0] + i - (T - 1) - (1 if month >= 9 else 0)
                if not np.isfinite(value) or init < YEARS[0]:
                    continue
                z = to.standardize(REF["residual"][T - 1, month + 4, init - YEARS[0]], month, T)
                if np.isfinite(z):
                    s = to.summarize(to.september_pdf(month, T - 1, z, T))
                    assert abs(s["mean"] - value) < 1e-5 and abs(s["sd"] - REF["to_sd"][month - 1, T - 1, i]) < 1e-5
                    checked += 1
            assert checked >= 30
