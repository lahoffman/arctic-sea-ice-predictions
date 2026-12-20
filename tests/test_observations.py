"""Ingestion checks on the two saved NSIDC workbooks."""
import datetime
import os
import shutil

import numpy as np
import pytest

from arcticwatch import observations as obs
from arcticwatch import transfer_operator as to
from helpers import ROOT

JAN = os.path.join(ROOT, "tests", "reference", "nsidc_v3_2025-01-28.xlsx")
JUN = os.path.join(ROOT, "tests", "reference", "nsidc_v3_2025-06-16.xlsx")


def test_partial_month_is_skipped():
    record = obs.read_monthly_extent(JUN)
    assert obs.latest_month(*record, as_of=datetime.date(2025, 6, 16)) == (2025, 5)
    assert obs.latest_month(*record, as_of=datetime.date(2025, 5, 20)) == (2025, 4)


def test_validation():
    years, extent = obs.read_monthly_extent(JUN)
    obs.validate(years, extent)
    with pytest.raises(ValueError):
        obs.validate(years, extent * 1e6)            # km2 instead of Mkm2
    broken = extent.copy()
    broken[20, 3] = np.nan
    with pytest.raises(ValueError):
        obs.validate(years, broken)


def test_revisions_are_detected():
    changed = obs.revisions(obs.read_monthly_extent(JAN), obs.read_monthly_extent(JUN))
    assert (2024, 9, 4.38, 4.35) in changed and (2023, 9, 4.37, 4.38) in changed


def test_fetch_keeps_snapshots_once(tmp_path, monkeypatch):
    source = {"path": JAN}

    class Response:
        headers = {"Last-Modified": "test"}
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def read(self): return open(source["path"], "rb").read()

    monkeypatch.setattr(obs.urllib.request, "urlopen", lambda *a, **k: Response())
    first, _ = obs.fetch(tmp_path, today=datetime.date(2025, 1, 28))
    again, _ = obs.fetch(tmp_path, today=datetime.date(2025, 2, 3))
    assert again == first and len(obs.snapshots(tmp_path)) == 1      # same file is not stored twice
    source["path"] = JUN
    second, changed = obs.fetch(tmp_path, today=datetime.date(2025, 6, 16))
    assert len(obs.snapshots(tmp_path)) == 2 and len(changed) > 0
    shutil.copy(__file__, tmp_path / "bad.xlsx")
    source["path"] = str(tmp_path / "bad.xlsx")
    with pytest.raises(Exception):
        obs.fetch(tmp_path, today=datetime.date(2025, 7, 1))
    assert len(obs.snapshots(tmp_path)) == 2                         # bad download leaves nothing behind


def test_summary_statistics():
    pdf = np.zeros(22)
    pdf[[9, 10, 11, 12]] = [0.1, 0.3, 0.4, 0.2]      # bins centred at -0.375, -0.125, 0.125, 0.375
    s = to.summarize(pdf)
    assert abs(s["p_above_forced"] - 0.6) < 1e-12    # only bins above zero count as high
    assert np.allclose([s["median"], s["low"], s["high"]], [0.125, -0.375, 0.375], atol=1e-5)
