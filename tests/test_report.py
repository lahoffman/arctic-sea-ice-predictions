"""Sea Ice Outlook draft report."""
import datetime
import json
import os

import pytest

from arcticwatch import report
from arcticwatch.observations import read_monthly_extent
from helpers import ROOT

JUN = os.path.join(ROOT, "tests", "reference", "nsidc_v3_2025-06-16.xlsx")


def test_june_draft(tmp_path):
    years, extent = read_monthly_extent(JUN)
    out = report.draft(years, extent, 2025, 5, JUN, tmp_path, datetime.date(2025, 6, 16))
    assert out == tmp_path / "2025" / "june"
    text = (out / "report.md").read_text()
    assert "$" not in text and "initialized in May 2025" in text and "ACC = 0.90" in text
    summary = json.loads((out / "summary.json").read_text())
    assert summary["forecast"]["init"] == "2025-05" and len(summary["hindcast_lags"]) == 10
    # 1979 to 2014 inclusive. The 2025 report quoted 3.82, which came from a fit that stopped in 2013.
    assert abs(summary["linear_trend_1979_2014"] - 3.89) < 0.01
    assert (out / "figure2_prediction.png").stat().st_size > 10000
    assert json.loads((out / "status.json").read_text())["status"] == "draft"


def test_reviewed_report_is_not_overwritten(tmp_path):
    years, extent = read_monthly_extent(JUN)
    report.draft(years, extent, 2025, 5, JUN, tmp_path)
    report.set_status(2025, "june", "reviewed", tmp_path)
    with pytest.raises(FileExistsError):
        report.draft(years, extent, 2025, 5, JUN, tmp_path)
    with pytest.raises(ValueError):
        report.set_status(2025, "june", "sent", tmp_path)


def test_no_round_outside_the_season():
    assert report.round_for_month(11) is None and report.round_for_month(6) == "july"
