"""Forecast archive: one file per init month, never overwritten."""
import datetime
import json
import os

import pytest

from arcticwatch import archive
from arcticwatch.observations import read_monthly_extent
from helpers import ROOT

JUN = os.path.join(ROOT, "tests", "reference", "nsidc_v3_2025-06-16.xlsx")


def test_issue_once(tmp_path):
    years, extent = read_monthly_extent(JUN)
    path = archive.issue(years, extent, 2025, 5, JUN, "operational", tmp_path, datetime.date(2025, 6, 16))
    record = json.loads(path.read_text())
    assert record["init"] == "2025-05" and record["status"] == "operational"
    assert record["next_september"]["target_year"] == 2025 and len(record["averages"]) == 3
    assert len(record["observations"]["sha256"]) == 64 and record["model_files"]["transfer_operator.npz"]
    with pytest.raises(FileExistsError):
        archive.issue(years, extent, 2025, 5, JUN, "operational", tmp_path)
    archive.issue(years, extent, 2024, 7, JUN, "reconstructed", tmp_path)
    index = json.loads((tmp_path / "index.json").read_text())
    assert [r["init"] for r in index] == ["2024-07", "2025-05"]
