"""Monthly Northern Hemisphere sea ice extent from the NSIDC Sea Ice Index workbook."""
import calendar
import datetime
import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

from .config import NSIDC_URL, OBS_DIR

MISSING = -9999


def read_monthly_extent(path):
    """Read the 'Monthly Data with Statistics' workbook.

    Returns (years, extent) with extent[year, month-1] in Mkm2, NaN where missing.
    """
    book = load_workbook(path, read_only=True, data_only=True)
    values = {}
    for month in range(1, 13):
        rows = book[f"{calendar.month_name[month]}-NH"].iter_rows(values_only=True)
        header = next(r for r in rows if r and "year" in r and "extent" in r)
        col_year, col_extent = header.index("year"), header.index("extent")
        for row in rows:
            year, extent = row[col_year], row[col_extent]
            if isinstance(year, (int, float)) and isinstance(extent, (int, float)) and extent != MISSING:
                values[int(year), month] = float(extent)
    years = np.arange(min(y for y, _ in values), max(y for y, _ in values) + 1)
    extent = np.full((len(years), 12), np.nan)
    for (year, month), value in values.items():
        extent[year - years[0], month - 1] = value
    return years, fill_1987_gap(years, extent)


def fill_1987_gap(years, extent):
    """Fill December 1987 and January 1988 (satellite gap) as in the paper.

    Quadratic fit through September 1987 to March 1988.
    """
    extent = extent.copy()
    flat = extent.reshape(-1)                      # month by month, in time order
    start = (1987 - years[0]) * 12 + 8             # September 1987
    window = flat[start:start + 7]
    x = np.arange(1, 8)
    fit = np.polyval(np.polyfit(x[np.isfinite(window)], window[np.isfinite(window)], 2), x)
    flat[start + 3], flat[start + 4] = fit[3], fit[4]
    return extent


def latest_month(years, extent, as_of=None):
    """Most recent (year, month) with a value.

    Args:
        as_of: date the file was retrieved. Months that had not ended by then are
            skipped, so a partial month is never used as a monthly mean.
    """
    filled = np.argwhere(np.isfinite(extent))
    for i, j in filled[np.lexsort((filled[:, 1], filled[:, 0]))][::-1]:
        year, month = int(years[i]), int(j + 1)
        if as_of is None or (year, month) < (as_of.year, as_of.month):
            return year, month
    raise ValueError("No complete month in the record")


def validate(years, extent):
    """Raise ValueError if the record does not look like NSIDC monthly extent in Mkm2."""
    problems = []
    if years[0] > 1979 or len(years) < 45:
        problems.append(f"record covers {years[0]} to {years[-1]}, expected 1978 or 1979 onward")
    values = extent[np.isfinite(extent)]
    if values.min() < 1 or values.max() > 18:
        problems.append(f"values range {values.min()} to {values.max()}, expected 1 to 18 Mkm2")
    flat = extent.reshape(-1)
    first, last = np.flatnonzero(np.isfinite(flat))[[0, -1]]
    if np.isnan(flat[first:last + 1]).any():
        problems.append("missing months inside the record")
    september, march = np.nanmean(extent[:, 8]), np.nanmean(extent[:, 2])
    if not september < march:
        problems.append("September is not lower than March on average")
    if problems:
        raise ValueError("NSIDC file failed validation: " + "; ".join(problems))


def revisions(old, new):
    """Values that differ between two records.

    Args:
        old, new: (years, extent) pairs.

    Returns a list of (year, month, old value, new value).
    """
    (years_a, a), (years_b, b) = old, new
    out = []
    for year in np.intersect1d(years_a, years_b):
        ra, rb = a[year - years_a[0]], b[year - years_b[0]]
        for m in np.flatnonzero(np.isfinite(ra) & np.isfinite(rb) & (np.abs(ra - rb) > 1e-6)):
            out.append((int(year), int(m + 1), float(ra[m]), float(rb[m])))
    return out


def snapshots(folder=OBS_DIR):
    """Saved workbooks, oldest first."""
    return sorted(Path(folder).glob("nsidc_*.xlsx"))


def fetch(folder=OBS_DIR, url=NSIDC_URL, today=None):
    """Download the workbook, check it, and keep it as a dated snapshot.

    Nothing is saved if the download or the checks fail, or if the monthly
    values are the same as in the latest snapshot.

    Returns (path of the snapshot to use, list of revisions since the previous one).
    """
    today = today or datetime.datetime.now(datetime.timezone.utc).date()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "arcticwatch"})
    with urllib.request.urlopen(request, timeout=60) as response:
        data, modified = response.read(), response.headers.get("Last-Modified")

    previous = snapshots(folder)
    digest = hashlib.sha256(data).hexdigest()
    path = folder / f"nsidc_{today.isoformat()}.xlsx"
    tmp = folder / "download_in_progress.xlsx"
    tmp.write_bytes(data)
    try:
        record = read_monthly_extent(tmp)
        validate(*record)
        year, month = latest_month(*record, as_of=today)
        if previous:
            old = read_monthly_extent(previous[-1])
            changed = revisions(old, record)
            same_months = latest_month(*old, as_of=today) == (year, month)
            if same_months and not changed:        # NSIDC rebuilds the file daily; keep it only if the data changed
                tmp.unlink()
                return previous[-1], []
        else:
            changed = []
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(path)
    path.with_suffix(".json").write_text(json.dumps(dict(
        url=url, retrieved=today.isoformat(), last_modified=modified, sha256=digest, bytes=len(data),
        latest_complete_month=f"{year}-{month:02d}",
        revisions=[dict(year=y, month=m, old=a, new=b) for y, m, a, b in changed]), indent=1))
    return path, changed


def known_at(years, extent, year, month):
    """Copy of the record with everything after (year, month) removed."""
    out = extent.copy()
    out[years > year] = np.nan
    out[years == year, month:] = np.nan
    return out
