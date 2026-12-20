"""Permanent record of issued forecasts: one JSON file per initialization month.

Files in forecasts/ are never overwritten. A forecast is "operational" when it was
issued from the newest observations at the time, and "reconstructed" otherwise.
"""
import datetime
import hashlib
import json
from pathlib import Path

from . import __version__
from .config import MODELS_DIR, ROOT
from .dashboard import AVERAGES, skill
from .forecast import forecast, forecast_average

FORECAST_DIR = ROOT / "forecasts"


def path_for(init_year, init_month, folder=FORECAST_DIR):
    return Path(folder) / f"{init_year}-{init_month:02d}.json"


def issue(years, extent, init_year, init_month, obs_file, status, folder=FORECAST_DIR, today=None):
    """Compute the forecasts for one init month and save them.

    Args:
        obs_file: the NSIDC snapshot used (recorded with its checksum).
        status: "operational" or "reconstructed".

    Returns the path. Raises FileExistsError if this month was already issued.
    """
    path = path_for(init_year, init_month, folder)
    if path.exists():
        raise FileExistsError(f"{path.name} was already issued and is never overwritten")
    nxt = forecast(years, extent, init_year, init_month, taus=[0])[0]
    nxt["skill"] = skill(init_month)
    averages = []
    for T in AVERAGES:
        a = forecast_average(years, extent, init_year, init_month, T)
        a["skill"] = skill(init_month, T, T - 1)
        averages.append(a)
    manifest = json.loads((MODELS_DIR / "MANIFEST.json").read_text())
    record = dict(
        init=f"{init_year}-{init_month:02d}", status=status,
        issued=(today or datetime.date.today()).isoformat(), software_version=__version__,
        model="transfer operator, Hoffman, Massonnet and Sticker (2025), doi:10.1029/2025JH000669",
        calibration=f"forced component fit on observations through {init_year}-{init_month:02d}",
        units="million km2",
        observations=dict(file=Path(obs_file).name, sha256=hashlib.sha256(Path(obs_file).read_bytes()).hexdigest(),
                          source="NSIDC Sea Ice Index (G02135)"),
        model_files={name: manifest[name]["sha256"] for name in ("transfer_operator.npz", "forced_sie_ensemble_mean.npz")},
        next_september=nxt, averages=averages,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1))
    write_index(folder)
    return path


def write_index(folder=FORECAST_DIR):
    """List of all issued forecasts, for the website."""
    rows = []
    for f in sorted(Path(folder).glob("[0-9][0-9][0-9][0-9]-[0-9][0-9].json")):
        r = json.loads(f.read_text())
        n = r["next_september"]
        rows.append(dict(init=r["init"], status=r["status"], issued=r["issued"], target_year=n["target_year"],
                         mean=n["mean"], sd=n["sd"], low95=n["low95"], high95=n["high95"],
                         p_above_forced=n["p_above_forced"], file=f.name))
    (Path(folder) / "index.json").write_text(json.dumps(rows, indent=1))
    return rows
