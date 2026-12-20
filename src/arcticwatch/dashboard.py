"""Build the data file read by the website (site/data/latest.json)."""
import datetime
import json
from functools import lru_cache

import numpy as np

from . import transfer_operator as to
from .config import MODELS_DIR, ROOT, SEPTEMBER
from .forced import forced_component
from .forecast import forecast, forecast_average

FIRST_TRACK_YEAR = 1989          # earliest init year shown in the track record
AVERAGES = (2, 3, 5)             # multi-year means shown on the forecast page


@lru_cache
def _paper():
    with np.load(MODELS_DIR / "to_paper_statistics.npz") as f:
        return {k: f[k].astype(float) for k in f.files}


def skill(month, T=1, tau=0):
    """Published skill of one model (start month, averaging time, lag).

    Skillful: R2 beats persistence and its 95% interval is above zero.
    Reliable: the 95% interval of reliability contains 1.
    """
    p, i = _paper(), (month - 1, T - 1, tau)
    r2, lo, hi = p["r2"][i], *p["r2_interval"][i]
    rel, rlo, rhi = p["reliability"][i], *p["reliability_interval"][i]
    return dict(r2=round(r2, 2), r2_interval=[round(lo, 2), round(hi, 2)],
                reliability=round(rel, 2), reliability_interval=[round(rlo, 2), round(rhi, 2)],
                skillful=bool(lo > 0 and r2 > p["r2_persistence"][i]), reliable=bool(rlo <= 1 <= rhi))


def build(years, extent, init_year, init_month):
    """Everything the forecast and skill pages show, as one dict."""
    row = lambda y: [None if not np.isfinite(v) else round(float(v), 2) for v in extent[y - years[0]]]
    nxt = forecast(years, extent, init_year, init_month, taus=[0])[0]
    nxt["skill"] = skill(init_month)

    averages = []
    for T in AVERAGES:
        a = forecast_average(years, extent, init_year, init_month, T)
        a["skill"] = skill(init_month, T, T - 1)
        averages.append(a)

    track = []
    for y in range(FIRST_TRACK_YEAR, init_year):
        r = forecast(years, extent, y, init_month, taus=[0])[0]
        obs = extent[r["target_year"] - years[0], SEPTEMBER - 1]
        track.append(dict(target=r["target_year"], mean=r["mean"], sd=r["sd"], forced=r["forced_september"],
                          obs=round(float(obs), 2) if np.isfinite(obs) else None))

    september = extent[:, SEPTEMBER - 1]
    ahead = list(range(nxt["target_year"], nxt["target_year"] + 6))
    forced_ahead = forced_component(years, september, SEPTEMBER, init_year, ahead)
    baseline = (years >= 1981) & (years <= 2010)
    mu, sigma = to.september_scale()
    return dict(
        init=f"{init_year}-{init_month:02d}", built=datetime.date.today().isoformat(),
        next=nxt, averages=averages, track=track,
        forced_ahead=[dict(year=y, forced=round(float(v), 2)) for y, v in zip(ahead, forced_ahead)],
        september=[dict(year=int(y), obs=round(float(v), 2)) for y, v in zip(years, september) if np.isfinite(v)],
        monthly={int(y): row(y) for y in years if np.isfinite(extent[y - years[0]]).any()},
        monthly_average_1981_2010=[round(float(v), 2) for v in np.nanmean(extent[baseline], axis=0)],
        bin_values=[round(float(v), 3) for v in to.bin_values()],
        climatology_pdf=[round(float(v), 5) for v in _paper()["climatology_pdf"][0]],
        september_scale=[float(mu), float(sigma)],
        skill_single=[[skill(m, 1, tau) for tau in range(10)] for m in range(1, 13)],
        skill_average=[[skill(m, T, T - 1) for T in range(1, 11)] for m in range(1, 13)],
    )


def write(data, path=ROOT / "site" / "data" / "latest.json"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return path
