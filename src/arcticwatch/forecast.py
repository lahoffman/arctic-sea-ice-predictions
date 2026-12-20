"""September sea ice extent forecasts from the latest complete monthly observation."""
import numpy as np

from . import transfer_operator as to
from .config import SEPTEMBER
from .forced import forced_component, trailing_mean
from .observations import known_at


def target_year(init_year, init_month, tau):
    """September being forecast. January to August inits target the same year, later inits the next."""
    return init_year + tau + (1 if init_month >= SEPTEMBER else 0)


def lead_months(init_month, tau):
    """Months from the initialization month to the target September."""
    return (SEPTEMBER - init_month) % 12 + 12 * tau + (12 if init_month == SEPTEMBER else 0)


def forecast(years, extent, init_year, init_month, taus=range(10)):
    """Transfer operator forecasts of September extent for the next 10 Septembers.

    Only observations up to (init_year, init_month) are used, including for the
    calibration of the forced component.

    Args:
        years, extent: observed record, extent[year, month-1] in Mkm2.
        init_year, init_month: last complete observed month.

    Returns a list of dicts, one per target September, extents in Mkm2.
    """
    seen = known_at(years, extent, init_year, init_month)
    observed = seen[init_year - years[0], init_month - 1]
    if not np.isfinite(observed):
        raise ValueError(f"No observation for {init_year}-{init_month:02d}")

    forced_init = forced_component(years, seen[:, init_month - 1], init_month, init_year, [init_year])[0]
    z = to.standardize(observed - forced_init, init_month)
    mu, sigma = to.september_scale()

    out = []
    for tau in taus:
        target = target_year(init_year, init_month, tau)
        forced = forced_component(years, seen[:, SEPTEMBER - 1], SEPTEMBER, init_year, [target])[0]
        pdf = to.september_pdf(init_month, tau, z)
        s = to.summarize(pdf)
        extent_of = lambda v: round(float(v * sigma + mu + forced), 3)
        out.append(dict(
            init=f"{init_year}-{init_month:02d}", target_year=int(target), lead_months=lead_months(init_month, tau),
            observed_init=round(float(observed), 3), forced_init=round(float(forced_init), 3),
            residual_init_standardized=round(float(z), 3), forced_september=round(float(forced), 3),
            mean=extent_of(s["mean"]), sd=round(float(s["sd"] * sigma), 3), median=extent_of(s["median"]),
            low95=extent_of(s["low"]), high95=extent_of(s["high"]),
            p_above_forced=round(s["p_above_forced"], 3),
            pdf_standardized=[round(float(p), 5) for p in pdf],
        ))
    return out


def forecast_average(years, extent, init_year, init_month, T):
    """Forecast of the mean September extent over the next T Septembers.

    Uses the T-year model: the input is the mean of the init month over the last
    T years, the output the mean of the T Septembers that follow.

    Returns a dict, extents in Mkm2.
    """
    seen = known_at(years, extent, init_year, init_month)
    i = init_year - years[0]
    observed = trailing_mean(seen[:, init_month - 1], T)[i]
    forced_init = forced_component(years, seen[:, init_month - 1], init_month, init_year, [init_year], T)[0]
    z = to.standardize(observed - forced_init, init_month, T)

    last = target_year(init_year, init_month, T - 1)
    forced = forced_component(years, seen[:, SEPTEMBER - 1], SEPTEMBER, init_year, [last], T)[0]
    pdf = to.september_pdf(init_month, T - 1, z, T)
    s = to.summarize(pdf)
    mu, sigma = to.september_scale(T)
    extent_of = lambda v: round(float(v * sigma + mu + forced), 3)
    return dict(
        init=f"{init_year}-{init_month:02d}", years=T, first_september=int(last - T + 1), last_september=int(last),
        residual_init_standardized=round(float(z), 3), forced_september=round(float(forced), 3),
        mean=extent_of(s["mean"]), sd=round(float(s["sd"] * sigma), 3), median=extent_of(s["median"]),
        low95=extent_of(s["low"]), high95=extent_of(s["high"]), p_above_forced=round(s["p_above_forced"], 3),
        pdf_standardized=[round(float(p), 5) for p in pdf],
    )
