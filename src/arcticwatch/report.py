"""Draft Sea Ice Outlook reports from the forecast (never submitted automatically)."""
import calendar
import datetime
import json
import shutil
from pathlib import Path
from string import Template

import numpy as np

from .config import ROOT, SEPTEMBER
from .dashboard import skill
from .forecast import forecast
from .observations import known_at

TEMPLATES = ROOT / "templates"
REPORTS = ROOT / "reports"
STATUSES = ("draft", "reviewed", "submitted", "published")


def settings():
    return json.loads((TEMPLATES / "sio_settings.json").read_text())


def round_for_month(month):
    """Name of the outlook round that uses data through `month`, or None."""
    for name, r in settings()["rounds"].items():
        if r["data_through_month"] == month:
            return name
    return None


def linear_trend_1979_2014(years, extent, target_year):
    """September extent in `target_year` from the 1979 to 2014 linear trend, and its residual sd."""
    sep = extent[:, SEPTEMBER - 1]
    use = (years >= 1979) & (years <= 2014) & np.isfinite(sep)
    line = np.polyfit(years[use], sep[use], 1)
    return float(np.polyval(line, target_year)), float(np.std(sep[use] - np.polyval(line, years[use])))


def hindcast_lags(years, extent, init_year, init_month):
    """Forecasts of the same September from this month 0 to 9 years earlier (Figure 2)."""
    return [forecast(years, extent, init_year - n, init_month, taus=[n])[0] for n in range(10)]


def figure2(lags, linear, linear_sd, last_september, path):
    """Predictions of the target September against hindcast lag, as in earlier reports."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    f, target = lags[0], lags[0]["target_year"]
    n = np.arange(1, 11)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.axhline(last_september[1], color="tab:blue", lw=1.2, label=f"SEP {last_september[0]}")
    ax.axhline(linear, color="0.6", lw=1, label="LINEAR TREND")
    for k in (-2, -1, 1, 2):
        ax.axhline(linear + k * linear_sd, color="0.8", lw=0.8, label="LINEAR STDEV" if k == -2 else None)
    ax.errorbar(n, [r["mean"] for r in lags], yerr=[r["sd"] for r in lags], fmt=".", color="tab:red",
                lw=1, capsize=2, label="PREDICTION")
    ax.set_xlabel("hindcast lag, N [years]")
    ax.set_ylabel("sea ice extent [10$^6$km$^2$]")
    ax.set_xlim(0, 11)
    ax.set_title(f"PREDICTION OF SEPTEMBER {target} SIE, INITIALIZED "
                 f"{calendar.month_abbr[int(f['init'][5:])].upper()} {target}-N+1 YEARS", fontsize=10)
    ax.text(1.02, 0.5, f"MEAN: {f['mean']:.2f}\nSTDEV: {f['sd']:.2f}\nMEDIAN: {f['median']:.2f}\n"
            f"LOW ERR BOUND: {f['low95']:.2f}\nHIGH ERR BOUND: {f['high95']:.2f}\nLINEAR: {linear:.2f}\n"
            f"SEP {last_september[0]}: {last_september[1]:.2f}", transform=ax.transAxes, fontsize=9, va="center")
    ax.legend(loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def insights(f, previous):
    """Factual sentences for 'Further Insights'. Interpretation is left to the author."""
    z = f["residual_init_standardized"]
    month = calendar.month_name[int(f["init"][5:])]
    text = (f"The observed SIE used to initialize this prediction ({month} {f['init'][:4]}, {f['observed_init']:.2f} Mkm²) is "
            f"{abs(z):.1f} standard deviations {'above' if z > 0 else 'below'} what our model sees as the forced term "
            f"({f['forced_init']:.2f} Mkm²). The forced September SIE for {f['target_year']} is {f['forced_september']:.2f} Mkm², "
            f"and the model gives a {round(f['p_above_forced'] * 100)}% chance that September SIE will be above it.")
    if previous:
        change = f["mean"] - previous["mean"]
        text += (f" Our previous submission (initialized {previous['init']}) predicted {previous['mean']:.2f} +/- {previous['sd']:.2f} Mkm², "
                 f"so this prediction is {abs(change):.2f} Mkm² {'higher' if change > 0 else 'lower'}.")
    return text + "\n\n*[Author to add interpretation before submitting.]*"


def draft(years, extent, init_year, init_month, obs_file=None, folder=REPORTS, today=None):
    """Write the draft report for the round that uses data through `init_month`.

    Creates reports/<year>/<round>/ with report.md, both figures, summary.json and
    status.json. An existing report that is past "draft" is left untouched.

    Returns the folder.
    """
    name = round_for_month(init_month)
    if name is None:
        raise ValueError(f"No Sea Ice Outlook round uses data through month {init_month}")
    cfg, today = settings(), today or datetime.date.today()
    lags = hindcast_lags(years, extent, init_year, init_month)
    f = lags[0]
    out = Path(folder) / str(f["target_year"]) / name
    status_file = out / "status.json"
    if status_file.exists() and json.loads(status_file.read_text())["status"] != "draft":
        raise FileExistsError(f"{out} is already {json.loads(status_file.read_text())['status']} and is not regenerated")
    out.mkdir(parents=True, exist_ok=True)

    linear, linear_sd = linear_trend_1979_2014(years, extent, f["target_year"])
    sep = known_at(years, extent, init_year, init_month)[:, SEPTEMBER - 1]
    last = int(years[np.isfinite(sep)][-1])
    figure2(lags, linear, linear_sd, (last, float(sep[last - years[0]])), out / "figure2_prediction.png")
    shutil.copy(TEMPLATES / "sio_figure1_transfer_operator.png", out / "figure1_transfer_operator.png")

    rounds = list(cfg["rounds"])
    prev_dir = out.parent / rounds[rounds.index(name) - 1] if rounds.index(name) else None
    previous = json.loads((prev_dir / "summary.json").read_text())["forecast"] if prev_dir and (prev_dir / "summary.json").exists() else None
    published = cfg["published_skill_1979_2024"][str(init_month)]
    diff = f["mean"] - linear
    fields = dict(
        round_title=name.capitalize(), target_year=f["target_year"], author=cfg["author"], affiliation=cfg["affiliation"],
        today=today.isoformat(), status="draft", init_month_name=calendar.month_name[init_month], init_year=init_year,
        mean=f"{f['mean']:.2f}", sd=f"{f['sd']:.2f}", median=f"{f['median']:.2f}", low=f"{f['low95']:.2f}", high=f"{f['high95']:.2f}",
        linear=f"{linear:.2f}", trend_diff=f"{diff:+.2f}", trend_word="higher" if diff > 0 else "lower",
        acc=f"{published['acc']:.2f}", acc_detrended=f"{published['acc_detrended']:.2f}",
        reliability=f"{skill(init_month)['reliability']:.2f}", insights=insights(f, previous),
        accessed=today.strftime("%m-%d-%Y"),
    )
    (out / "report.md").write_text(Template((TEMPLATES / "sio_report.md").read_text()).substitute(fields))
    (out / "summary.json").write_text(json.dumps(dict(
        round=name, target_year=f["target_year"], deadline=cfg["rounds"][name]["deadline"], generated=today.isoformat(),
        observations=Path(obs_file).name if obs_file else None,
        forecast=dict(init=f["init"], mean=f["mean"], sd=f["sd"], median=f["median"], low95=f["low95"], high95=f["high95"],
                      forced_september=f["forced_september"], p_above_forced=f["p_above_forced"]),
        linear_trend_1979_2014=round(linear, 3), difference_from_linear_trend=round(diff, 3),
        hindcast_lags=[dict(init=r["init"], mean=r["mean"], sd=r["sd"]) for r in lags]), indent=1))
    status_file.write_text(json.dumps(dict(status="draft", updated=today.isoformat()), indent=1))
    return out


def set_status(target_year, round_name, status, folder=REPORTS, today=None):
    """Mark a report as draft, reviewed, submitted or published."""
    if status not in STATUSES:
        raise ValueError(f"status must be one of {STATUSES}")
    path = Path(folder) / str(target_year) / round_name / "status.json"
    path.write_text(json.dumps(dict(status=status, updated=(today or datetime.date.today()).isoformat()), indent=1))
    return path
