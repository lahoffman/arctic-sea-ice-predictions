# arcticWATCH

Monthly forecasts of September Arctic sea ice extent, with a public page at
https://lahoffman.github.io/arctic-sea-ice-predictions/.

The method is the transfer operator of Hoffman, Massonnet and Sticker (2025),
https://doi.org/10.1029/2025JH000669. No model is retrained here. The trained
models are stored in `models/` and only applied to new observations.

## What happens each month

A GitHub Actions job (`.github/workflows/update.yml`) runs `arcticwatch update` every day from the 7th to the 14th, and again on the 21st and 28th as a fallback. Once a month is issued, later runs do nothing. Each run

1. downloads the NSIDC Sea Ice Index workbook and checks it,
2. finds the newest complete month,
3. issues the forecast for that month if it has not been issued yet,
4. saves it in `forecasts/` and rebuilds the page.

If any step fails, nothing is published and the page keeps the last good forecast.
GitHub emails you about the failed run, and the page shows a notice once the forecast is out of date.

## Run it yourself

```bash
conda create -n ice-predict python=3.12 -y
conda activate ice-predict
pip install -e ".[dev]"

pytest tests                          # the frozen models reproduce the paper's results
arcticwatch update                    # fetch, forecast, archive, rebuild site data
arcticwatch forecast --init 2024-07   # print a forecast for any past month
arcticwatch update --init 2024-07     # archive a past month as a reconstructed forecast
```

To look at the page locally:

```bash
cp -r forecasts site/ && python -m http.server -d site
```

## Sea Ice Outlook reports

When the forecast uses May, June, July or August data, the monthly job also writes a draft report
for the matching Outlook round (June, July, August, September) in `reports/<year>/<round>/`, converts it to
a PDF, and opens a GitHub issue so you get an email. Nothing is ever submitted for you.

```bash
arcticwatch report --init 2027-05            # draft the June report by hand
arcticwatch report-status 2027 june reviewed # then: submitted, published
```

- The wording lives in `templates/sio_report.md`. Words starting with `$` are filled in automatically. The PDF layout is in `templates/sio_style.html`.
- Each spring, put the new deadlines in `templates/sio_settings.json` from the Outlook call for contributions.
- A draft is regenerated freely. Once marked reviewed or later, it is never overwritten.

## Folders

| Folder | What it holds |
|---|---|
| `src/arcticwatch/` | The code: observations, forced trend, transfer operator, forecast, archive, site data |
| `models/` | Frozen trained models and the published skill table, with checksums |
| `data/observations/` | NSIDC workbooks as downloaded, one per change in the data |
| `forecasts/` | Every issued forecast, one file per start month, never overwritten |
| `site/` | The web page. It reads `site/data/latest.json` |
| `templates/`, `reports/` | Sea Ice Outlook template and the generated reports |
| `tests/` | Checks against the original results |
| `old-version/` | The original analysis scripts from the paper, unchanged |

## Good to know

- Forecasts use only observations available at the time, including for the forced trend.
- A forecast is "operational" if it was issued from the newest data, "reconstructed" if computed later.
- GitHub pauses scheduled jobs after 60 days without activity in a repository. The monthly commit prevents this. If the job ever stops, re-enable it under the Actions tab.
- First-time setup on GitHub: Settings, Pages, set Source to "GitHub Actions".

## Credits

Observations: Sea Ice Index, Version 4, National Snow and Ice Data Center, https://doi.org/10.7265/a98x-0f50.
Climate model output: CMIP6. Original data and scripts: https://doi.org/10.5281/zenodo.16143257.
Funded by the European Union (ERC, Arctic WATCH, 101040858). Code under the MIT license.
