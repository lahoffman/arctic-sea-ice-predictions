# arcticWATCH

Operational forecasts of September Arctic sea ice extent, based on Hoffman, Massonnet and Sticker (2025), https://doi.org/10.1029/2025JH000669.

Work in progress. The repository is being reorganized into a small forecasting package and website.

| Folder | What it holds |
|---|---|
| `models/` | Frozen trained models (transfer operator, neural network, CMIP6 forced component) |
| `tests/` | Checks that the frozen models reproduce the original results. Run `pytest tests` |
| `old-version/` | The original analysis scripts from the paper, unchanged |

Original data and scripts are archived at https://doi.org/10.5281/zenodo.16143257.
