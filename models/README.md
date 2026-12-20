# models

Frozen copies of the trained models. Inference needs only numpy.

| File | What it is |
|---|---|
| `transfer_operator.npz` | Transfer operator, bin edges, training mean and sigma |
| `nn1d_weights.npz` | 1D neural network weights (1200 networks), bin centers, training mean and sigma |
| `forced_sie_ensemble_mean.npz` | CMIP6 ensemble-mean sea ice extent per model, 1850 to 2100 |
| `to_paper_statistics.npz` | Published skill and reliability of the transfer operator, and the climatological distribution |
| `MANIFEST.json` | Origin, checksum and regeneration cost of each file |

Do not edit these files. `freeze_artifacts.py` rebuilds them from the original data (Zenodo 10.5281/zenodo.16143257). Run `pytest tests` to check them against the original outputs.
