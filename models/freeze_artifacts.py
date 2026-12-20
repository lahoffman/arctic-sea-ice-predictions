"""Freeze the trained models into small npz files and write MANIFEST.json.

Run once: python models/freeze_artifacts.py /path/to/data/transfer-operator
Add a file name (e.g. to_paper_statistics.npz) to rebuild only that file.
Values are copied as stored (float32). Nothing is retrained or rescaled.
"""
import glob
import hashlib
import json
import os
import sys

import h5py
import netCDF4 as nc
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TO_FILE = "M_transfer_operator_3sigma_sie2sie_mon2sep_normTR_TVT_cmip6_185001-201412_vX.nc"
FORCED_FILE = "siextent_SImon_models_concat_hist_ssp585_rXi1p1f1_ARCTIC_TF_T_RMMM_NORM_mon2sep_gn_185001-210012.nc"
TRAIN_FILE = "siextentn_SImon_models_historical_rXi1p1f1_ARCTIC_TF_T_RMMM_NORM2_mon2sep_gn_185001-201412.nc"
NN_DIR = "M_NN_1D_sie2sie/model_output"
MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
TIME_FRAMES = ["YEAR", "JFM", "AMJ", "JAS", "OND"] + MONTHS


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def raw(ds, name):
    """Variable as a plain array, NaN where masked."""
    return np.ma.filled(ds[name][:], np.nan)


def freeze_transfer_operator(src):
    ds = nc.Dataset(os.path.join(src, TO_FILE))
    return dict(
        transfer_operator=raw(ds, "transfer_operator"),  # [time_frame, T, tau, bin_in, bin_out]
        bin_edges=raw(ds, "transfer_bins"),               # [23, time_frame], standardized units
        mu=raw(ds, "miu_tr")[0, :, 0, :],                 # [time_frame, T], Mkm2
        sigma=raw(ds, "sigma_tr")[0, :, 0, :],            # [time_frame, T], Mkm2
        time_frames=np.array(TIME_FRAMES),
    )


def freeze_forced(src):
    ds = nc.Dataset(os.path.join(src, FORCED_FILE))
    return dict(
        ensemble_mean=raw(ds, "sie_ensemble_mean"),       # [model, time_frame, year, T], Mkm2
        years=np.arange(1850, 2101),
        models=np.array(["ACCESS-CM2", "ACCESS-ESM1-5", "CanESM5", "IPSL-CM6A-LR", "MIROC6", "MRI-ESM2-0"]),
        members=np.array([10, 40, 25, 7, 50, 5]),         # weights of the multi-model mean
        time_frames=np.array(TIME_FRAMES),
    )


def nn_norm_stats(src):
    """Training mean and sigma used by the NN scripts (148 training members)."""
    ds = nc.Dataset(os.path.join(src, TRAIN_FILE))
    anom = raw(ds, "sie_ensemble_anomaly").astype(float)
    starts = np.cumsum([0, 10, 40, 25, 33, 50])[1:5]      # first 5 members of 4 models are test data
    test = np.concatenate([np.arange(s, s + 5) for s in starts])
    train = np.setdiff1d(np.arange(anom.shape[0]), test)
    return np.nanmean(anom[train], axis=(0, 2)), np.nanstd(anom[train], axis=(0, 2))


def freeze_nn1d(src):
    out = {}
    files = sorted(glob.glob(os.path.join(src, NN_DIR, "model_1DNN_sie2sie_*.h5")))
    for path in files:
        key = os.path.basename(path)[len("model_1DNN_sie2sie_"):-3]   # e.g. JUL_tau0_T0
        with h5py.File(path, "r") as f:
            cfg = json.loads(f.attrs["model_config"])
            dense = [l["config"]["name"] for l in cfg["config"]["layers"] if l["class_name"] == "Dense"]
            for i, name in enumerate(dense):
                out[f"{key}/W{i}"] = f["model_weights"][name][name]["kernel:0"][()]
                out[f"{key}/b{i}"] = f["model_weights"][name][name]["bias:0"][()]
    mu, sigma = nn_norm_stats(src)
    out["mu"], out["sigma"] = mu, sigma                   # [time_frame, T], Mkm2
    out["bin_centers"] = np.load(os.path.join(src, NN_DIR, "bin_centers.npz"))["bins"]
    out["time_frames"] = np.array(TIME_FRAMES)
    return out, files


def freeze_paper_statistics(src):
    """Skill of the TO on observations (paper Fig. 4) and the climatological September distribution."""
    ci = nc.Dataset(os.path.join(src, "performance_CI_TO1D_NN2D_OBS.nc"))
    perf = nc.Dataset(os.path.join(src, "TO_sie2sie_performance_obs.nc"))
    to = nc.Dataset(os.path.join(src, TO_FILE))
    september = raw(to, "train_standardized")[:, 13]          # [member, year, T]
    edges = raw(to, "transfer_bins")[:, 13]
    clim = np.array([np.histogram(september[:, :, T][np.isfinite(september[:, :, T])], bins=edges)[0] for T in range(10)])
    return dict(                                              # skill arrays are [month, T, tau]
        r2=raw(ci, "to_cod"), r2_interval=raw(ci, "to_cod_CI"),
        reliability=raw(ci, "to_rel"), reliability_interval=raw(ci, "to_rel_CI"),
        r2_persistence=raw(perf, "persistence_cod")[5:],
        climatology_pdf=clim / clim.sum(axis=1, keepdims=True),   # [T, bin]
    )


def main(src, only=None):
    manifest = os.path.join(HERE, "MANIFEST.json")
    entries = json.load(open(manifest)) if only and os.path.exists(manifest) else {}

    def save(name, arrays, purpose, origin, origin_sha, regenerate):
        if only and name != only:
            return
        if callable(arrays):
            arrays = arrays()
        path = os.path.join(HERE, name)
        np.savez_compressed(path, **arrays)
        back = np.load(path)
        assert all(np.array_equal(back[k], v, equal_nan=v.dtype.kind == "f") for k, v in arrays.items())
        entries[name] = dict(purpose=purpose, version="1.0 (paper version, doi 10.1029/2025JH000669)",
                             origin=origin, origin_sha256=origin_sha, sha256=sha256(path),
                             bytes=os.path.getsize(path), load="numpy.load", regenerate=regenerate)

    save("transfer_operator.npz", lambda: freeze_transfer_operator(src),
         "Transfer operator: transition probabilities, bin edges, training mean and sigma",
         TO_FILE, sha256(os.path.join(src, TO_FILE)),
         "Needs the CMIP6 training arrays and old-version/scripts/M1_TO_1D_sie2sie.py. Minutes.")
    save("forced_sie_ensemble_mean.npz", lambda: freeze_forced(src),
         "CMIP6 ensemble-mean SIE per model, historical + SSP5-8.5, 1850 to 2100 (forced component)",
         FORCED_FILE, sha256(os.path.join(src, FORCED_FILE)),
         "Needs raw CMIP6 siextentn for 137 members. Hours plus download.")
    files = sorted(glob.glob(os.path.join(src, NN_DIR, "model_1DNN_sie2sie_*.h5")))
    h = hashlib.sha256()
    if not only or only == "nn1d_weights.npz":
        for p in files:
            h.update(sha256(p).encode())
    save("nn1d_weights.npz", lambda: freeze_nn1d(src)[0],
         "1D neural network (SIE to September SIE): weights of 1200 networks, bin centers, training mean and sigma",
         f"{NN_DIR}/model_1DNN_sie2sie_*.h5 (1200 files), bin_centers.npz, {TRAIN_FILE}", "sha256 of the sorted per-file sha256 list: " + h.hexdigest(),
         "Cannot be regenerated exactly (no random seed). Originals on Zenodo 10.5281/zenodo.16143257.")
    save("to_paper_statistics.npz", lambda: freeze_paper_statistics(src),
         "Published skill of the transfer operator on observations (R2, reliability, 95% intervals, persistence) "
         "and the climatological distribution of September residuals in the training data",
         "performance_CI_TO1D_NN2D_OBS.nc, TO_sie2sie_performance_obs.nc, " + TO_FILE,
         sha256(os.path.join(src, "performance_CI_TO1D_NN2D_OBS.nc")),
         "Needs the saved hindcasts and old-version/scripts/E2_EVAL_model_performance_TO1D_NN2D_OBS_CI.py.")
    with open(manifest, "w") as f:
        json.dump(entries, f, indent=2)
    for k, v in entries.items():
        print(f"{v['bytes']/1e6:6.2f} MB  {k}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
