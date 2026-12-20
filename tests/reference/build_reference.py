"""Collect reference outputs of the original code into reference.npz (T = 1 only).

Run once: python tests/reference/build_reference.py /path/to/data/transfer-operator
"""
import os
import sys

import netCDF4 as nc
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def raw(path, name):
    return np.ma.filled(nc.Dataset(path)[name][:], np.nan)


def main(src):
    p = lambda f: os.path.join(src, f)
    cal = p("D_siextentn_TO_test_data_obs_residual_cmip6_hist_ssp585_deMT_fromMMM_nonstd_197901202412_vX.nc")
    to_perf = p("TO_sie2sie_performance_obs.nc")
    nn_perf = p("M_NN_1D_sie2sie/model_predictions/NN_1D_sie2sie_performance.nc")
    nn_ics = p("M_NN_1D_sie2sie/model_predictions/NN_1D_sie2sie_ICs.nc")
    series = p("prediction_full_detrend_1DTO.nc")
    fig7 = p("hindcast_extreme_TO_julyinit_2012_2020.nc")
    # stored order of the model axes is [time_frame, T, tau] whatever the dimension names say
    np.savez_compressed(
        os.path.join(HERE, "reference.npz"),
        # published calibration (fit on 1978 to 2024), [time_frame, year], Mkm2
        years=np.arange(1978, 2025),
        sie_obs=raw(cal, "sie_obs")[0],
        forced=raw(cal, "fit_mean_weighted")[0],
        residual=raw(cal, "residual_mean_weighted")[0],
        # TO, standardized September residual, [month, tau, target year 1978..2024]
        to_mean=raw(to_perf, "to_prediction_mean")[5:, 0],
        to_sd=raw(to_perf, "to_prediction_err")[5:, 0],
        # paper Fig. 7 (T = 1): July inits 1 to 10 years before 2012 and 2020, Mkm2
        fig7_years=np.array([2012, 2020]),
        fig7_mean=raw(fig7, "predto")[:, 0],
        fig7_sd=raw(fig7, "errto")[:, 0],
        # legacy time series (input-month sigma, init-year forced), [month, year 1979..2024]
        legacy_series_std=raw(series, "sie_prediction_residual"),
        legacy_series_abs=raw(series, "sie_prediction"),
        # NN 1D, standardized, [month, tau, target year 1980..2024]
        nn_mean=raw(nn_perf, "nn_prediction_mean_obs")[:, 0],
        nn_sd=raw(nn_perf, "nn_prediction_err_obs")[:, 0],
        # NN 1D response to prescribed inputs, [month, tau, input, bin]
        nn_ic_x=raw(nn_ics, "x_ics")[::5, 0],
        nn_ic_pdf=raw(nn_ics, "model_prediction_ics")[:, 0, :, ::5, :],
    )
    # multi-year means: T-year model at lag T-1 (the next T Septembers)
    diag = np.arange(10)
    np.savez_compressed(
        os.path.join(HERE, "reference_multiyear.npz"),
        sie_obs=raw(cal, "sie_obs"),                               # [T, time_frame, year 1978..2024]
        forced=raw(cal, "fit_mean_weighted"),
        residual=raw(cal, "residual_mean_weighted"),
        to_mean=raw(to_perf, "to_prediction_mean")[5:, diag, diag],  # [month, T, target year]
        to_sd=raw(to_perf, "to_prediction_err")[5:, diag, diag],
    )


if __name__ == "__main__":
    main(sys.argv[1])
