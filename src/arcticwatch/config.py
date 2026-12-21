"""Fixed settings shared by all modules."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"

FIRST_FIT_YEAR = 1978   # start of the calibration window, as in the paper
SEPTEMBER = 9

OBS_DIR = ROOT / "data" / "observations"
NSIDC_URL = ("https://noaadata.apps.nsidc.org/NOAA/G02135/seaice_analysis/"
             "Sea_Ice_Index_Monthly_Data_with_Statistics_G02135_v4.0.xlsx")

FIRST_ISSUE_DAY = 7     # a new month is not issued before this day, to let NSIDC settle its value
