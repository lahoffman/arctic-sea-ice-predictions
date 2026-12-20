"""Command line.

    arcticwatch fetch
    arcticwatch forecast [--obs FILE] [--init YYYY-MM] [--json OUT]
    arcticwatch site [--obs FILE] [--init YYYY-MM]
"""
import argparse
import json

from .forecast import forecast
from .observations import fetch, latest_month, read_monthly_extent, snapshots


def main():
    parser = argparse.ArgumentParser(prog="arcticwatch")
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("forecast", help="forecast September extent from an NSIDC workbook")
    f.add_argument("--obs", help="NSIDC workbook (default: latest snapshot in data/observations)")
    f.add_argument("--init", help="last complete month, YYYY-MM (default: latest in the file)")
    f.add_argument("--json", help="write the forecasts to this file")
    w = sub.add_parser("site", help="write site/data/latest.json for the website")
    w.add_argument("--obs")
    w.add_argument("--init")
    sub.add_parser("fetch", help="download the latest NSIDC workbook into data/observations")
    args = parser.parse_args()

    if args.command == "fetch":
        path, changed = fetch()
        year, month = latest_month(*read_monthly_extent(path))
        print(f"Using {path.name}. Latest month in file: {year}-{month:02d}. {len(changed)} revised values.")
        for y, m, old, new in changed:
            print(f"  {y}-{m:02d}: {old} -> {new}")
        return

    obs = args.obs or (snapshots() or [None])[-1]
    if obs is None:
        parser.error("no snapshot in data/observations; run 'arcticwatch fetch' or pass --obs")
    years, extent = read_monthly_extent(obs)
    year, month = map(int, args.init.split("-")) if args.init else latest_month(years, extent)
    if args.command == "site":
        from . import dashboard
        print("Wrote", dashboard.write(dashboard.build(years, extent, year, month)))
        return
    rows = forecast(years, extent, year, month)

    print(f"Initialized {year}-{month:02d}: observed {rows[0]['observed_init']} Mkm2, "
          f"forced {rows[0]['forced_init']}, standardized residual {rows[0]['residual_init_standardized']}")
    print("target  lead(mo)  forced   mean    sd   median  95% range     P(above forced)")
    for r in rows:
        print(f"{r['target_year']}   {r['lead_months']:5d}    {r['forced_september']:5.2f}  {r['mean']:5.2f}  {r['sd']:4.2f}  "
              f"{r['median']:5.2f}   {r['low95']:4.2f} to {r['high95']:4.2f}   {r['p_above_forced']:.0%}")
    if getattr(args, "json", None):
        with open(args.json, "w") as out:
            json.dump(rows, out, indent=1)


if __name__ == "__main__":
    main()
