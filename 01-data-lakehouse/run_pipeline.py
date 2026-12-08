"""Examples: python 01-data-lakehouse/run_pipeline.py --load-date 2024-01-31 (or --all)."""
import argparse
import json
from pipeline import ROOT, connect, run_batch


def main():
    parser = argparse.ArgumentParser(description='Process one dated batch through Bronze, Silver and Gold.')
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--load-date', help='ISO month-end simulated arrival date, e.g. 2024-01-31')
    choice.add_argument('--all', action='store_true', help='Replay batches in date order, one batch at a time')
    parser.add_argument('--lake-directory', help='Optional separate DuckLake directory')
    args = parser.parse_args()
    dates = [args.load_date] if args.load_date else sorted(p.name for p in (ROOT/'data/batches').iterdir() if p.is_dir())
    con = connect(args.lake_directory)
    try:
        for load_date in dates:
            report = run_batch(con, load_date)
            print(json.dumps({k:v for k,v in report.items() if k not in ['quality','checks']}), flush=True)
    finally:
        con.close()


if __name__=='__main__':
    main()
