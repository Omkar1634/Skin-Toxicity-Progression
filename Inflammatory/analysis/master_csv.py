"""
master_csv.py
=============
Concatenate every metadata_<id>.csv in a run into one table.

    python master_csv.py                       # run folder from Config.yaml
    python master_csv.py --output-root <path>  # or point it somewhere
"""

import glob
import os

import pandas as pd

from _common import resolve_paths

OUTPUT_ROOT, _METRICS_CSV, SAVE_FOLDER = resolve_paths("derivative_analysis", __doc__)

csvs = sorted(glob.glob(os.path.join(str(OUTPUT_ROOT), "*", "metadata_*.csv")))
if not csvs:
    raise SystemExit(f"No metadata_*.csv under {OUTPUT_ROOT} — run the sweep first")

master = pd.concat([pd.read_csv(f) for f in csvs], ignore_index=True)

out_path = os.path.join(str(SAVE_FOLDER), f"master_metadata_{os.path.basename(str(OUTPUT_ROOT))}.csv")
master.to_csv(out_path, index=False)
print(f"{len(master)} rows, {master['face_id'].nunique()} faces -> {out_path}")
