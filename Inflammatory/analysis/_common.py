"""
_common.py
==========
Shared wiring for the derivative-analysis scripts.

Single source of truth for the three things that used to be duplicated (and
drift) across every script in this folder:

  1. WHERE a run's outputs live. No hardcoded absolute paths: taken from
     --output-root, else paths.OUTPUT_ROOT in Inflammatory/Config.yaml.
  2. Each face's ITA / Fitzpatrick band. Read from the pipeline's own
     metadata_<id>.csv, NOT from hand-maintained side files, so the figures
     and the tables are banded identically by construction.
  3. WHICH file is grade 0. Since the dose re-anchoring, grade 0 is rendered
     through the same recipe path as grades 1-4 and saved as cea_<id>_0.
     Reading the clean reconstruction ({id}.png.jpeg) instead would put a
     code-path difference into the 0->1 derivative.
"""

import argparse
from pathlib import Path

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
PIPELINE_CONFIG = REPO_ROOT / "Inflammatory" / "Config.yaml"


def resolve_paths(save_subdir, description=""):
    """(output_root, metrics_csv, save_folder) from argv / pipeline config."""
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--output-root", default=None,
                    help="run folder containing one subfolder per face")
    ap.add_argument("--metrics-csv", default=None,
                    help="multichannel_metrics.csv (default: alongside the run)")
    ap.add_argument("--save-folder", default=None,
                    help="where figures are written")
    args, _ = ap.parse_known_args()

    root = args.output_root
    if root is None and PIPELINE_CONFIG.exists():
        with open(PIPELINE_CONFIG, encoding="utf-8") as f:
            root = (yaml.safe_load(f) or {}).get("paths", {}).get("OUTPUT_ROOT")
    if not root:
        raise SystemExit("No run folder. Pass --output-root, or set "
                         "paths.OUTPUT_ROOT in Inflammatory/Config.yaml")
    root = Path(root)
    if not root.exists():
        raise SystemExit(f"Run folder does not exist: {root}")

    metrics = (Path(args.metrics_csv) if args.metrics_csv
               else root.parent / "derivative_analysis" / "multichannel_metrics.csv")
    save = Path(args.save_folder) if args.save_folder else root.parent / save_subdir
    save.mkdir(parents=True, exist_ok=True)

    print(f"[paths] run     = {root}")
    print(f"[paths] metrics = {metrics}")
    print(f"[paths] figures = {save}")
    return root, metrics, save


def load_face_index(output_root):
    """One row per face: face_id, ita, ita_band, fitzpatrick.

    Built from the sweep's own metadata_<id>.csv files, so there is exactly one
    definition of each face's skin-tone band in the project.
    """
    rows = []
    for p in sorted(Path(output_root).glob("*/metadata_*.csv")):
        try:
            d = pd.read_csv(p)
        except Exception as exc:
            print(f"  [warn] unreadable {p.name}: {exc}")
            continue
        if d.empty:
            continue
        r = d.iloc[0]
        rows.append({
            "face_id":     str(r["face_id"]).zfill(6),
            "ita":         float(r["ita"]),
            "ita_band":    r.get("ita_band"),
            "fitzpatrick": r.get("fitzpatrick_est"),
        })
    if not rows:
        raise SystemExit(f"No metadata_*.csv under {output_root} — run the sweep first")
    idx = pd.DataFrame(rows).drop_duplicates("face_id").reset_index(drop=True)
    print(f"[index] {len(idx)} faces from metadata_*.csv")
    return idx


# Clean-render names, kept only so pre-2026-12-29 output folders still open.
GRADE0_LEGACY_EXTS = (".png.jpeg", ".png.jpg", ".png.exr", ".jpeg", ".jpg", ".png")


def grade_image_candidates(face_dir, face_id, grade):
    """Disk locations for one grade, best first.

    Grade 0 resolves to cea_<id>_0 first -- the dose-0 render -- and only falls
    back to the clean reconstruction for legacy folders.
    """
    face_dir = Path(face_dir)
    paths = [face_dir / f"cea_{face_id}_{grade}{e}"
             for e in (".png", ".jpg", ".jpeg", ".exr")]
    if grade == 0:
        paths += [face_dir / f"{face_id}{e}" for e in GRADE0_LEGACY_EXTS]
    return paths


# ── Grade-step referencing ───────────────────────────────────────────────────
# CEA and IGA score against CLEAR skin, not against the previous visit, so the
# default everywhere is cumulative: every grade referenced back to grade 0.
# That also matches metadata_<id>.csv, whose delta_a/b/L_star are all measured
# against the clean render.
#
# Consecutive steps answer a different question -- are adjacent grades
# separable on this skin tone -- and are kept as a secondary variant. Their
# dose increments are UNEQUAL (+0.15, +0.25, +0.40, +0.70 physical Vb), so
# step_label() prints the increment to stop a bigger step reading as a
# bigger effect.
CUMULATIVE_STEPS  = [(0, 1), (0, 2), (0, 3), (0, 4)]
CONSECUTIVE_STEPS = [(0, 1), (1, 2), (2, 3), (3, 4)]


def resolve_steps():
    """(mode, steps) from --steps cumulative|consecutive. Default cumulative."""
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--steps", choices=("cumulative", "consecutive"),
                    default="cumulative")
    args, _ = ap.parse_known_args()
    steps = CUMULATIVE_STEPS if args.steps == "cumulative" else CONSECUTIVE_STEPS
    print(f"[steps] {args.steps}: {steps}")
    return args.steps, steps


def load_doses():
    """{grade: dose} from severity_parameter in Inflammatory/Config.yaml."""
    if not PIPELINE_CONFIG.exists():
        return {}
    with open(PIPELINE_CONFIG, encoding="utf-8") as f:
        sev = (yaml.safe_load(f) or {}).get("severity_parameter", {}) or {}
    out = {}
    for k, v in sev.items():
        try:
            out[int(str(k).split("_")[1])] = float(v)
        except (ValueError, IndexError):
            continue
    return out


def step_label(a, b, doses=None):
    """'0\u21922' plus the physical dose that step covers."""
    base = f"{a}\u2192{b}"
    if not doses or a not in doses or b not in doses:
        return base
    return f"{base}\n(+{100 * (doses[b] - doses[a]):.0f}% Vb)"


def mode_subfolder(save_folder, mode):
    """Keep cumulative and consecutive figures side by side, not overwriting."""
    out = Path(save_folder) / mode
    out.mkdir(parents=True, exist_ok=True)
    return out
