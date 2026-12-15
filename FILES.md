# Project file index

What each file in this repo does, grouped by pipeline stage.
Update this file whenever a script is added, renamed or removed.

External code (not documented here): `BioSkin/` (skin model encoder/decoder), `FFHQ-UV/` (face albedo dataset and masks).

## Folder structure

```
Erythema-Progression/
├── Inflammatory/            # erythema generation + recipe experiments (run from this folder)
│   ├── Config.yaml
│   ├── erythema_sweep.py, batch_run.py, Binary_search_calibration_system.py, ...
│   └── analysis/            # post-hoc analysis of generated faces (standalone, absolute paths)
├── utils/                   # shared helpers, masks, skin-tone/ITA, diagnostic sweeps
├── Erythema Code/           # first prototype notebooks (reference only)
├── output/                  # all results (git-ignored)
├── logs/                    # daily work logs (git-ignored, local only)
├── FILES.md                 # this file
└── test.py                  # scratch
```

The generation and experiment scripts stay directly in `Inflammatory/` on purpose. Other code imports them as `Inflammatory.<module>` (including the unmerged `Bruising-/-contusion` branch), `batch_run.py` runs `erythema_sweep.py` by its filename, and the scripts load `Config.yaml` from the folder they're run from. Moving them means updating all of those references together.

## 1. Choosing the faces (skin-tone sampling)

| File | Purpose | Main output |
|---|---|---|
| `utils/skin_tone.py` | Builds the butterfly mask and computes each face's ITA (skin-tone angle), then assigns a Fitzpatrick band. | Used by other scripts |
| `utils/pre_scan_ita.py` | Run first. Scans all ~10k FFHQ-UV faces for ITA (about 10 min). | `ita_scan.csv` |
| `utils/strattified-sample.py` | Picks 200 faces per Fitzpatrick type I–VI from `ita_scan.csv` (seed 42). | `selected_identities_stratified.csv` |
| `utils/mask.py` | Builds the Gaussian or butterfly mask over the cheeks and nose where erythema is applied. | Mask array |

## 2. Generating erythema (BioSkin chromophore editing)

| File | Purpose | Main output |
|---|---|---|
| `Inflammatory/erythema_sweep.py` | **Main generator.** Adds erythema in chromophore space (never RGB): each CEA grade 0–4 is a fixed dose fraction from `severity_parameter`, rendered through the same recipe. Writes `metadata_<face_id>.csv` once, after the sweep (`batch_run.py` treats it as "done"). | Grade frames, `metadata_<face_id>.csv`, `erythema_sweep.csv`, control curves, chromophore composite |
| `Inflammatory/erythema_sweep_clean.py` | Older, shorter version of the sweep (pre dose re-anchoring). Nothing calls it; it still expects `AMP_START/STOP/STEP`, which the config no longer has. | Same as above |
| `Inflammatory/batch_run.py` | Runs `erythema_sweep.py` for many faces, either the stratified CSV or all faces, with `--start`/`--end` to split the work. | `output/1200-identities/<face_id>/` |
| `Inflammatory/Binary_search_calibration_system.py` | Holds the dose recipe (`build_recipe_props`, `apply_reciep`): Vb scaled by `1 + dose·mask`, φh/φm shifted by `PHI_H_DELTA`/`PHI_M_DELTA` ramped by dose/dose_max. No binary search any more; the filename is historical. | — |
| `Inflammatory/Config.yaml` | Paths, mask files, chromophore indices and sweep settings for this folder. | — |

## 3. Recipe experiments (which chromophore change produces redness)

| File | Purpose |
|---|---|
| `Inflammatory/hemoglobin_direction.py` | Sweeps haemoglobin alone and measures the redness response. Still expects `AMP_STEP`, which the config no longer has. |
| `Inflammatory/oxy_direction_test.py` | Holds haemoglobin fixed and sweeps only oxygenation, to see which direction makes the skin warmer or redder. |
| `Inflammatory/mixes_sweep.py` | `run_hemoglobin_oxy_direction`: renders and measures every grade for `erythema_sweep.py` (Δa\*/Δb\*/ΔL\* vs clean, φ-only floor a\*, requested/applied/realised ΔVb, clamp flag). |
| `utils/sweep_curve.py` | Diagnostic sweep of each chromophore separately, scaled to how much room that face has to change. Records a\*/L\*/b\* and ΔE2000, saves images at fixed sweep levels, and builds a grid per face. |
| `utils/redness_sanity_check.py` | Checks whether images are RGB or BGR so the redness formula uses the right channels. |

## 4. Analysis

| File | Purpose | Main output |
|---|---|---|
| `Inflammatory/analysis/master_csv.py` | Combines every `metadata_*.csv` file in `output/1200-identities`. | `master_metadata_1200.csv` |
| `Inflammatory/analysis/1000_identitites_analysis.ipynb` | Statistics notebook for the 1000-face run. | — |
| `Inflammatory/analysis/1200_identitites_analysis.ipynb` | Statistics notebook for the 1200-face run. | — |
| `Inflammatory/analysis/image_derivative_analysis_v2.py` | ΔL\*, Δa\*, Δb\* and ΔE\* between consecutive grades, inside the mask. | `output/derivative_analysis/multichannel_metrics.csv` and heatmaps |
| `Inflammatory/analysis/spatial_derivative_maps.py` | ΔE\* heatmaps for one representative face per Fitzpatrick type. Makes three figures: raw, normalised, and a ΔL\* grayscale version. | `output/derivative_maps/` |
| `Inflammatory/analysis/sobel_derivative_maps.py` | Sobel edge maps in X, Y and magnitude for each grade, one figure per face. | `output/derivative_maps_sobel/` |
| `Inflammatory/analysis/sobel_type_comparison.py` | Compares Sobel maps across Fitzpatrick types I–VI on one shared brightness scale, for absolute values and grade-to-grade changes. | `output/derivative_maps_sobel/type_comparison/` |
| `test.py` | Scratch file: merges derivative metrics with Fitzpatrick labels and builds summary tables. | `output/derivative_analysis/table*.csv` |

## 5. Helpers, settings and old code

| File | Purpose |
|---|---|
| `utils/helper.py` | Shared functions: a\* calculation, average value inside the mask, control-curve plots, chromophore composite figures. |
| `utils/grid_images.py` | Tiles a list of images into one grid image. |
| `utils/Config.yaml` | Config for the scripts in `utils/`. |
| `Erythema Code/erythema.ipynb`, `erythema11.ipynb` | Notebooks from the first prototype (kept for reference). |
| `.vscode/settings.json` | VS Code Python environment settings. |

## Removed (2026-12-08)

These were duplicates. They can be recovered from git history if needed.

| File | Replaced by |
|---|---|
| `Erythema Code/erythema_step1.py` | `Inflammatory/erythema_sweep.py` |
| `Erythema Code/erythema_sweep1.py` | `Inflammatory/erythema_sweep.py` |
| `utils/sweep2.py` | `utils/sweep_curve.py` |
| `Inflammatory/image_derivative_analysis.py` (v1, Δa\* only) | `Inflammatory/analysis/image_derivative_analysis_v2.py` |
