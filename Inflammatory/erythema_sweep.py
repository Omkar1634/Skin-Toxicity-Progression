#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
erythema_sweep.py
=================================================================================
Erythema pipeline with a SEVERITY SWEEP + a CHROMOPHORE-MAP COMPOSITE.
Built entirely on BioSkin's own I/O + inference wrappers. Edits the HEMOGLOBIN
CHROMOPHORE (skin_props col 1), never RGB — the decoder synthesizes the colour.

Outputs:
    progression/frame_00..NN      severity frames (00 = clean)
    erythema_progression_montage.jpeg
    erythema_sweep.csv
    erythema_control_curve.png
    erythema_chromophore_composite.png   <-- NEW: clean vs edited vs delta, all params

skin_props cols: 0 melanin | 1 hemoglobin | 2 epi_thickness | 3 eumelanin_ratio
                 4 oxygenation | 5 occlusion(AO, keep, never edit)
=================================================================================
"""


# =============================================================================
# IMPORTS
# =============================================================================

import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "0"          # 3090 only; hides 5070 Ti; kills DataParallel
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "true"

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import csv
import numpy as np
import torch
import cv2
import argparse
import datetime 
from utils.helper import  compute_a_star, compute_lab_star, in_mask_mean, make_chromophore_composite, PARAM_NAMES, PARAM_COLORMAPS, save_chromophore_column, save_montage, save_control_curve, save_control_allcurve, save_metadata_csv,ita_to_fitzpatrick, save_chromophore_maps
from Inflammatory.oxy_direction_test import run_oxy_direction_test
from Inflammatory.hemoglobin_direction import run_hemoglobin_direction
from Inflammatory.mixes_sweep import run_hemoglobin_oxy_direction
from utils.mask import butterfly_mask, build_gaussian_mask
from utils.skin_tone import face_ita
import yaml 
BIOSKIN_REPO = None

if BIOSKIN_REPO and BIOSKIN_REPO not in sys.path:
    sys.path.insert(0, BIOSKIN_REPO)

from bioskin.bioskin import BioSkinInference
import bioskin.utils.io as io

# =============================================================================
# CONFIG
# =========================================================================

MAX_WIDTH    = 800
BATCH_SIZE   = 512000

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="Config.yaml", help="YAML config path")
    return parser.parse_args()


def load_config(config_path):
    with open(config_path, "r", encoding="utf-8") as config_file:
        return yaml.safe_load(config_file)


def create_output_directory(output_root):
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = os.path.join(output_root, "progression", timestamp)
    os.makedirs(output_dir, exist_ok=True)
    return output_dir



# =============================================================================
# MAIN
# =============================================================================

def main():
    args = parse_args()
    config = load_config(args.config)
    paths = config["paths"]
    chromophore = config["chromophore_parameter"]
    amplitude = config["amplitude_parameter"]
    mask_config = config["mask_parameter"]
    face_id = os.path.splitext(os.path.basename(paths["ALBEDO_PATH"]))[0]


    bioskin_repo = paths.get("BIOSKIN_REPO")
    if bioskin_repo and bioskin_repo not in sys.path:
        sys.path.insert(0, bioskin_repo)

    from bioskin.bioskin import BioSkinInference
    import bioskin.utils.io as bioskin_io

    raw_out = paths["OUTPUT_DIR"]
    if os.path.basename(raw_out) == face_id:
        # batch runner already set output_root/000000/ — use it as-is
        output_dir = raw_out
        os.makedirs(output_dir, exist_ok=True)
    else:
        # interactive: keep existing timestamped behaviour
        output_dir = create_output_directory(raw_out)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cpu = device.type == "cpu"
    print(f"[init] device = {device}")

    bio_skin = BioSkinInference(paths["MODEL_PREFIX"], device=device,batch_size=BATCH_SIZE)
    image = bioskin_io.load_image(paths["ALBEDO_PATH"], max_width=MAX_WIDTH)
    if image is None:
        raise FileNotFoundError(paths["ALBEDO_PATH"])

    height, width = image.shape[:2]
    shape = image.shape
    reflectance = bioskin_io.vectorize_image(image, device=device)
    skin_props, _, reference_rgb, _, _, reconstruction_error = bio_skin.reconstruct(reflectance)
    #print(f"[p1] skin_props.shape = {tuple(skin_props.shape)}")
    #print(f"[p1] reconstruction error = {reconstruction_error.mean().item():.6f}")

    bioskin_io.save_tensor_to_image(os.path.join(output_dir, face_id + ".png"),reference_rgb, shape, channels=3, cpu=use_cpu)
    

    mask = butterfly_mask(height, width)
    mask_flat = torch.from_numpy(mask.reshape(-1)).to(device)
    inside = mask.reshape(-1) > 0.5
    outside = ~inside
    
    
    # ── single colour baseline: the CLEAN render ──────────────────
    clean_L_star, clean_a_star, clean_b_star = compute_lab_star(reference_rgb, inside)

    # ── dose schedule (severity_parameter = dose fraction per CEA grade) ──
    severity = config["severity_parameter"]
    grades = sorted((int(name.split("_")[1]), float(dose)) for name, dose in severity.items())
    if not grades or grades[0] != (0, 0.0):
        raise ValueError("severity_parameter must define grade_0: 0.0 (the null grade)")
    dose_max = max(dose for _, dose in grades)

    # ── save mask / chromo maps ────────────────────────────────────
    bioskin_io.save_tensor_to_image(os.path.join(output_dir, "mask_feathered"), mask_flat.float(), shape, channels=1, cpu=use_cpu)
    save_chromophore_maps(skin_props, skin_props, shape, output_dir, suffix=f"{face_id}")

    # ── ITA (banding variable only) + clean chromophores ──────────
    ita_result = face_ita(paths["ALBEDO_PATH"], mask)

    BLOOD_VOLUME_INDEX = chromophore["VB_INDEX"]
    melanin_index      = chromophore["VM_INDEX"]
    HAEMO_TYPE_INDEX   = chromophore["PHI_H_INDEX"]
    eumelanin_index    = chromophore["PHI_M_INDEX"]
    clean_chromophores = {
        name: in_mask_mean(skin_props[:, chromophore[key]], inside)
        for name, key in (("vm",    "VM_INDEX"),
                          ("vb",    "VB_INDEX"),
                          ("t",     "T_INDEX"),
                          ("phi_m", "PHI_M_INDEX"),
                          ("phi_h", "PHI_H_INDEX"))
    }

    # ── render + measure every grade (0-4) through the same recipe ─
    rows = run_hemoglobin_oxy_direction(
        skin_props=skin_props, mask_flat=mask_flat, mask=mask,
        inside=inside, outside=outside,
        bio_skin=bio_skin, ref_vis_rgb=reference_rgb,
        shape=shape, prog_dir=output_dir,
        io=bioskin_io, C=chromophore, A=amplitude, P=paths,
        grades=grades, dose_max=dose_max, use_cpu=use_cpu,
        clean_lab=(clean_L_star, clean_a_star, clean_b_star),
    )

    # ── per-face derivative figures ───────────────────────────────
    # Runs BEFORE the metadata CSV on purpose: batch_run.py treats that file as
    # the done-marker, so a face is only "done" once it is analysed too. Any
    # failure here is reported and skipped -- never lose a generated face.
    an = config.get("analysis", {}) or {}
    if an.get("PER_FACE_DERIVATIVES", True):
        analysis_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "analysis")
        if analysis_dir not in sys.path:
            sys.path.insert(0, analysis_dir)
        for mode in (an.get("STEPS") or ["cumulative"]):
            try:
                from per_face import run_per_face
                run_per_face(output_dir, face_id, mode)
                print(f"[analysis] {mode} derivatives -> {output_dir}")
            except Exception as error:
                print(f"[analysis] SKIPPED ({mode}): {type(error).__name__}: {error}")

    # ── metadata CSV: written once, after the sweep completes ─────
    save_metadata_csv(
        output_dir         = output_dir,
        face_id            = face_id,
        ita_result         = ita_result,
        clean_chromophores = clean_chromophores,
        clean_a_star       = clean_a_star,
        grade_rows         = rows,
        mask_type          = "butterfly",
        pipeline_version   = "v2.0",
    )

    print("\nDONE. Outputs in:", output_dir)


if __name__ == "__main__":
    main()





  # run_oxy_direction_test(
    #     skin_props=skin_props, mask_flat=mask_flat, inside=inside, outside=outside,
    #     bio_skin=bio_skin, ref_vis_rgb=reference_rgb, shape=shape, prog_dir=output_dir,
    #     io=io, C=chromophore, use_cpu=use_cpu,
    #     hemo_fixed=0.10,                                  # constant flush
    #     oxy_levels=np.round(np.arange(-0.15, 0.15+1e-9, 0.02), 3),  # ± sweep
    # )

    # run_hemoglobin_direction(
    #     skin_props=skin_props, mask_flat=mask_flat, mask=mask, inside=inside, outside=outside,
    #     bio_skin=bio_skin, ref_vis_rgb=reference_rgb, shape=shape, prog_dir=output_dir,
    #     io=io, C=chromophore, A=amplitude,
    #     use_cpu=use_cpu,target_amp=target_amplitude,
    #     hemo_levels= levels, 
    # )


















