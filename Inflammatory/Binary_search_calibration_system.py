import os
import sys
import cv2
import numpy as np
import torch
import argparse
import yaml
from utils.helper import compute_a_star, in_mask_mean, make_chromophore_composite, PARAM_NAMES, PARAM_COLORMAPS, save_chromophore_column, VB_EXP


def build_recipe_props(skin_props, mask_flat, A, C, dose, dose_max, include_vb=True):
    """
    Dose-anchored erythema recipe, applied in chromophore space.

        Vb -> clamp(Vb * (1 + dose*mask) ** (1/VB_EXP), 0, 1)

    `dose` is a fraction of PHYSICAL blood volume, and BioSkin stores Vb warped
    as physical = channel ** VB_EXP. So the channel is scaled by the VB_EXP-th
    root of (1 + dose): dose=+0.15 really is +15% blood, not (1.15**4 - 1) = +75%.
    phi_h and phi_m are unwarped, so their deltas stay additive and unchanged.
        φh -> clamp(φh + PHI_H_DELTA * (dose/dose_max) * mask, 0, 1)
        φm -> clamp(φm + PHI_M_DELTA * (dose/dose_max) * mask, 0, 1)

    dose = 0 returns the clean props unchanged (true null grade).
    include_vb=False applies only the φh/φm ramp (the per-grade "floor").

    Returns (sp, vb_requested): vb_requested is the pre-clamp Vb target, so
    callers can tell requested from applied (clamped) blood volume.
    """
    HEMO = C["VB_INDEX"]
    phi_h  = C["PHI_H_INDEX"]
    phi_m   = C["PHI_M_INDEX"]

    dose = float(dose)
    ramp = dose / float(dose_max) if dose_max > 0 else 0.0

    sp = skin_props.clone()                       # fresh baseline EVERY frame

    if include_vb:
        vb_requested = skin_props[:, HEMO] * (1.0 + dose * mask_flat) ** (1.0 / VB_EXP)
    else:
        vb_requested = skin_props[:, HEMO].clone()
    sp[:, HEMO] = torch.clamp(vb_requested, 0.0, 1.0)

    sp[:, phi_h] = torch.clamp(sp[:, phi_h] + float(A["PHI_H_DELTA"]) * ramp * mask_flat, 0.0, 1.0)
    sp[:, phi_m]  = torch.clamp(sp[:, phi_m]  + float(A["PHI_M_DELTA"]) * ramp * mask_flat, 0.0, 1.0)

    return sp, vb_requested


def apply_reciep(skin_props, mask_flat, bio_skin, A, C, dose, dose_max, include_vb=True):
    """Build the recipe at `dose` and decode it. Returns flush_rgb."""
    sp, _ = build_recipe_props(skin_props, mask_flat, A, C, dose, dose_max, include_vb)
    _, flush_rgb, _, _ = bio_skin.skin_props_to_reflectance(sp)
    return flush_rgb
