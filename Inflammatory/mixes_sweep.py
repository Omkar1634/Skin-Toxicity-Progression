import os
import csv
import numpy as np
import torch
import cv2
from utils.helper import save_montage, save_control_curve,save_chromophore_maps,  print_composite_deltas,make_chromophore_composite, save_control_allcurve,save_chromophore_column, compute_a_star, compute_lab_star
from Inflammatory.Binary_search_calibration_system import build_recipe_props


def in_mask_mean(col, inside_bool):
    return float(col.detach().cpu().numpy()[inside_bool].mean())

def _in_mask_redness(flush_rgb, inside_bool):
    """R - (G+B)/2 over masked pixels. BioSkin output is RGB order (0=R,1=G,2=B)."""
    x = flush_rgb.detach().cpu().numpy()
    # CORRECT — BGR order (cv2 EXR output)
    b, g, r = x[:, 0], x[:, 1], x[:, 2]
    return float((r - 0.5 * (b + g))[inside_bool].mean())

def run_hemoglobin_oxy_direction(skin_props, mask_flat, mask, inside, outside,
                                 bio_skin, ref_vis_rgb, shape, prog_dir,
                                 io, C, A, P, grades, dose_max,
                                 use_cpu=False, clean_lab=(0.0, 0.0, 0.0)):
    """
    Render every CEA grade (including grade 0) through the same dose recipe
    (build_recipe_props) and measure it.

    grades    : list of (cea_grade, dose) sorted by grade; must contain dose 0.
    dose_max  : largest dose; φh/φm ramp as dose/dose_max.
    clean_lab : (L*, a*, b*) in-mask means of the clean reference render.

    Per-grade ΔVb diagnostics (in-mask means):
      requested_dvb : Vb*(1+dose*mask) - Vb       (before clamping)
      applied_dvb   : clamp(...) - Vb             (what the decoder received)
      realised_dvb  : re-encoded Vb - re-encoded Vb at dose 0 (baseline_vb)
    requested != applied  -> clamping;  applied != realised -> optical saturation.
    """
    HEMO = C["BLOOD_VOLUME_INDEX"]
    MEL  = C["MELANIN_INDEX"]
    OXY  = C["HAEMO_TYPE_INDEX"]
    EU   = C["MELANIN_TYPE_INDEX"]

    face_id = os.path.splitext(os.path.basename(P["ALBEDO_PATH"]))[0]
    clean_L, clean_a, clean_b = clean_lab

    print(F"\n PHI_H_DELTA at {A['PHI_H_DELTA']:.3f}")
    print(F"\n PHI_M_DELTA at {A['PHI_M_DELTA']:.3f}")

    hemo_clean_in = in_mask_mean(skin_props[:, HEMO], inside)
    mel_clean_in  = in_mask_mean(skin_props[:, MEL],  inside)
    oxy_clean_in  = in_mask_mean(skin_props[:, OXY],  inside)
    eu_clean_in   = in_mask_mean(skin_props[:, EU],   inside)
    hemo_out_before = in_mask_mean(skin_props[:, HEMO], outside)
    oxy_out_before  = in_mask_mean(skin_props[:, OXY],  outside)
    eu_out_before   = in_mask_mean(skin_props[:, EU],   outside)
    vb_clean_np = skin_props[:, HEMO].detach().cpu().numpy()[inside]

    sp_composite, dose_composite = None, None
    rows = []
    for cea, dose in grades:
        sp, vb_requested = build_recipe_props(skin_props, mask_flat, A, C, dose, dose_max)
        _, flush_rgb, _, _ = bio_skin.skin_props_to_reflectance(sp)

        io.save_tensor_to_image(os.path.join(prog_dir, f"cea_{face_id}_{cea}"),
                        flush_rgb, shape, channels=3, cpu=use_cpu)
        save_chromophore_maps(skin_props, sp, shape, prog_dir, suffix=f"cea_{face_id}_{cea}")

        diff = (flush_rgb - ref_vis_rgb)[inside]
        contrast = float(torch.sqrt((diff ** 2).sum(dim=1)).mean().detach())

        # colour response vs the CLEAN render (single baseline everywhere)
        L_star, a_star, b_star = compute_lab_star(flush_rgb, inside)

        # φ-only render at this dose: separates the φh/φm share of Δa* from Vb's
        sp_floor, _ = build_recipe_props(skin_props, mask_flat, A, C, dose, dose_max, include_vb=False)
        _, floor_rgb, _, _ = bio_skin.skin_props_to_reflectance(sp_floor)
        floor_a_star = compute_a_star(floor_rgb, inside)

        # requested vs applied Vb (clamping)
        vb_req_np  = vb_requested.detach().cpu().numpy()[inside]
        vb_app_np  = sp[:, HEMO].detach().cpu().numpy()[inside]
        clamped    = vb_req_np > 1.0

        # re-encode
        sp_check = bio_skin.reflectance_to_skin_props(flush_rgb.float())
        hemo_after_in = in_mask_mean(sp_check[:, HEMO], inside)
        mel_after_in  = in_mask_mean(sp_check[:, MEL],  inside)
        oxy_after_in  = in_mask_mean(sp_check[:, OXY],  inside)
        eu_after_in   = in_mask_mean(sp_check[:, EU],   inside)

        rows.append({
            'cea_grade': cea, 'dose': float(dose), 'in_mask_contrast': contrast,
            'hemo_in_clean': hemo_clean_in, 'hemo_in_after': hemo_after_in,
            'eu_in_after': eu_after_in, 'oxy_in_after': oxy_after_in,
            'melanin_drift_in': mel_after_in - mel_clean_in,
            'hemo_drift_out': in_mask_mean(sp_check[:, HEMO], outside) - hemo_out_before,
            'oxy_drift_out':  in_mask_mean(sp_check[:, OXY],  outside) - oxy_out_before,
            'eu_drift_out':   in_mask_mean(sp_check[:, EU],   outside) - eu_out_before,
            'floor_a_star': floor_a_star,
            'delta_a_star': a_star - clean_a,
            'delta_b_star': b_star - clean_b,
            'delta_L_star': L_star - clean_L,
            'requested_dvb': float((vb_req_np - vb_clean_np).mean()),
            'applied_dvb':   float((vb_app_np - vb_clean_np).mean()),
            'vb_clamped':      bool(clamped.any()),
            'vb_clamped_frac': float(clamped.mean()),
        })

        if dose == dose_max:
            sp_composite, dose_composite = sp.clone(), float(dose)

    # realised ΔVb is measured against the re-encoded dose-0 render, so the
    # encoder's round-trip bias cancels.
    base = [r for r in rows if r['dose'] == 0.0]
    if not base:
        raise ValueError("grades must include a dose-0 grade to anchor baseline_vb")
    baseline_vb = base[0]['hemo_in_after']
    for r in rows:
        r['baseline_vb']  = baseline_vb
        r['realised_dvb'] = r['hemo_in_after'] - baseline_vb
    print(f"[null] grade-0 delta a* = {base[0]['delta_a_star']:+.4f} (should be ~0)")

    # -- CSV --
    csv_path = os.path.join(prog_dir, "erythema_sweep.csv")
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    save_montage(prog_dir)
    save_control_curve(prog_dir, rows, hemo_clean_in)
    save_control_allcurve(prog_dir, rows, hemo_clean_in, eu_clean_in, oxy_clean_in)

    if sp_composite is not None:
        composite_path = os.path.join(prog_dir, "erythema_chromophore_composite.png")
        try:
            make_chromophore_composite(
                skin_props, sp_composite, shape, mask, composite_path,
                f"{dose_composite:.2f}")
        except Exception as error:
            print(f"[out] skipped composite: {error}")

    return rows        

    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    