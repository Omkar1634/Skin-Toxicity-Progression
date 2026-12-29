import os
import csv
import numpy as np
import torch
import cv2
from utils.helper import save_montage, save_control_curve,save_chromophore_maps,  print_composite_deltas,make_chromophore_composite, save_control_allcurve,save_chromophore_column, compute_a_star, compute_lab_star, VB_EXP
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

    Per-grade ΔVb diagnostics, in PHYSICAL blood volume (channel ** VB_EXP), so
    they compare directly with `dose`:
      requested_dvb : requested Vb - clean Vb      (before clamping)
      applied_dvb   : clamped Vb   - clean Vb      (what the decoder received)
      realised_dvb  : re-encoded Vb - re-encoded Vb at dose 0 (baseline_vb_phys)
    requested != applied  -> clamping;  applied != realised -> optical saturation.
    Means are taken AFTER warping, since mean(x)**4 != mean(x**4).
    """
    VB_INDEX = C["VB_INDEX"]
    VM_INDEX  = C["VM_INDEX"]
    phi_h  = C["PHI_H_INDEX"]
    phi_m  = C["PHI_M_INDEX"]

    face_id = os.path.splitext(os.path.basename(P["ALBEDO_PATH"]))[0]
    clean_L, clean_a, clean_b = clean_lab

    print(F"\n PHI_H_DELTA at {A['PHI_H_DELTA']:.3f}")
    print(F"\n PHI_M_DELTA at {A['PHI_M_DELTA']:.3f}")

    hemo_clean_in = in_mask_mean(skin_props[:, VB_INDEX], inside)
    mel_clean_in  = in_mask_mean(skin_props[:, VM_INDEX],  inside)
    phi_h_clean_in  = in_mask_mean(skin_props[:, phi_h],  inside)
    phi_m_clean_in  = in_mask_mean(skin_props[:, phi_m],  inside)
    hemo_out_before = in_mask_mean(skin_props[:, VB_INDEX], outside)
    phi_h_out_before  = in_mask_mean(skin_props[:, phi_h],  outside)
    phi_m_out_before   = in_mask_mean(skin_props[:, phi_m],   outside)
    vb_clean_np   = skin_props[:, VB_INDEX].detach().cpu().numpy()[inside]
    vb_clean_phys = vb_clean_np ** VB_EXP
    vb_clean_in_phys = float(vb_clean_phys.mean())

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

        # requested vs applied Vb (clamping) -- channel space for the clamp test,
        # physical space for the deltas.
        vb_req_np  = vb_requested.detach().cpu().numpy()[inside]
        vb_app_np  = sp[:, VB_INDEX].detach().cpu().numpy()[inside]
        clamped    = vb_req_np > 1.0
        vb_req_phys = vb_req_np ** VB_EXP
        vb_app_phys = vb_app_np ** VB_EXP

        # re-encode
        sp_check = bio_skin.reflectance_to_skin_props(flush_rgb.float())
        vb_after_in = in_mask_mean(sp_check[:, VB_INDEX], inside)
        vb_after_in_phys = float(
            (sp_check[:, VB_INDEX].detach().cpu().numpy()[inside] ** VB_EXP).mean())
        mel_after_in  = in_mask_mean(sp_check[:, VM_INDEX],  inside)
        phi_h_after_in  = in_mask_mean(sp_check[:, phi_h],  inside)
        phi_m_after_in   = in_mask_mean(sp_check[:, phi_m],   inside)

        rows.append({
            'cea_grade': cea, 'dose': float(dose), 'in_mask_contrast': contrast,
            'vb_in_clean': hemo_clean_in, 'vb_in_after': vb_after_in,
            'vb_in_clean_phys': vb_clean_in_phys,
            'vb_in_after_phys': vb_after_in_phys,
            'phi_m_in_after': phi_m_after_in, 'phi_h_in_after': phi_h_after_in,
            'vm_drift_in': mel_after_in - mel_clean_in,
            'vb_drift_out': in_mask_mean(sp_check[:, VB_INDEX], outside) - hemo_out_before,
            'phi_h_drift_out':  in_mask_mean(sp_check[:, phi_h],  outside) - phi_h_out_before,
            'phi_m_drift_out':   in_mask_mean(sp_check[:, phi_m],   outside) - phi_m_out_before,
            'floor_a_star': floor_a_star,
            'delta_a_star': a_star - clean_a,
            'delta_b_star': b_star - clean_b,
            'delta_L_star': L_star - clean_L,
            'requested_dvb': float((vb_req_phys - vb_clean_phys).mean()),
            'applied_dvb':   float((vb_app_phys - vb_clean_phys).mean()),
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
    baseline_vb      = base[0]['vb_in_after']
    baseline_vb_phys = base[0]['vb_in_after_phys']
    for r in rows:
        r['baseline_vb']      = baseline_vb
        r['baseline_vb_phys'] = baseline_vb_phys
        r['realised_dvb']     = r['vb_in_after_phys'] - baseline_vb_phys
    print(f"[null] grade-0 delta a* = {base[0]['delta_a_star']:+.4f} (should be ~0)")

    # -- CSV --
    csv_path = os.path.join(prog_dir, "erythema_sweep.csv")
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    save_montage(prog_dir, face_id)
    save_control_curve(prog_dir, rows, hemo_clean_in)
    save_control_allcurve(prog_dir, rows, hemo_clean_in, phi_m_clean_in, phi_h_clean_in)

    if sp_composite is not None:
        composite_path = os.path.join(prog_dir, "erythema_chromophore_composite.png")
        try:
            make_chromophore_composite(
                skin_props, sp_composite, shape, mask, composite_path,
                f"{dose_composite:.2f}")
        except Exception as error:
            print(f"[out] skipped composite: {error}")

    return rows        

    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    