# =============================================================================
# HELPERS
# =============================================================================
import os
import sys
import csv
import numpy as np
import torch
import cv2
import argparse
BIOSKIN_REPO = None

if BIOSKIN_REPO and BIOSKIN_REPO not in sys.path:
    sys.path.insert(0, BIOSKIN_REPO)

from bioskin.bioskin import BioSkinInference
import bioskin.utils.io as io
import bioskin.spectrum.color_spectrum as color

# ── Canonical BioSkin channel order ───────────────────────────────────────
# Aliaga et al., "A Hyperspectral Space of Skin Tones", CGF 42(4) 2023, Table 1:
#   0 Vm    melanin volume fraction
#   1 Vb    blood volume fraction
#   2 t     epidermal thickness
#   3 phi_m melanin type ratio (eumelanin/pheomelanin)
#   4 phi_h haemoglobin type ratio -- the DEOXYGENATED fraction, so phi_h = 0
#           is fully oxygenated. Per the paper's dermal absorption term
#           Vb(phi_h*mu_a_Hb + (1 - phi_h)*mu_a_HbO2 + ...).
#   5 occlusion (BioSkinAO only; never edited)
#
# NB: BioSkin's own parameter.SKIN_PROPS constant lists indices 3 and 4 in the
# opposite order ("Blood Oxygenation" then "Melanin Type Ratio"), which
# contradicts its own paper's Table 1. The paper is authoritative here; do not
# "correct" this mapping against SKIN_PROPS or REGULAR_SKIN_*_VALUES.
#
# This dict is the single source of truth -- import it, never re-list the names.
CHANNELS = {'vm': 0, 'vb': 1, 't': 2, 'phi_m': 3, 'phi_h': 4, 'occlusion': 5}

# Parameter-space warp (bioskin/parameters/params_io.py):
#   physical Vm = channel ** VM_EXP
#   physical Vb = channel ** VB_EXP
#   physical t  = T_MIN + channel * (T_MAX - T_MIN)
# Channels 3 and 4 (phi_m, phi_h) are NOT warped -- they are stored as the real
# ratios, so an additive delta on them is already in physical units.
VM_EXP = 3
VB_EXP = 4
T_MIN, T_MAX = 0.001, 0.035

PARAM_NAMES = ['vm', 'vb', 't', 'phi_m', 'phi_h']

PARAM_COLORMAPS = {
    'vm':    'YlOrBr',
    'vb':    'Reds',
    't':     'Blues',
    'phi_m': 'Purples',
    'phi_h': 'RdYlGn_r',
}

# Names used by outputs written before 2026-12-29, for reading old folders only.
LEGACY_PARAM_NAMES = ['melanin', 'hemoglobin', 'epidermal_thickness',
                      'eumelanin_ratio', 'oxygenation']

def compute_lab_star(flush_rgb, inside):
    """
    Mean CIELAB (L*, a*, b*) over in-mask pixels from BioSkin flush_rgb.
    flush_rgb: (N, 3) tensor, BGR order (ch0=B, ch1=G, ch2=R), linear float.
    inside: (N,) bool array — True for in-mask pixels.
    Returns: (L*, a*, b*) floats; L* in 0..100, a*/b* signed.
    """
    x = flush_rgb.detach().cpu().numpy()
    # BioSkin BGR → stack as RGB for cv2.COLOR_RGB2LAB
    b, g, r = x[:, 0], x[:, 1], x[:, 2]
    rgb = np.stack([r, g, b], axis=1)             # (N, 3) RGB

    # apply BioSkin's linear→sRGB before LAB conversion (matches save_jpeg)
    rgb = color.linear_to_sRGB(rgb)               # color = bioskin.spectrum.color_spectrum
    rgb = np.clip(rgb, 0.0, 1.0)

    # scale to uint8 for cv2
    rgb_uint8 = (rgb * 255.0).astype(np.uint8)    # (N, 3)

    # cvtColor needs (H, W, 3) — reshape to (N, 1, 3) then back
    lab = cv2.cvtColor(rgb_uint8.reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3)
    lab = lab[inside].astype(np.float32)

    # OpenCV 8-bit LAB: L stored as L*·255/100; a*, b* offset by +128
    L_star = lab[:, 0] * (100.0 / 255.0)
    a_star = lab[:, 1] - 128.0
    b_star = lab[:, 2] - 128.0
    return float(L_star.mean()), float(a_star.mean()), float(b_star.mean())


def compute_a_star(flush_rgb, inside):
    """Mean a* over in-mask pixels (see compute_lab_star)."""
    return compute_lab_star(flush_rgb, inside)[1]

def save_control_curve(output_dir, rows, clean_vb):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        amplitudes = [row.get("dose", row.get("residual_amp")) for row in rows]
        recovered = [row["vb_in_after"] for row in rows]
        figure, axis = plt.subplots(figsize=(7, 4))
        axis.axhline(clean_vb, linestyle="--", color="gray",
                     label="clean in-mask Vb")
        axis.plot(amplitudes, recovered, marker="o",
                  label="recovered in-mask hemoglobin")
        axis.set_xlabel("dose / amplitude (input)")
        axis.set_ylabel("in-mask Vb (re-encoded)")
        axis.set_title("Erythema control curve")
        axis.legend()
        axis.grid(alpha=0.3)
        figure.tight_layout()
        curve_path = os.path.join(output_dir, "erythema_control_curve.png")
        figure.savefig(curve_path, dpi=150)
        plt.close(figure)
        print(f"[out] control curve -> {curve_path}")
    except Exception as error:
        print(f"[out] skipped control curve: {error}")
        

def save_control_allcurve(output_dir, rows, clean_vb, clean_phi_m, clean_phi_h):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        amplitudes  = [row.get("dose", row.get("residual_amp")) for row in rows]
        vb_after    = [row["vb_in_after"]    for row in rows]
        phi_m_after = [row["phi_m_in_after"] for row in rows]   # new
        phi_h_after = [row["phi_h_in_after"] for row in rows]   # new

        figure, axis = plt.subplots(figsize=(8, 4))

        # clean baselines as dashed horizontal lines
        axis.axhline(clean_vb,    ls="--", color="red",    alpha=0.5, label="clean Vb")
        axis.axhline(clean_phi_m, ls="--", color="purple", alpha=0.5, label="clean phi_m")
        axis.axhline(clean_phi_h, ls="--", color="green",  alpha=0.5, label="clean phi_h")

        # recovered values per amplitude
        axis.plot(amplitudes, vb_after,    marker="o", color="red",    label="Vb (re-encoded)")
        axis.plot(amplitudes, phi_m_after, marker="s", color="purple", label="phi_m (re-encoded)")
        axis.plot(amplitudes, phi_h_after, marker="^", color="green",  label="phi_h (re-encoded)")

        axis.set_xlabel("dose / amplitude (input)")
        axis.set_ylabel("in-mask value (re-encoded)")
        axis.set_title("Erythema control curve — Vb, phi_m, phi_h")
        axis.legend(fontsize=8)
        axis.grid(alpha=0.3)
        figure.tight_layout()
        curve_path = os.path.join(output_dir, "erythema_control_allcurve.png")
        figure.savefig(curve_path, dpi=150)
        plt.close(figure)
        print(f"[out] control curve -> {curve_path}")
    except Exception as error:
        print(f"[out] skipped control curve: {error}")


def print_composite_deltas(deltas):
    print("\n[composite] in-mask mean delta per chromophore (edited - clean):")
    for name in PARAM_NAMES:
        if name == "vb":
            marker = "  <-- target"
        elif name == "vm":
            marker = "  (should be ~0)"
        else:
            marker = ""
        print(f"    {name:22s} {deltas[name]:+.4f}{marker}")



def in_mask_mean(tensor_col, inside_bool):
    return float(tensor_col.detach().cpu().numpy()[inside_bool].mean())


def make_chromophore_composite(sp_clean, sp_edited, shape, mask2d, out_path, amp_label):
    """
    3 rows (clean / edited / delta) x 5 chromophores. The delta row uses a
    diverging colormap centred at 0, with the mask outline overlaid — so you can
    SEE hemoglobin rise inside the mask while melanin & others stay flat.
    Returns {param: in-mask mean delta} for a numeric companion to the figure.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    H, W = shape[0], shape[1]
    clean = sp_clean.detach().cpu().numpy()
    edit  = sp_edited.detach().cpu().numpy()
    inside = mask2d.reshape(-1) > 0.5
    ncol = len(PARAM_NAMES)

    fig, axes = plt.subplots(3, ncol, figsize=(3.1 * ncol, 9.2))
    deltas = {}
    for j, name in enumerate(PARAM_NAMES):
        cm = PARAM_COLORMAPS[name]
        c = clean[:, j].reshape(H, W)
        e = edit[:, j].reshape(H, W)
        d = e - c
        vmin, vmax = min(c.min(), e.min()), max(c.max(), e.max())

        axes[0, j].imshow(c, cmap=cm, vmin=vmin, vmax=vmax)
        axes[0, j].set_title(name, fontsize=11)
        axes[1, j].imshow(e, cmap=cm, vmin=vmin, vmax=vmax)

        amax = float(np.abs(d).max()) + 1e-8
        imd = axes[2, j].imshow(d, cmap='RdBu_r', vmin=-amax, vmax=amax)
        axes[2, j].contour(mask2d, levels=[0.5], colors='k', linewidths=0.6)
        fig.colorbar(imd, ax=axes[2, j], fraction=0.046, pad=0.04)

        for r in range(3):
            axes[r, j].set_xticks([]); axes[r, j].set_yticks([])

        deltas[name] = float(d.reshape(-1)[inside].mean())

    for y, txt in zip((0.80, 0.50, 0.20),
                      ('clean', 'erythema (amp ' + amp_label + ')', 'delta (edited - clean)')):
        fig.text(0.015, y, txt, rotation=90, va='center', fontsize=12, weight='bold')

    fig.suptitle('Chromophore maps - only hemoglobin should rise inside the mask',
                 fontsize=13)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.93, bottom=0.02,
                        wspace=0.15, hspace=0.08)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return deltas



def _chromo_vranges(sp_clean, shape):
    arr = sp_clean.detach().cpu().numpy()
    H, W = shape[0], shape[1]
    return {name: (float(arr[:, j].reshape(H, W).min()),
                   float(arr[:, j].reshape(H, W).max()))
            for j, name in enumerate(PARAM_NAMES)}


def save_chromophore_column(sp_clean, sp_edited, shape, out_path,
                            panel_width=240, label=True):
    """One amp's five chromophore maps stacked VERTICALLY into one image,
    on the SAME colour scale as the clean baseline so every amp column in the
    montage is comparable. No delta."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    vranges = _chromo_vranges(sp_clean, shape)
    arr = sp_edited.detach().cpu().numpy()
    H, W = shape[0], shape[1]
    tiles = []
    for j, name in enumerate(PARAM_NAMES):
        m = arr[:, j].reshape(H, W)
        vmin, vmax = vranges[name]
        cmap = plt.get_cmap(PARAM_COLORMAPS[name])
        rgba = cmap(Normalize(vmin, vmax)(m))
        bgr = (rgba[..., :3] * 255).astype(np.uint8)[..., ::-1]   # RGB->BGR
        h = int(bgr.shape[0] * panel_width / bgr.shape[1])
        bgr = cv2.resize(bgr, (panel_width, h), interpolation=cv2.INTER_AREA)
        if label:
            cv2.putText(bgr, name, (4, 16), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(bgr)
    cv2.imwrite(out_path, cv2.vconcat(tiles))
    
def save_chromophore_maps(sp_clean, sp_edited, shape, out_dir, suffix="",
                          panel_width=800, label=True):
    """Save each chromophore map as a separate image: melanin_<suffix>.png etc."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    vranges = _chromo_vranges(sp_clean, shape)
    arr = sp_edited.detach().cpu().numpy()
    H, W = shape[0], shape[1]

    for j, name in enumerate(PARAM_NAMES):
        m = arr[:, j].reshape(H, W)
        vmin, vmax = vranges[name]
        cmap = plt.get_cmap(PARAM_COLORMAPS[name])
        rgba = cmap(Normalize(vmin, vmax)(m))
        bgr = (rgba[..., :3] * 255).astype(np.uint8)[..., ::-1]
        h = int(bgr.shape[0] * panel_width / bgr.shape[1])
        bgr = cv2.resize(bgr, (panel_width, h), interpolation=cv2.INTER_AREA)
        if label:
            cv2.putText(bgr, name, (4, 16), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, (255, 255, 255), 1, cv2.LINE_AA)
        fname = f"{name}_{suffix}.png" if suffix else f"{name}.png"
        cv2.imwrite(os.path.join(out_dir, fname), bgr)
        
        
def save_montage(output_dir, face_id=None):
    cea_labels = CEA_LABELS
    panel_width = 240
    columns = []

    # The sweep writes renders as cea_<face_id>_<grade> and chromophore maps as
    # <param>_cea_<face_id>_<grade>.png. Derive face_id from the folder when the
    # caller does not supply it.
    if face_id is None:
        import glob as _glob
        hits = _glob.glob(os.path.join(output_dir, "cea_*_0.*"))
        if hits:
            face_id = os.path.basename(hits[0]).split("_")[1]
    if face_id is None:
        print("[warn] montage: cannot determine face_id")
        return

    for i in range(5):
        label = cea_labels[i]
        suffix = f"cea_{face_id}_{i}"

        frame_path = None
        for ext in (".jpeg", ".jpg", ".png"):
            p = os.path.join(output_dir, f"cea_{face_id}_{i}{ext}")
            if os.path.exists(p):
                frame_path = p
                break
        if frame_path is None:
            continue

        face = cv2.imread(frame_path)
        if face is None:
            continue
        h = int(face.shape[0] * panel_width / face.shape[1])
        face = cv2.resize(face, (panel_width, h), interpolation=cv2.INTER_AREA)
        cv2.putText(face, f"CEA {i} — {label}", (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)

        # stacked chromo column (saved separately now, so rebuild from individual maps)
        chromo_tiles = [face]
        for pname in PARAM_NAMES:
            cp = os.path.join(output_dir, f"{pname}_{suffix}.png")
            if os.path.exists(cp):
                tile = cv2.imread(cp)
                if tile is not None:
                    tw = panel_width
                    th = int(tile.shape[0] * tw / tile.shape[1])
                    chromo_tiles.append(cv2.resize(tile, (tw, th),
                                                   interpolation=cv2.INTER_AREA))
        column = cv2.vconcat(chromo_tiles)
        columns.append(column)

    if not columns:
        print("[warn] montage: no frames found")
        return

    max_h = max(c.shape[0] for c in columns)
    padded = []
    for c in columns:
        if c.shape[0] < max_h:
            pad = np.full((max_h - c.shape[0], c.shape[1], 3), 255, np.uint8)
            c = cv2.vconcat([c, pad])
        padded.append(c)

    montage_path = os.path.join(output_dir, "erythema_progression_montage.png")
    cv2.imwrite(montage_path, cv2.hconcat(padded))
    print(f"[out] montage -> {montage_path}")

# def save_montage(output_dir):
#     """Each amp column = face frame on top + its 5 chromophore maps below."""
#     frame_files = sorted(f for f in os.listdir(output_dir)
#                          if f.startswith("orginal") and f.endswith(".jpeg"))
#     panel_width = 240
#     columns = []
#     for filename in frame_files:
#         face = cv2.imread(os.path.join(output_dir, filename))
#         if face is None:
#             continue
#         h = int(face.shape[0] * panel_width / face.shape[1])
#         face = cv2.resize(face, (panel_width, h), interpolation=cv2.INTER_AREA)
#         amp = filename.split("_amp")[-1].replace(".jpeg", "")
#         try:
#             is_clean = abs(float(amp)) < 1e-9
#         except ValueError:
#             is_clean = False
#         label = "original" if is_clean else f"amp {amp}"
#         cv2.putText(face, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX,
#                     0.6, (255, 255, 255), 2, cv2.LINE_AA)        

#         chromo_path = os.path.join(output_dir, f"chromo_amp{amp}.png")
#         column = face
#         if os.path.exists(chromo_path):
#             chromo = cv2.imread(chromo_path)
#             if chromo is not None:
#                 if chromo.shape[1] != panel_width:
#                     ch = int(chromo.shape[0] * panel_width / chromo.shape[1])
#                     chromo = cv2.resize(chromo, (panel_width, ch),
#                                         interpolation=cv2.INTER_AREA)
#                 column = cv2.vconcat([face, chromo])
#         columns.append(column)

#     if not columns:
#         return
#     max_h = max(c.shape[0] for c in columns)
#     padded = []
#     for c in columns:
#         if c.shape[0] < max_h:
#             pad = np.full((max_h - c.shape[0], c.shape[1], 3), 255, np.uint8)
#             c = cv2.vconcat([c, pad])
#         padded.append(c)

#     montage_path = os.path.join(output_dir, "erythema_progression_montage.jpeg")
#     cv2.imwrite(montage_path, cv2.hconcat(padded))
#     print(f"[out] montage -> {montage_path}")
    
    
    
# ── ITA → Fitzpatrick lookup ───────────────────────────────────────────────
def ita_to_fitzpatrick(ita):
    """Approximate Fitzpatrick type from ITA angle (Chardon et al.)"""
    if ita > 55:   return "I"
    if ita > 41:   return "II"
    if ita > 28:   return "III"
    if ita > 10:   return "IV"
    if ita > -30:  return "V"
    return "VI"

# Must match severity_parameter grade_0..grade_4 comments in Inflammatory/Config.yaml
CEA_LABELS = {
    0: "clear",
    1: "almost_clear",
    2: "mild",
    3: "moderate",
    4: "severe",
}

def save_metadata_csv(
    output_dir,
    face_id,
    ita_result,           # dict from face_ita() — keys: ita, band
    clean_chromophores,   # dict: vm, vb, t, phi_m, phi_h
    clean_a_star,
    grade_rows,           # rows from run_hemoglobin_oxy_direction, one per CEA grade 0-4
    mask_type="butterfly",
    pipeline_version="v2.0",
):
    """
    Write one row per CEA grade (0-4), every grade rendered through the same
    dose recipe. All colour deltas are relative to the clean render.
    Call this once, after the sweep: batch_run.py treats this file as "done".
    Output: <output_dir>/metadata_<face_id>.csv
    """
    import csv, os

    fieldnames = [
    "face_id", "cea_grade", "severity_label",
    "erythema_type", "erythema_pattern", "clinical_analogue",
    "ita", "ita_band", "fitzpatrick_est",
    "vm", "vb", "t", "phi_m", "phi_h",
    "dose", "clean_a_star", "floor_a_star",
    "delta_a_star", "delta_b_star", "delta_L_star",
    "baseline_vb", "baseline_vb_phys",
    "requested_dvb", "applied_dvb", "realised_dvb",
    "vb_clamped", "vb_clamped_frac",
    "contrast", "vb_in_after", "vm_drift_in", "vb_drift_out", "phi_h_drift_out", "phi_m_drift_out",
    "mask_type", "pipeline_version"
    ]

    rows = []
    for g in grade_rows:
        cea = int(g["cea_grade"])
        rows.append({
            "face_id":             face_id,
            "cea_grade":           cea,
            "severity_label":      CEA_LABELS[cea],
            "erythema_type":       "vascular_erythema",
            "erythema_pattern":    "butterfly",
            "clinical_analogue":   "rosacea_inflammatory_flush",
            "ita":                 round(ita_result["ita"], 4),
            "ita_band":            ita_result["band"],
            "fitzpatrick_est":     ita_to_fitzpatrick(ita_result["ita"]),
            "vm":                  round(clean_chromophores["vm"],    4),
            "vb":                  round(clean_chromophores["vb"],    4),
            "t":                   round(clean_chromophores["t"],     4),
            "phi_m":               round(clean_chromophores["phi_m"], 4),
            "phi_h":               round(clean_chromophores["phi_h"], 4),
            "dose":                round(g["dose"], 6),
            "clean_a_star":        round(clean_a_star, 4),
            "floor_a_star":        round(g["floor_a_star"], 4),
            "delta_a_star":        round(g["delta_a_star"], 4),
            "delta_b_star":        round(g["delta_b_star"], 4),
            "delta_L_star":        round(g["delta_L_star"], 4),
            # channel-space baseline, then PHYSICAL blood volume (channel**VB_EXP).
            # The dvb columns are physical, so they compare directly with `dose`;
            # they are small numbers, hence 6 dp.
            "baseline_vb":         round(g["baseline_vb"],      4),
            "baseline_vb_phys":    round(g["baseline_vb_phys"], 6),
            "requested_dvb":       round(g["requested_dvb"],    6),
            "applied_dvb":         round(g["applied_dvb"],      6),
            "realised_dvb":        round(g["realised_dvb"],     6),
            "vb_clamped":          bool(g["vb_clamped"]),
            "vb_clamped_frac":     round(g["vb_clamped_frac"], 4),
            "contrast":            round(g["in_mask_contrast"], 4),
            "vb_in_after":         round(g["vb_in_after"],      4),
            "vm_drift_in":         round(g["vm_drift_in"],      4),
            "vb_drift_out":        round(g["vb_drift_out"],     4),
            "phi_h_drift_out":     round(g["phi_h_drift_out"],  4),
            "phi_m_drift_out":     round(g["phi_m_drift_out"],  4),
            "mask_type":           mask_type,
            "pipeline_version":    pipeline_version,
        })

    out_path = os.path.join(output_dir, f"metadata_{face_id}.csv")
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"[out] metadata -> {out_path}")
    return out_path