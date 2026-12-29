"""
per_face.py
===========
The slice of the derivative analysis that needs only ONE face, so it can run
inside the sweep and write its output next to that face's renders.

erythema_sweep.py calls run_per_face() after the grades are rendered and
BEFORE metadata_<id>.csv is written, because batch_run.py treats that CSV as
the done-marker: "done" should mean generated AND analysed. The caller wraps
this in try/except -- a figure failure must never lose a face that cost GPU
time to generate.

Set-level figures (the Fitzpatrick-type ΔE* grid, the cross-tone Sobel
comparison) need every face in the run and cannot be produced here. They stay
a post-pass over the finished output root.

Output: <face_dir>/derivatives/<mode>/
    derivative_0to1.png … derivative_0to4.png   ΔL*, Δa*, Δb*, ΔE* heatmaps
    derivative_composite.png                    all steps side by side
    sobel_<face_id>.png                         Sobel X / Y / magnitude per grade
"""

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent


def run_per_face(face_dir, face_id, mode="cumulative"):
    """Write <face_dir>/derivatives/<mode>/ for one face. Returns the metric rows.

    Imports are deliberately lazy: pandas, skimage, scipy and tqdm are only
    needed for the figures, and a missing one must not stop the sweep from
    generating faces.
    """
    if str(_HERE) not in sys.path:
        sys.path.insert(0, str(_HERE))

    from _common import CUMULATIVE_STEPS, CONSECUTIVE_STEPS, load_doses
    import image_derivative_analysis_v2 as idv
    import sobel_derivative_maps as sdm

    face_dir = Path(face_dir)
    steps = CONSECUTIVE_STEPS if mode == "consecutive" else CUMULATIVE_STEPS
    out_dir = face_dir / "derivatives" / mode
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = idv.build_grade_pairs(steps, load_doses())
    rows = idv.process_face(face_dir, out_dir, face_id=face_id,
                            grade_pairs=pairs, nest_by_face=False)
    sdm.plot_face(face_id, identity_folder=face_dir, save_folder=out_dir)
    return rows
