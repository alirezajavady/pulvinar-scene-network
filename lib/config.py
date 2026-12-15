"""Paths and constants shared by every script in this repository.

Data locations come from environment variables, so no script contains a drive letter:

    PULVINAR_BASE   folder that contains NSD/ (the Natural Scenes Dataset, in NSD's own folder layout)
    PULVINAR_OUT    results folder         (default: {PULVINAR_BASE}/Processing/Analysis_func1mm/out)
    PULVINAR_CACHE  per-participant cache  (default: {PULVINAR_OUT}/cache, written by analysis/1_data/build_cache.py)

Without PULVINAR_BASE, BASE is the folder three levels above this file, i.e. the layout in which the analyses were
run: {BASE}/Processing/paper_code/lib/config.py.
"""
from pathlib import Path
import os

BASE = Path(os.environ["PULVINAR_BASE"]) if os.environ.get("PULVINAR_BASE") else Path(__file__).resolve().parents[3]

NSD = BASE / "NSD"                                   # NSD download (nsddata, nsddata_betas, nsddata_stimuli, ...)
GUEST = BASE / "Guestetal2021_data"                  # MNI thalamus atlases, {subj}/mni/thalamus.nii.gz: NSD's anat0pt8
                                                     # thalamus ROI warped to MNI (nsd_mapdata, 'wta'); Guest et al. data
                                                     # release (reproduced exactly by analysis/1_data/warp_check.py)
PROC = BASE / "Processing"
EXPDESIGN = NSD / "nsddata" / "experiments" / "nsd" / "nsd_expdesign.mat"

SUBJECTS = [1, 2, 3, 4, 5, 6, 7, 8]
F1MM_SESSIONS = {"subj01": 40, "subj02": 40, "subj03": 32, "subj04": 30,
                 "subj05": 40, "subj06": 32, "subj07": 40, "subj08": 30}
TRIALS_PER_SESSION = 750
F1MM_SCALE = 300.0                                   # NSD b3 int16 / 300 = percent signal change
THAL_NAMES = {1: "LGN", 2: "vPul", 3: "dlPul", 4: "dmPul", 5: "SC"}   # func1mm thalamus.nii.gz labels

# cortical areas (atlas file stem, integer labels) - kept for the scripts that look areas up by name


def f1mm_betas_dir(subj): return NSD / "nsddata_betas" / "ppdata" / subj / "func1mm" / "betas_fithrf_GLMdenoise_RR"
def f1mm_dir(subj):       return NSD / "nsddata" / "ppdata" / subj / "func1mm"   # aseg, brainmask, valid, ...
def f1mm_roi_dir(subj):   return f1mm_dir(subj) / "roi"                          # bilateral + lh./rh. ROI volumes
def transforms_dir(subj): return NSD / "nsddata" / "ppdata" / subj / "transforms"
def fs_label_dir(subj):   return NSD / "nsddata" / "freesurfer" / subj / "label"  # *.mgz + .ctab label names


FSAVG_BETAS = NSD / "derivatives" / "fsaverage_betas"   # {subj}_{lh|rh}_fsaverage_reps.npy (+ _meta.npz)
FSAVG_DIR = NSD / "nsddata" / "freesurfer" / "fsaverage"

F1MM_OUT = Path(os.environ["PULVINAR_OUT"]) if os.environ.get("PULVINAR_OUT") else PROC / "Analysis_func1mm" / "out"
F1MM_CACHE = Path(os.environ["PULVINAR_CACHE"]) if os.environ.get("PULVINAR_CACHE") else F1MM_OUT / "cache"
F1MM_LOGS = F1MM_OUT / "logs"
FIGURES_OUT = F1MM_OUT / "figures" / "paper_code"      # where the scripts in figures/ save the paper figures
