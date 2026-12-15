# Dorsolateral pulvinar contributes to cortical scene-selective network coupling

Code for the analyses and figures of *Dorsolateral pulvinar contributes to cortical scene-selective network coupling*
(Javadi, Soltanian-Zadeh, Sanayei & Rajaei; submitted), using the Natural Scenes Dataset
(NSD; Allen et al., 2022, *Nature Neuroscience*) and, for one supplementary figure, LAION-fMRI
(Zerbe et al., 2026).

## Layout

```
lib/                         shared code
  config.py                  every path and constant (set by environment variables, see below)
  f1mm.py                    per-participant data cache: loaders, the session-preserving shift null
  paper_style.py             figure style, colours, statistics helpers (t-tests, BH-FDR, markers)
  paper_mni.py, fdr_maps.py  MNI thalamus panels (mean T1, outlines) and the voxelwise t-test with FDR
  paper_flat.py              pycortex flat-map renderer (Linux / WSL)
  flatmap_align.py, data/fsaverage_align/   orientation of the fsaverage flat patch
analysis/                    the analyses, in run order (see below)
  1_data/                    data cache, fsaverage arrays, transform to MNI, FreeSurfer nuclei, Guest et al.'s seed voxels
  2_correlation/             thalamus <-> cortex correlation and noise-corrected partial correlation (Figures 1-2)
  3_connective_fields/       connective fields, winner-take-all, preference maps and hotspots (Figure 3)
  4_network/                 coupling between the scene-selective areas and the part shared with each region (Figure 4)
  5_participant_significance/ which participants are significant on their own (the n/8 in the text)
  6_laion/                   Figure 3's connective fields in LAION-fMRI (Supplementary Figure 6)
figures/                     one script per figure / table of the paper; each saves {OUT}/figures/paper_code/<name>.{png,pdf}
```

## Requirements

- Python 3.13 (tested on Windows 11; the code is platform-independent) with numpy 2.2, scipy 1.16, pandas 2.3,
  matplotlib 3.10, nibabel 5.3, h5py 3.15, pillow 12 and torch 2.9 — `pip install -r requirements.txt`.
  python-docx 1.2 is needed only for `figures/tableS1.py`'s Word table.
- A CUDA GPU is recommended for the connective fields (`cf_c2t.py`, `laion_cf.py`,
  `laion_cf_sets.py`; `--device auto`); every other step runs on a CPU.
- [nsdcode](https://github.com/cvnlab/nsdcode) for `analysis/1_data/warp_check.py` (NSD's own warp). Its pinned
  dependencies do not build on Python 3.13; install it with `pip install --no-deps`.
- pycortex 1.3.2 on Linux or WSL (tested with Python 3.11) to render the flatmaps (`lib/paper_flat.py`).
- FreeSurfer 7.4.1 (`segment_subregions thalamus`) for the thalamic nuclei that define the anatomical pulvinar, and
  its SynthMorph (`mri_synthmorph`, Linux / WSL) to register the LAION-fMRI participants to MNI space.

## Data

The data are not included. NSD is available after agreeing to its terms of use (https://naturalscenesdataset.org).
The scripts expect NSD's own folder layout under `{PULVINAR_BASE}/NSD/`:

| NSD files | used for |
|---|---|
| `nsddata_betas/ppdata/subjNN/func1mm/betas_fithrf_GLMdenoise_RR/betas_sessionNN.nii.gz` | thalamus and cortex, native 1-mm volumes (GLMsingle betas, "b3") |
| `nsddata_betas/ppdata/subjNN/fsaverage/betas_fithrf_GLMdenoise_RR/{lh,rh}.betas_sessionNN.mgh` | cortex on fsaverage |
| `nsddata/ppdata/subjNN/func1mm/roi/` (thalamus, prf-visualrois, prf-eccrois, floc-*, Kastner2015, nsdgeneral; bilateral and `lh.`/`rh.`) | regions of interest |
| `nsddata/ppdata/subjNN/transforms/`, `nsddata/ppdata/subjNN/anat/T1_to_MNI.nii.gz` | warps to MNI, display |
| `nsddata/freesurfer/subjNN/`, `nsddata/freesurfer/fsaverage/` | surfaces, labels, thalamic nuclei |
| `nsddata/experiments/nsd/nsd_expdesign.mat`, `nsd_stim_info_merged.csv` | trial order, image ids |

Guest et al. (2025, *Nature Communications*) MNI thalamus atlases are read from
`{PULVINAR_BASE}/Guestetal2021_data/{subjNN,group}/mni/thalamus.nii.gz` (NSD's 0.8-mm thalamus ROI warped to MNI with
`nsd_mapdata`, winner-take-all; `warp_check.py` reproduces them voxel for voxel).
`lib/data/fsaverage_align/` holds two small label files (V1-hV4 on fsaverage) derived from NSD's fsaverage
retinotopic ROIs; they only orient the pycortex flat patch.

LAION-fMRI (Zerbe et al., 2026; public bucket `s3://laion-fmri`, CC0) is read in the bucket's own layout from the
folder `LAION_ROOT` (default `{PULVINAR_BASE}/LAION-fMRI`). Participants with betas: sub-01, sub-03, sub-05, sub-06,
sub-07. Files used, per participant:

| LAION-fMRI files (under `derivatives/`) | used for |
|---|---|
| `glmsingle-tedana/sub-XX/ses-*/func/*SingletrialBetas_statmap.nii.gz` and `*_trials.tsv` | single-trial betas, trial labels |
| `rois/sub-XX/{place,retinotopy,face,body}/*res-1pt8*` | cortical areas on the beta grid |
| `anatomical/sub-XX/**/*T1w.nii.gz`, `*brain_mask*` | registration to MNI |
| `freesurfer/sub-XX/surf/{lh,rh}.{white,pial,sphere.reg}`, `mri/orig.mgz` | surface patches |
| `freesurfer/sub-XX/mri/norm.mgz`, `mri/aseg.mgz` | FreeSurfer thalamic nuclei |

Working files go to `LAION_OUT` (default `{PULVINAR_OUT}/laion`).

## Paths


| Variable | Meaning | Default |
|---|---|---|
| `PULVINAR_BASE` | folder that contains `NSD/` (and `Guestetal2021_data/`) | three levels above `lib/config.py` |
| `PULVINAR_OUT` | results folder, written by the scripts (`out/` and `{OUT}` below) | `{PULVINAR_BASE}/Processing/Analysis_func1mm/out` |
| `PULVINAR_CACHE` | per-participant data cache | `{PULVINAR_OUT}/cache` |

The LAION-fMRI scripts read `LAION_ROOT` and `LAION_OUT` (see Data). SynthMorph and FreeSurfer run in Linux; on
Windows they are called through WSL, set by `WSL_DISTRO` (default: WSL's default distribution) and
`FREESURFER_HOME_WSL` (FreeSurfer's folder inside it, default `/usr/local/freesurfer/7.4.1`).

`{NSD}` below is `{PULVINAR_BASE}/NSD`. Every script puts `lib/` and the `analysis/` folders on its own import
path, so the scripts can be run from any folder, e.g. `python analysis/1_data/build_cache.py --all`.

## Running the analyses

Steps are listed in order; each one names the folder of `out/` it writes. Most scripts take participant names
(`subj01 ...`) to run a subset, and `NPERM` / `--nperm` to change the number of permutations.

**1. Data** (`analysis/1_data/`)
1. `make_fsaverage_hemi.py --all` — NSD's fsaverage betas, z-scored within each session, as one array per participant
   and hemisphere (`{NSD}/derivatives/fsaverage_betas/`).
2. `build_cache.py --all` — the 1.0-mm cache: every trial, raw betas of a box around the thalamus and of the cortical
   areas, per-session statistics, z-scored thalamic voxels and area mean signals (`cache/`);
   `build_cache.py --verify subj01 1` compares one session with nibabel.
3. `guest_rois.py` — the cortical area labels on fsaverage (`guest_rois/`).
4. `warp_check.py` — NSD's transform from the 1.0-mm space to MNI as a sparse matrix, with checks (`warp/`).
5. FreeSurfer, per participant (Linux / WSL):
   `segment_subregions thalamus --cross subjNN --sd {NSD}/nsddata/freesurfer --out-dir {OUT}/thal_nuclei/subjNN`,
   then `fs_nuclei_map.py map overlap` — the nuclei on the 1.0-mm grid and the share of each NSD region in each
   nucleus (`thal_nuclei/`).
6. `anat_targets.py` — the anatomical pulvinar and LGN voxels outside NSD's regions (`cache/`).
7. `pulvinar_anat_mni.py` — the anatomical pulvinar in MNI, for the figures (`pulvinar_anat/`).
8. `voxel_mni.py` — the MNI position of every thalamic voxel, for the profile of Figure 2B (`gradient/`).
9. `guest_peak_voxels.py` — Guest et al.'s seed voxels; run it after step 2.5 (`guest_peaks/`).

**2. Correlation** (`analysis/2_correlation/`)
1. `thal_seed_guest_fsavg.py --all`, then `--group`, then `--render` — each thalamic region -> every
   fsaverage vertex, with the bootstrap reliability (`guest_fsavg/`; ~1 h per participant).
2. `thal_cortex_roi.py` — each thalamic region -> each cortical area, with 10,000 shifts (`thal_cortex/`).
3. `partial_extra.py compute`, `group` — unique coupling with early visual and scene-selective areas (`partial/extra/`).
4. `partial_early.py` — dlPul's coupling with the scene areas before and after removing early visual cortex (`partial/`).
5. `cortex_thal_box_maps.py` — each cortical area -> every voxel of the thalamic box, moved to MNI (`mni_maps/`).
6. `partial_early_maps.py` — every thalamic voxel's r and partial r with the scene areas, native and MNI (`partial_maps/`).
7. `supp_table1_values.py` — values of Supplementary Table 1 and Figure 1B-C (`paper_tables/`).
8. `partial_beyond_regions.py` — each thalamic region's coupling beyond the others (`guest_fsavg/`).
`thal_cortex_roi_load.py` holds loading functions used by steps 7 and 5.1.

**3. Connective fields** (`analysis/3_connective_fields/`)
1. `cf_c2t.py`, then `cf_c2t.py --targets anat` — cortical area -> every voxel of NSD's thalamic regions, then of
   the anatomical pulvinar and LGN outside them, 100 shifts (`connective_field/c2t/`, `connective_field/c2t_anat/`).
2. `anat_results.py cat4` — winner-take-all of the four categories (early, scene, body, face): MNI group maps and the
   region tests, FDR over the 16 region x category tests (`connective_field/c2t_group/mni/`, `anat_results/cat4_class.csv`).
3. `cf_category_hotspots.py` — each category's group map, for the preference maps (`connective_field/c2t_group/hotspots/`).
4. `cf_hotspot_subjects.py` — each participant's hotspots, their distances to Guest et al.'s seed voxels and to each
   other (the numbers of the text).
`cf_lib.py`, `cf_targets.py` and `thal_mni_maps.py` are helpers imported by these scripts.

**4. Network** (`analysis/4_network/`)
1. `cc_partial_thal.py compute`, then `group` — covariances between different presentations of the scene areas and the
   thalamic regions, with 1,000 shifts of each region (`cc_partial/`).

**5. Participants significant on their own** (`analysis/5_participant_significance/`)
1. `sigsubj_counts.py` — for every effect in the text, each participant's one-sided permutation test against their own
   null (p < .05); the counts are the "n/8" reported with each effect (`sigsubj/`).

**6. LAION-fMRI — Supplementary Figure 6** (`analysis/6_laion/`; set `LAION_ROOT` and `LAION_OUT`)
1. `laion_prep.py register sub-XX` (SynthMorph, Linux / WSL), then `laion_prep.py prep sub-XX` — registration to
   MNI, cortical areas, thalamic box and z-scored betas.
2. `bash laion_fs_nuclei_run.sh sub-XX` (FreeSurfer, Linux / WSL), then `laion_fs_nuclei.py sub-XX` — the
   participant's thalamic nuclei on the 1.8-mm grid (the targets).
3. `laion_cf.py run sub-XX 1000 --tag _p1000 --device auto`, then `laion_cf.py group sub-XX --tag _p1000` — connective
   fields on all images (the self-check of step 4 and the nucleus labels of step 5).
4. `laion_cf_sets.py sets sub-XX`, then `laion_cf_sets.py refit sub-XX --tag _p1000 --nperm 1000 --device auto` — the
   connective fields on the LAION web images.
5. `laion_cf_sets_group.py --tag _p1000` — group maps and the nucleus x category tests
   (`{LAION_OUT}/cf_sets_p1000/`, `figures/laion/cf_sets/group_cf_sets_p1000.csv`).
`cf_group.py`, `laion_cf_fig.py` and `laion_common.py` are helpers imported by these scripts.

## Making the figures

Flatmaps are drawn in three steps: a `prep` step writes their inputs to `{OUT}/figures/paper/flat_src/`,
`python lib/paper_flat.py` renders them with pycortex (Linux / WSL; maps already drawn are skipped, `--force` redraws
them, `--allcat` also outlines every face- and body-selective area), and the figure script assembles the figure.
Each figure is saved as `{OUT}/figures/paper_code/<name>.{png,pdf}`.

| Output | Commands, in order |
|---|---|
| Figure 1 | `python figures/fig1.py prep`, then `python lib/paper_flat.py --allcat`, then `python figures/fig1.py --allcat` |
| Figure 2 | `python figures/fig2.py` |
| Figure 3 | `python figures/fig3.py` |
| Figure 4 | `python figures/fig4_merged.py` (panel A from `fig4.py`, panel B from `figS_network_other_structures.py`) |
| Supplementary Figure 1 | `python figures/figS_participants_fig1.py prep`, then `python lib/paper_flat.py --dpi 150 --only ps1_`, then `python figures/figS_participants_fig1.py` |
| Supplementary Figure 2 | `python figures/figS_dlpul_beyond_others.py prep`, then `python lib/paper_flat.py --allcat`, then `python figures/figS_dlpul_beyond_others.py --allcat` |
| Supplementary Figure 3 | `python figures/figS_fig2_per_area.py` |
| Supplementary Figure 4 | `python figures/figS_participants_fig2.py` |
| Supplementary Figure 5 | `python figures/figS_participants_fig3.py prep`, then `python figures/figS_participants_fig3.py` |
| Supplementary Figure 6 | `LAION_OUT=<LAION working folder> python figures/figS_laion_fig3.py` |
| Supplementary Table 1 | `python figures/tableS1.py` (writes CSV, Markdown and Word versions) |


## License

MIT (see `LICENSE`). The license covers this code only, not the NSD or LAION-fMRI data, which remain under their
own terms of use.
