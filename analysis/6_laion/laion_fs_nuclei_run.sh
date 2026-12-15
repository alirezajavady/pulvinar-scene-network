#!/usr/bin/env bash
# FreeSurfer 7.4.1 thalamic nuclei (Iglesias et al. 2018; `segment_subregions thalamus`) for the LAION-fMRI participants,
# from the dataset's own recon-all (mri/norm.mgz + mri/aseg.mgz). Same command as for NSD (analysis/1_data/fs_nuclei_map.py).
#   bash analysis/6_laion/laion_fs_nuclei_run.sh >> Analysis_func1mm/out/logs/laion_fs_nuclei.log 2>&1
#   env: LAION_ROOT (data, bucket layout), LAION_OUT (working files) - as laion_prep.py;
#        WSL_DISTRO (default: WSL's default), FREESURFER_HOME_WSL (default /usr/local/freesurfer/7.4.1)
: "${LAION_ROOT:?set LAION_ROOT to the LAION-fMRI data folder}"
ROOT="$LAION_ROOT"
: "${LAION_OUT:?set LAION_OUT to the LAION working folder}"
OUTW="$LAION_OUT"
FSH="${FREESURFER_HOME_WSL:-/usr/local/freesurfer/7.4.1}"
wsl() { if [ -n "$WSL_DISTRO" ]; then wsl.exe -d "$WSL_DISTRO" "$@"; else wsl.exe "$@"; fi; }
tow() { local p; p=$(printf '%s' "$1" | tr '\\' '/'); printf '/mnt/%s%s\n' "$(printf '%s' "${p:0:1}" | tr 'A-Z' 'a-z')" "${p:2}"; }
SD=$(tow "$ROOT")/derivatives/freesurfer
OD=$(tow "$OUTW")/fs_nuclei
say() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*"; }
SUBS="${*:-sub-01 sub-03 sub-05 sub-06 sub-07}"
say "SD=$SD  OUT=$OD  participants: $SUBS"
for S in $SUBS; do
  for try in 1 2; do
    if wsl -e bash -c "test -s $OD/$S/ThalamicNuclei.volumes.txt"; then say "$S: done already"; break; fi
    say "== $S: segment_subregions thalamus (try $try)"
    wsl -e bash -c "export FREESURFER_HOME=$FSH; source \$FREESURFER_HOME/SetUpFreeSurfer.sh >/dev/null; \
      mkdir -p $OD/$S && rm -rf /tmp/fsnuc_$S && \
      segment_subregions thalamus --cross $S --sd $SD --out-dir $OD/$S --temp-dir /tmp/fsnuc_$S --threads 4 > $OD/$S/run.log 2>&1" \
      && wsl -e bash -c "test -s $OD/$S/ThalamicNuclei.volumes.txt" && { say "$S: OK"; break; }
    say "$S: FAILED (try $try); last lines of run.log:"
    wsl -e bash -c "tail -5 $OD/$S/run.log" | tr -d '\000'
    wsl.exe --shutdown >/dev/null 2>&1; sleep 60
  done
done
say "FS NUCLEI CHAIN DONE"
