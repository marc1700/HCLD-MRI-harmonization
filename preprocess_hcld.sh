#!/usr/bin/env bash
# Preprocess one T1 for HCLD (cLDM training/inference).
#
#   raw T1 -> fsl_anat (reorient, neck crop, bias correction, brain mask)
#          -> 9-DOF brain-to-brain registration to MNI152 1 mm (trilinear)
#          -> center crop / zero pad to 192x192x64, scale to [0,1], save .nii.gz + .npy
#
# Usage: ./preprocess_hcld.sh <T1w.nii.gz> <subject_id> <out_dir> [crop_pad_nifti.py]
#   subject_id must match the 'filename' column of the HCLD TSV label file.
# Needs: FSL (FSLDIR set), python3 with nibabel + numpy.
set -euo pipefail

FSLDIR=/usr/local/fsl
PATH="${FSLDIR}/bin:${FSLDIR}/share/fsl/bin:${PATH}"
export FSLDIR PATH
. "${FSLDIR}/etc/fslconf/fsl.sh"

t1=$1
sub=$2
outdir=$3
croppy=${4:-$(dirname "$0")/crop_pad_nifti.py}
std=$FSLDIR/data/standard

mkdir -p "$outdir"
anat="$outdir/${sub}_fsl_anat"          # fsl_anat appends .anat
A="$anat.anat"

# 1. fsl_anat: reorient, crop neck, bias-correct, brain mask.
#    Keep the non-linear registration: it is what produces T1_biascorr_brain.
if [[ -f "$A/T1_biascorr_brain.nii.gz" && -f "$A/T1_biascorr.nii.gz" ]]; then
    echo "Completed FSL-ANAT output already exists — continuing with FLIRT."
elif [[ -d "$A" ]]; then
    echo "ERROR: FSL-ANAT directory exists, but required output files are missing:"
    echo "$A"
    echo "The previous FSL-ANAT run may be incomplete."
    exit 1
else
    echo "Running FSL-ANAT..."
    "$FSLDIR/bin/fsl_anat" \
        -i "$t1" \
        -o "$anat" \
        --noseg \
        --nosubcortseg
fi

# 2. 9-DOF brain-to-brain registration directly onto the 1 mm MNI grid (182x218x182).
"$FSLDIR/bin/flirt" -in "$A/T1_biascorr_brain" \
      -ref "$std/MNI152_T1_1mm_brain" \
      -dof 9 -interp trilinear \
      -omat "$A/T1_to_MNI_9dof.mat" \
      -out "$A/T1_brain_MNI_1mm"

# 2b. (QC only) whole head in the same space, to check the brain mask.
"$FSLDIR/bin/flirt" -in "$A/T1_biascorr" \
      -ref "$std/MNI152_T1_1mm" \
      -applyxfm -init "$A/T1_to_MNI_9dof.mat" -interp trilinear \
      -out "$A/T1_head_MNI_1mm"

# 3. Crop/pad to 192x192x64, scale to [0,1], write NIfTI (QC) + .npy (training).
python3 "$croppy" "$A/T1_brain_MNI_1mm.nii.gz" "$outdir/${sub}_192_64.nii.gz" \
        --normalize --npy

echo "Done: $outdir/${sub}_192_64.npy"
echo "QC:   fsleyes $std/MNI152_T1_1mm_brain $A/T1_brain_MNI_1mm"
