#!/usr/bin/env bash

set -euo pipefail

# Configure FSL
FSLDIR=/usr/local/fsl
PATH="${FSLDIR}/share/fsl/bin:${PATH}"
export FSLDIR PATH
. "${FSLDIR}/etc/fslconf/fsl.sh"


# Adjust these paths if your folders are elsewhere
INPUT_ROOT="$HOME/Documents/SwissFirst_GE-BE_HCs/BIDS"

# ORIGINAL DIRECTORY NAMES
OUTPUT_ROOT="$HOME/Documents/SwissFirst_GE-BE_HCs_fsl_processed/BIDS"
WORK_ROOT="$HOME/Documents/SwissFirst_GE-BE_HCs_fsl_work"
MATRIX_ROOT="$HOME/Documents/SwissFirst_GE-BE_HCs_fsl_matrices"


# NEW:
# crop_pad_nifti.py must be in the same directory as this shell script.
CROPPY="$(dirname "$0")/crop_pad_nifti.py"


mkdir -p "$OUTPUT_ROOT" "$WORK_ROOT" "$MATRIX_ROOT"


while IFS= read -r -d '' input_file; do

    # Example:
    # sub-.../ses-1/anat/scan.nii.gz
    relative_path="${input_file#"$INPUT_ROOT"/}"
    relative_dir="$(dirname "$relative_path")"
    filename="$(basename "$relative_path")"
    base_name="${filename%.nii.gz}"


    # Reproduce the same BIDS directory structure
    output_dir="$OUTPUT_ROOT/$relative_dir"
    work_dir="$WORK_ROOT/$relative_dir"
    matrix_dir="$MATRIX_ROOT/$relative_dir"

    mkdir -p "$output_dir" "$work_dir" "$matrix_dir"


    # fsl_anat automatically adds ".anat"
    anat_base="$work_dir/$base_name"
    anat_dir="${anat_base}.anat"


    # Final NIfTI retains the original filename.
    final_image="$output_dir/$filename"

    # NEW:
    # Final NumPy file also retains the original basename.
    final_npy="$output_dir/${base_name}.npy"


    final_matrix="$matrix_dir/${base_name}_to_MNI_1mm_9dof.mat"


    echo "=================================================="
    echo "Input:       $input_file"
    echo "Final NIfTI: $final_image"
    echo "Final NumPy: $final_npy"
    echo "=================================================="


    # CHANGED:
    # Skip the scan only if both the NIfTI and NumPy outputs exist.
    if [[ -f "$final_image" && -f "$final_npy" ]]; then
        echo "Final outputs already exist — skipping."
        continue
    fi


    # CHANGED:
    # Check that both required FSL-ANAT outputs exist.
    if [[ -f "$anat_dir/T1_biascorr_brain.nii.gz" && -f "$anat_dir/T1_biascorr.nii.gz" ]]; then

        echo "Completed FSL-ANAT output already exists — continuing."

    elif [[ -d "$anat_dir" ]]; then

        echo "ERROR: An incomplete FSL-ANAT directory exists:"
        echo "$anat_dir"
        echo "Inspect or remove this one directory before rerunning."
        exit 1

    else

        echo "Running FSL-ANAT..."

        # CHANGED:
        # Use the complete FSL-ANAT pipeline.
        # --noreg has been removed because registration is needed to
        # produce the appropriate brain mask.
        # The absolute path avoids the earlier "command not found" error.
        "$FSLDIR/bin/fsl_anat" \
            -i "$input_file" \
            -o "$anat_base" \
            --noseg \
            --nosubcortseg

    fi


    # CHANGED:
    # Calculate the custom 9-DOF brain-to-brain registration.
    # The result is first saved as an intermediate image in the work folder.
    "$FSLDIR/bin/flirt" \
        -in "$anat_dir/T1_biascorr_brain.nii.gz" \
        -ref "$FSLDIR/data/standard/MNI152_T1_1mm_brain.nii.gz" \
        -out "$anat_dir/T1_brain_MNI_1mm.nii.gz" \
        -omat "$final_matrix" \
        -dof 9 \
        -interp trilinear


    # NEW:
    # Apply the same transformation matrix to the whole-head image.
    # This does not calculate another registration.
    # It creates an additional image for quality control of the brain mask.
    "$FSLDIR/bin/flirt" \
        -in "$anat_dir/T1_biascorr.nii.gz" \
        -ref "$FSLDIR/data/standard/MNI152_T1_1mm.nii.gz" \
        -applyxfm \
        -init "$final_matrix" \
        -interp trilinear \
        -out "$anat_dir/T1_head_MNI_1mm.nii.gz"


    # NEW:
    # Center crop/zero pad to 192x192x64, normalize to [0,1],
    # and save the final NIfTI and NumPy files.
    python3 "$CROPPY" \
        "$anat_dir/T1_brain_MNI_1mm.nii.gz" \
        "$final_image" \
        --normalize \
        --npy


    echo "Finished: $filename"

done < <(
    find "$INPUT_ROOT" -type f \
        \( \
            -name "*acq-MPRAGE-SeqC*_T1w.nii.gz" -o \
            -name "*acq-MPRAGE-SeqD*_T1w.nii.gz" -o \
            -name "*acq-MPRAGE-SeqE*_T1w.nii.gz" \
        \) \
        -print0
)


echo "All selected scans finished."