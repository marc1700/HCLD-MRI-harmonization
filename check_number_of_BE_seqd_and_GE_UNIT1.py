from pathlib import Path
import nibabel as nib
import numpy as np

input_root = Path(
    "data/SwissFirst_GE-BE_HCs"
)

nifti_files = []

for nifti in input_root.rglob("*.nii.gz"):
    nifti_files.append(nifti)

def keep_only_files_with_string(object_with: str, current_list):
    new_list = [element for element in current_list if object_with in str(element)]
    return new_list

BE_files = keep_only_files_with_string("BE", nifti_files)
GE_files = keep_only_files_with_string("GE", nifti_files)

BE_seqd_files = keep_only_files_with_string("SeqD", BE_files)
GE_MP2RAGE_files = keep_only_files_with_string("MP2RAGE", GE_files)
GE_unit1_files = keep_only_files_with_string("UNIT1", GE_MP2RAGE_files)

print(f"Number of BE seqd: {len(BE_seqd_files)}")
print(f"Number of GE MP2RAGE: {len(GE_MP2RAGE_files)}")
print(f"Number of GE MP2RAGE UNIT1: {len(GE_unit1_files)}")