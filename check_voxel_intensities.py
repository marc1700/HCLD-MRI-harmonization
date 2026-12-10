from pathlib import Path
import nibabel as nib
import numpy as np

input_root = Path(
    "data/all_scans_fsl_processed"
)

number_of_files = 0
problematic_files = []

for file in sorted(input_root.rglob("*.nii.gz")):
    number_of_files += 1

    # Read the NIfTI data
    data = nib.load(str(file)).get_fdata(dtype=np.float32)

    data_min = float(np.min(data))
    data_max = float(np.max(data))
    data_mean = float(np.mean(data))
    nonzero_voxels = int(np.count_nonzero(data))
    total_voxels = int(data.size)
    nonzero_percentage = 100 * nonzero_voxels / total_voxels

    print(
        f"{file.parent.name}: "
        f"shape={data.shape}, "
        f"min={data_min:.6f}, "
        f"max={data_max:.6f}, "
        f"mean={data_mean:.6f}, "
        f"nonzero={nonzero_voxels}/{total_voxels} "
        f"({nonzero_percentage:.2f}%)"
    )

    # Detect entirely empty, constant or invalid images
    if (
        data_max == data_min
        or not np.isfinite(data).all()
        or nonzero_voxels == 0
    ):
        problematic_files.append(file)

print("\nSummary")
print(f"Number of NIfTI files checked: {number_of_files}")
print(f"Number of problematic files: {len(problematic_files)}")

for file in problematic_files:
    print(f"Problematic: {file}")