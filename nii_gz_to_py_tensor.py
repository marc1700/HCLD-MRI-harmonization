import nibabel as nib
import numpy as np
from pathlib import Path

input_root = Path(r"C:\Users\marca\OneDrive\Dokumente\Zivi\Inselspital\Repo\HCLD\data\PhantomOfBern")

output_root = Path(r"C:\Users\marca\OneDrive\Dokumente\Zivi\Inselspital\Repo\HCLD\data\Data_as_np_array")

# find the nifit files 

nifti_files = list(input_root.rglob("*.nii.gz"))

print(f"Found {len(nifti_files)} NIfTI files.") # list of path obejct

number_of_nifit_files_converted = 0

for file in nifti_files:
    name = Path(Path(file.name).stem).stem

    output_path = output_root / f"{name}.npy"

    data_np_array = nib.load(str(file)).get_fdata(dtype=np.float32) # convert .nii.gz file into .np file # make sure that the nifti files have the dimension (192, 192, 64), since the np.arrays have to have this shape 

    # normalize the data (in the paper it says: all preprocessed MRIs aare then normalized to an intensity range of [0, 1])

    data_max = np.max(data_np_array)
    data_min = np.min(data_np_array)

    if data_max > data_min:
        data_np_array = (data_np_array - data_min)/(data_max - data_min)
    else:
        raise ValueError(f"Cannot normalize {file.name}, all voxels have the value {data_min}!")
    np.save(output_path, data_np_array)
    number_of_nifit_files_converted += 1

print(f"Number of nifti files converted to np arrays: {number_of_nifit_files_converted}")    