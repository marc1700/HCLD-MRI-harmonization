import nibabel as nib
import numpy as np
from pathlib import Path

input_path_recon = Path('outputs/two_patients/2026-09-28T10-31_sample_run/recon')
input_path_noGN = Path('outputs/two_patients/2026-09-28T10-31_sample_run/noGN')

output_path_recon = Path('outputs/two_patients/2026-09-28T10-31_sample_run_nifti/recon')
output_path_noGN = Path('outputs/two_patients/2026-09-28T10-31_sample_run_nifti/noGN')

original_nifti_dir = Path('data/PhantomOfBern')

original_nifti_files = list(original_nifti_dir.rglob("*.nii.gz"))

np_arrays_recon = list(input_path_recon.rglob("*.npy"))
np_arrays_noGN = list(input_path_noGN.rglob("*.npy"))

def convert_arrays(np_array_paths, output_dir, suffix):
    for array_path in np_array_paths:
        array_name = array_path.stem
        match_found = False

        for nifti_path in original_nifti_files:
            nifti_name = Path(nifti_path.stem).stem

            if array_name == nifti_name + suffix:
                output_array = np.load(array_path).astype(np.float32)
                original_nifti = nib.load(nifti_path)

                if output_array.shape != original_nifti.shape:
                    raise ValueError(
                        f"Shape mismatch for {array_name}: "
                        f"array={output_array.shape}, "
                        f"NIfTI={original_nifti.shape}"
                    )

                header = original_nifti.header.copy()
                header.set_data_dtype(np.float32)

                result = nib.Nifti1Image(
                    output_array,
                    affine=original_nifti.affine,
                    header=header
                )

                save_path = output_dir / f"{array_name}.nii.gz"

                nib.save(result, save_path)

                print(f"Saved: {save_path}")

                match_found = True
                break # once nifti has been converted and saved, there i no reason to continue the loop

        if not match_found:
            print(f"No original NIfTI found for: {array_name}")

convert_arrays(
    np_array_paths=np_arrays_recon,
    output_dir=output_path_recon,
    suffix="_recon",
)

convert_arrays(
    np_array_paths=np_arrays_noGN,
    output_dir=output_path_noGN,
    suffix="_noGN",
)