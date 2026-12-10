from pathlib import Path
import numpy as np

input_path_recon = Path('outputs/two_patients/2026-09-28T10-31_sample_run/recon')
input_path_noGN = Path('outputs/two_patients/2026-09-28T10-31_sample_run/noGN')

np_arrays_recon = list(input_path_recon.rglob("*.npy"))
np_arrays_noGN = list(input_path_noGN.rglob("*.npy"))

shapes_of_recon = []
shapes_of_noGN = []

for file in np_arrays_recon:
    filename = file.name
    array = np.load(str(file))

    print(f"The shape of the following array {filename} is: {array.shape}")
    shapes_of_recon.append(array.shape)

for file in np_arrays_noGN:
    filename = file.name
    array = np.load(str(file))

    print(f"The shape of the following array {filename} is: {array.shape}")
    shapes_of_noGN.append(array.shape)

set_of_recon = set(shapes_of_recon)
set_of_noGN = set(shapes_of_noGN)

print(f"Unique np array shapes of recon: {set_of_recon}")
print(f"Unique np array shapes of noGN: {set_of_noGN}")