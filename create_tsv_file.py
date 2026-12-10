import pandas as pd
from pathlib import Path

input_root_dir = Path("data/PhantomOfBern")

output_dir = Path("data/Data_as_np_array")

nifty_files = []
number_of_nifty_files = 0

for file in input_root_dir.rglob("*.nii.gz"):
    nifty_files.append(file)
    number_of_nifty_files += 1

print(f"Number of nifty files found:  {number_of_nifty_files}")
print(f"Example: {nifty_files[0]}")

tsv_file_src = pd.DataFrame(columns=["filename", "site"])
tsv_file_tar = pd.DataFrame(columns=["filename", "site"])

filenames_src = []
filenames_tar = []

nifti_files_src = nifty_files[:len(nifty_files)//2]
nifti_files_tar = nifty_files[len(nifty_files)//2:]

for file in nifti_files_src:
    filename = Path(Path(file.name).stem).stem
    filenames_src.append(filename)

for file in nifti_files_tar:
    filename = Path(Path(file.name).stem).stem
    filenames_tar.append(filename)

tsv_file_src["filename"] = filenames_src
tsv_file_tar["filename"] = filenames_tar

tsv_file_src["site"] = 0 # for now just assign the same site to every scan, since the 2 patients had all there scans here
tsv_file_tar["site"] = 0

rows_src, columns_src = tsv_file_src.shape
print(f"Number of nifti files (rows) in source tsv: {rows_src}, number of columns: {columns_src}")

rows_tar, columns_tar = tsv_file_tar.shape
print(f"Number of nifti files (rows) in target tsv: {rows_tar}, number of columns: {columns_tar}")

tsv_file_src.to_csv(output_dir / 'example_2_patients_src.tsv', index=False, sep='\t')
tsv_file_tar.to_csv(output_dir / 'example_2_patients_tar.tsv', index=False, sep='\t')