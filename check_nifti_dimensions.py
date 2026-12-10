import nibabel as nib
from pathlib import Path
import numpy as np

# base_root = Path("data/PhantomOfBern") # used for the two patients
# base_root = Path("data/SwissFirst_GE-BE_HCs/BIDS") # used for training on healthy scnas
base_root = Path("data/all_scans_fsl_processed")

nifti_files = []

for file in base_root.rglob("*.nii.gz"):
    nifti_files.append(file)

print(f"Number of nifti files: {len(nifti_files)}")

# this block was used for the two patients (phantom of bern)
"""
correct_shape_counter = 0
incorrect_shape_counter = 0

for file in nifti_files:
    nifti = nib.load(str(file))
    print("Shape:", nifti.shape)

    if nifti.shape == (192, 192, 64):
        correct_shape_counter += 1
        print(f"Correct shape: {nifti.shape} - {file.name}")
    else:
        incorrect_shape_counter += 1
        print(f"Incorrect shape: {nifti.shape} - {file.name}")

print(f"Correct nifti shapes: {correct_shape_counter}")
print(f"Incorrect nifti shapes: {incorrect_shape_counter}")
"""

# now we wnat to check the different shapes/dimensions which we have for the bern seqc and bern seqd and geneva data

# this block was used for training on the healthy controls
"""
def shape_and_location_of_nifti_files(nifti_list):
    bern_seqc = []
    bern_seqc_shapes = []
    bern_seqd = []
    bern_seqd_shapes = []
    geneva = []
    geneva_shapes = []
    
    for element in nifti_list:
        nifti = nib.load(str(element))
        name = Path(element).name

        shape = nifti.shape

        if ("BE_Insel" and "SeqC") in str(name):
            bern_seqc.append(element)
            bern_seqc_shapes.append(shape)
        elif ("BE_Insel" and "SeqD") in str(name):
            bern_seqd.append(element)
            bern_seqd_shapes.append(shape)
        elif "GE_HU" in str(name):
            geneva.append(element)
            geneva_shapes.append(shape)
        else:
            raise ValueError(f"nifti file found not from bern or geneva: {element}")

    unique_shapes_bern_seqc = set(bern_seqc_shapes)
    unique_shapes_bern_seqd = set(bern_seqd_shapes)
    unique_shapes_geneva = set(geneva_shapes)

    return bern_seqc, bern_seqd, geneva, bern_seqc_shapes, bern_seqd_shapes, geneva_shapes, unique_shapes_bern_seqc, unique_shapes_bern_seqd, unique_shapes_geneva

bern_seqc, bern_seqd, geneva, bern_seqc_shapes, bern_seqd_shapes, geneva_shapes, unique_shapes_bern_seqc, unique_shapes_bern_seqd, unique_shapes_geneva = shape_and_location_of_nifti_files(nifti_list=nifti_files)

def find_nifti_with_only_1_slice_in_third_dim(list_names, list_shapes):
    for name, shape in zip(list_names, list_shapes):
        if shape[2] == 1:
            print(f"File with only one slice in third dimension: {name}")

print(f"Unique shapes for bern seqc: {unique_shapes_bern_seqc}")
print(f"Unique shapes for bern seqd: {unique_shapes_bern_seqd}")
print(f"Unique shapes for geneva: {unique_shapes_geneva}")

print(f"Number of unique shapes for bern seqc: {len(unique_shapes_bern_seqc)}")
print(f"Number of unique shapes for bern seqd: {len(unique_shapes_bern_seqd)}")
print(f"Number of unique shapes for geneva: {len(unique_shapes_geneva)}")

find_nifti_with_only_1_slice_in_third_dim(geneva, geneva_shapes)

"""

def shape_and_location_of_nifti_files(nifti_list):
    bern = []
    bern_shapes = []
    geneva = []
    geneva_shapes = []
    
    for element in nifti_list:
        nifti = nib.load(str(element))
        name = Path(element).name
        parent = Path(element).parent.name

        shape = nifti.shape

        if ("BE") in str(parent):
            bern.append(element)
            bern_shapes.append(shape)
        
        elif "GE" in str(parent):
            geneva.append(element)
            geneva_shapes.append(shape)
        else:
            raise ValueError(f"nifti file found not from bern or geneva: {element}")

    unique_shapes_bern = set(bern_shapes)
    unique_shapes_geneva = set(geneva_shapes)

    return bern, geneva, bern_shapes, geneva_shapes, unique_shapes_bern, unique_shapes_geneva


bern, geneva, bern_shapes, geneva_shapes, unique_shapes_bern, unique_shapes_geneva = shape_and_location_of_nifti_files(nifti_list=nifti_files)

print(f"Number of unique shapes bern: {len(unique_shapes_bern)}")
print(f"Shapes bern: {unique_shapes_bern}")
print(f"Number of unique shapes geneva: {len(unique_shapes_geneva)}")
print(f"Shapes geneva: {unique_shapes_geneva}")
