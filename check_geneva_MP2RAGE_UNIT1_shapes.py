import nibabel as nib
from pathlib import Path
import numpy as np

# base_root = Path("data/PhantomOfBern") # used for the two patients
base_root = Path("data/SwissFirst_GE-BE_HCs/BIDS") # used for training on healthy scnas


nifti_files = []

for file in base_root.rglob("*.nii.gz"):
    nifti_files.append(file)

print(f"Number of nifti files: {len(nifti_files)}")

# now we wnat to check the different shapes/dimensions which we have for the bern seqc and bern seqd and geneva data

# this block was used for training on the healthy controls

def shape_and_location_of_nifti_files(nifti_list):
    bern_seqd = []
    bern_seqd_shapes = []
    geneva_MP2RAGE_UNIT1 = []
    geneva_MP2RAGE_UNIT1_shapes = []

    counter_bern_seqd = 0
    counter_geneva_MP2RAGE_UNIT1 = 0
    
    for element in nifti_list:
        nifti = nib.load(str(element))
        name = Path(element).name

        shape = nifti.shape

        if ("BE_Insel" and "SeqD") in str(name):
            bern_seqd.append(element)
            bern_seqd_shapes.append(shape)
            counter_bern_seqd += 1
        elif ("GE_HU" and "MP2RAGE" and "UNIT1") in str(name):
            geneva_MP2RAGE_UNIT1.append(element)
            geneva_MP2RAGE_UNIT1_shapes.append(shape)
            counter_geneva_MP2RAGE_UNIT1 += 1
        else:
            continue

    unique_shapes_bern_seqd = set(bern_seqd_shapes)
    unique_shapes_geneva_MP2RAGE_UNIT1 = set(geneva_MP2RAGE_UNIT1_shapes)

    return bern_seqd, geneva_MP2RAGE_UNIT1, bern_seqd_shapes, geneva_MP2RAGE_UNIT1_shapes, unique_shapes_bern_seqd, unique_shapes_geneva_MP2RAGE_UNIT1, counter_bern_seqd, counter_geneva_MP2RAGE_UNIT1

bern_seqd, geneva, bern_seqd_shapes, geneva_shapes, unique_shapes_bern_seqd, unique_shapes_geneva, number_bern_seqd, number_geneva = shape_and_location_of_nifti_files(nifti_list=nifti_files)

print(f"Total number of bern seqd: {number_bern_seqd}")
print(f"Number of unique shapes bern: {len(unique_shapes_bern_seqd)}")
print(f"Shapes bern: {unique_shapes_bern_seqd}")
print(f"Total number of geneva: {number_geneva}")
print(f"Number of unique shapes geneva: {len(unique_shapes_geneva)}")
print(f"Shapes geneva: {unique_shapes_geneva}")
