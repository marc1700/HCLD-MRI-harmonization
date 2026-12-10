from pathlib import Path
import argparse
import random
import pandas as pd
import nibabel as nib
import numpy as np

# In this script, we check the dimensions of the fsl processed .nii.gz files

def main():
    root_dir = Path("/storage/homefs/mn20c068/insel/HCLD/data/SwissFirst_GE-BE_HCs_fsl_anat_processed")

    shapes = []
    filenames = []
    
    for file in root_dir.rglob("*.nii.gz"):
        nifti = nib.load(str(file))
        name = Path(file).name 
        shape = nifti.shape
        shapes.append(shape)
        filenames.append(name)

    dict_of_filename_and_shape = dict(zip(filenames, shapes))

    for name, shape in dict_of_filename_and_shape.items():
        print(name, shape)

    print(f"Unique shapes: {set(shapes)}")


if __name__ == "__main__":
    main()