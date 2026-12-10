from pathlib import Path
import argparse
import random
import pandas as pd
import nibabel as nib
import numpy as np

input_root = Path("data/SwissFirst_GE-BE_HCs")

def check_number_of_nifti_files(input_root):
    nifti_files = list([element for element in input_root.rglob("*.nii.gz")])

    return nifti_files, len(nifti_files)

def check_number_of_MDEFT_files(input_root):
    MDEFT_files = list([element for element in input_root.rglob("*.nii.gz") if "MDEFT" in str(element)])
    
    return MDEFT_files, len(MDEFT_files)

def check_number_of_MPRAGE_files(input_root):
    MPRAGE_files = list([element for element in input_root.rglob("*.nii.gz") if "MPRAGE" in str(element)])

    return MPRAGE_files, len(MPRAGE_files)
        
def check_number_of_MP2RAGE_files(input_root):
    MP2RAGE_files = list([element for element in input_root.rglob("*.nii.gz") if "MP2RAGE" in str(element)])
    
    return MP2RAGE_files, len(MP2RAGE_files)

def check_number_of_seqc_and_seqd(current_list):
    number_of_seqc = list([element for element in current_list if "SeqC" in str(element)])
    number_of_seqd = list([element for element in current_list if "SeqD" in str(element)])
    number_of_seqe = list([element for element in current_list if "SeqE" in str(element)])

    return len(current_list), len(number_of_seqc), len(number_of_seqd), len(number_of_seqe)

def check_number_of_run_1_and_2(current_list):
    number_of_run_1 = list([element for element in current_list if "run-1" in str(element)])
    number_of_run_2 = list([element for element in current_list if "run-2" in str(element)])

    return len(current_list), len(number_of_run_1), len(number_of_run_2)

def check_number_of_be_and_ge(current_list):
    number_of_be = list([element for element in current_list if "BE_Insel" in str(element)])
    number_of_ge = list([element for element in current_list if "GE_HU" in str(element)])

    return len(current_list), len(number_of_be), len(number_of_ge)


nifti_list, number_of_nifti = check_number_of_nifti_files(input_root=input_root)
MDEFT_list, number_of_MDEFT = check_number_of_MDEFT_files(input_root=input_root)
MPRAGE_list, number_of_MPRAGE = check_number_of_MPRAGE_files(input_root=input_root)
_, MPRAGE_number_be, MPRAGE_number_ge = check_number_of_be_and_ge(current_list=MPRAGE_list)
_, MPRAGE_number_of_run_1, MPRAGE_number_of_run_2 = check_number_of_run_1_and_2(current_list=MPRAGE_list)
_, MPRAGE_number_seqc, MPRAGE_number_seqd, MPRAGE_number_seqe = check_number_of_seqc_and_seqd(current_list=MPRAGE_list)
MP2RAGE_list, number_of_MP2RAGE = check_number_of_MP2RAGE_files(input_root=input_root)
_, MP2RAGE_number_be, MP2RAGE_number_ge = check_number_of_be_and_ge(current_list=MP2RAGE_list)
_, MP2RAGE_number_of_run_1, MP2RAGE_number_of_run_2 = check_number_of_run_1_and_2(current_list=MP2RAGE_list)
_, MP2RAGE_number_seqc, MP2RAGE_number_seqd, MP2RAGE_number_seqe = check_number_of_seqc_and_seqd(current_list=MP2RAGE_list)


print(f"Number of Nifti files: {number_of_nifti}")
print(f"Number of MDEFT files: {number_of_MDEFT}")
print(f"Number of MPRAGE files: {number_of_MPRAGE}")
print(f"Number of MPRAGE Bern files ({MPRAGE_number_be}) and Geneva files ({MPRAGE_number_ge})")
print(f"Number of MPRAGE run-1 files ({MPRAGE_number_of_run_1}) and run-2 files ({MPRAGE_number_of_run_2})")
print(f"Number of MPRAGE seqc files ({MPRAGE_number_seqc}) and seqd files ({MPRAGE_number_seqd}) and seqe files ({MPRAGE_number_seqe})")
print(f"Number of MP2RAGE files: {number_of_MP2RAGE}")
print(f"Number of MP2RAGE Bern files ({MP2RAGE_number_be}) and Geneva files ({MP2RAGE_number_ge})")
print(f"Number of MP2RAGE run-1 files ({MP2RAGE_number_of_run_1}) and run-2 files ({MP2RAGE_number_of_run_2})")
print(f"Number of MP2RAGE seqc files ({MP2RAGE_number_seqc}) and seqd files ({MP2RAGE_number_seqd}) and seqe files ({MP2RAGE_number_seqe})")