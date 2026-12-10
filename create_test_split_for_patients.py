from pathlib import Path
import argparse
import random
import pandas as pd
import nibabel as nib
import numpy as np

# In this script we create the datasplits test
# As input we can use the raw nifti files or the preprocessed nifti files from the fsl_anat pipeline

def main():
    root = Path("/storage/homefs/mn20c068/insel/HCLD")
    
    # get the nifti files

    input_root = root / "data" / "SwissFirst_GE-BE_HCs" / "BIDS"
    
    nifti_list = list(input_root.rglob("*.nii.gz")) # get all nifti_files

    def remove_files_from_list(object_with: str, current_list):
        new_list = [element for element in current_list if object_with not in str(element)]
        return new_list

    nifti_BE = remove_files_from_list("GE_HU", nifti_list)
    nifti_GE = remove_files_from_list("BE_Insel", nifti_list) 

    def keep_only_files_with_string(object_with: str, current_list):
        new_list = [element for element in current_list if object_with in str(element)]
        return new_list

    BE_seqd = keep_only_files_with_string("SeqD", nifti_BE)
    GE_MP2RAGE = keep_only_files_with_string("MP2RAGE", nifti_GE)

    GE_MP2RAGE_UNIT1 = keep_only_files_with_string("UNIT1", GE_MP2RAGE)

    def list_to_df(current_list, site: str): # create a df, which has the filename as the first column and site as the second column (be -> 0, ge -> 1)
        tsv_df = pd.DataFrame(columns=["filename", "site"])

        filenames = [
            f"{Path(file).name.removesuffix('.nii.gz')}.npy"
            for file in current_list
        ]

        tsv_df["filename"] = filenames

        if site == "be":
            tsv_df["site"] = 0

        elif site == "ge":
            tsv_df["site"] = 1

        else:
            raise ValueError("Invalid site entry, has to be: be or ge!")

        return tsv_df

    output_root = root / "data" / "Data_as_np_array" / "Patients"
    
    def save_df_in_dir(df, output_root, site: str, name_of_tsv: str, tv: str):
        output_dir = Path(output_root / site / tv)

        df.to_csv(output_dir / f"{name_of_tsv}_{site}_{tv}.tsv", index=False, sep='\t')

    # create dfs of the lists

    be_test_df = list_to_df(BE_seqd, "be")
    
    ge_test_df = list_to_df(GE_MP2RAGE_UNIT1, "ge")
    
    # save the dfs in the correct directories

    save_df_in_dir(
        df=be_test_df, 
        output_root=output_root, 
        name_of_tsv="Patients",
        site="Bern",
        tv="test",
    )

    save_df_in_dir(
        df=ge_test_df, 
        output_root=output_root, 
        name_of_tsv="Patients",
        site="Geneva",
        tv="test",
    )

    def nii_gz_to_np_array(current_list, output_root, site: str, tv: str):
        
        output_dir = Path(output_root) /  site / tv
    
        for file in current_list:
            file = Path(file)
            saved_filename = file.name.removesuffix(".nii.gz")

            data_np_array = nib.load(str(file)).get_fdata(dtype=np.float32)

            original_shape = data_np_array.shape

            # normalize the data (in case the fsl_anat preprocessing does not do it), to make sure the data is normalized # in paper they normalized the intensities to the range [0, 1] (i think they normalize after the fsl anat preprocssing)

            data_max = np.max(data_np_array)
            data_min = np.min(data_np_array)
            
            if data_max > data_min:
                data_np_array = (data_np_array - data_min)/(data_max - data_min)
            else:
                raise ValueError(f"Cannot normalize {file.name}, all voxels have the value {data_min}!")
                    

            # center crop to the shape 192x192x64 (in the paper it says 184x184x64 but that doesn't work and fsl output is 192x192x64) -> do it after normalization, because in the paper it was also done like that
            
            transformed_array = transform(data_np_array)

            # center crop to the models required input shape 192x192x64

            final_array = center_crop(transformed_array, (192, 192, 64))

            # check for unexpected shapes
            if final_array.shape != (192, 192, 64):
                raise ValueError(
                    f"Incorrect final shape for {file.name}: "
                    f"{original_shape} -> {transformed_array.shape} "
                    f"-> {final_array.shape}"
                )

            print(
                f"Name of file: {file.name}\n"
                f"Shape: {original_shape}\n"
                f"{transformed_array.shape} -> {final_array.shape}\n"
                f"Saved file as: {saved_filename}.npy"
            )
            
            output_path = output_dir / f"{saved_filename}.npy"
            np.save(output_path, final_array)

    def transform(np_array):
        return np.transpose(np_array, (2, 1, 0))
    
    def center_crop(np_array, target_shape):
        cropped_np_array = np_array[((np_array.shape[0]//2) - (target_shape[0]//2)):((np_array.shape[0]//2) + (target_shape[0]//2)), ((np_array.shape[1]//2) - (target_shape[1]//2)):((np_array.shape[1]//2) + (target_shape[1]//2)), ((np_array.shape[2]//2) - (target_shape[2]//2)):((np_array.shape[2]//2) + (target_shape[2]//2))]
        return cropped_np_array

    nii_gz_to_np_array(
        current_list=BE_seqd,
        output_root=output_root,
        site="Bern",
        tv="test",
    )

    nii_gz_to_np_array(
        current_list=GE_MP2RAGE_UNIT1,
        output_root=output_root,
        site="Geneva",
        tv="test",
    )
        
if __name__ == "__main__":
    main()