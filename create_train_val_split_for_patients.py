from pathlib import Path
import argparse
import random
import pandas as pd
import nibabel as nib
import numpy as np

# In this script we create the datasplits train, val and test
# As input we can use the raw nifti files or the preprocessed nifti files from the fsl_anat pipeline

def main():
    root = Path("/storage/homefs/mn20c068/insel/HCLD")
    
    # get the nifti files

    input_root = root / "data" / "Patients" / "all_scans_fsl_processed"
    
    nifti_list = list(input_root.rglob("*.nii.gz")) # get all nifti_files

    def remove_files_from_list(object_with: str, current_list):
        new_list = [element for element in current_list if object_with not in str(element)]
        return new_list

    nifti_BE = remove_files_from_list("GE", nifti_list)
    nifti_GE = remove_files_from_list("BE", nifti_list)

    def split_bern_data_into_tv(current_list): # tvt (train, val, test)
        list_be = sorted(current_list)

        # set seed
        random.seed(42)

        train_list_be = random.sample(list_be, 63)
        
        val_list_be = [element for element in list_be if element not in train_list_be]
        
        len_train_be = len(train_list_be)
        len_val_be = len(val_list_be)

        if len_train_be == 63 and len_val_be == 16:
            print("Datasplit for Bern seqc correct!")
            
            
        return train_list_be, val_list_be

    def split_geneva_data_into_tv(current_list): # tvt (train, val, test)
        list_ge = sorted(current_list)
                
        # set seed
        random.seed(42)
        
        train_list_ge = random.sample(list_ge, 25)
                
        val_list_ge = [element for element in list_ge if element not in train_list_ge]
                
        len_train = len(train_list_ge)
        len_val = len(val_list_ge)

        if len_train == 25 and len_val == 6:
            print("Datasplit for Geneva correct!")
        
        return train_list_ge, val_list_ge

    be_train_list, be_val_list = split_bern_data_into_tv(nifti_BE)
    ge_train_list, ge_val_list = split_geneva_data_into_tv(nifti_GE)

    # to do next: these 4 lists should contain the paths to the nifti files, the lists are already split into train and val
    # so next up is to convert them to np arrays and then save these np arrays in the data as np array folder
    
    def list_to_df(current_list, site: str): # create a df, which has the filename as the first column and site as the second column (be -> 0, ge -> 1)
        tsv_df = pd.DataFrame(columns=["filename", "site"])

        filenames = [f"{Path(file).parent.name}.npy" for file in current_list]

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

    be_train_df = list_to_df(be_train_list, "be")
    be_val_df = list_to_df(be_val_list, "be")
    
    ge_train_df = list_to_df(ge_train_list, "ge")
    ge_val_df = list_to_df(ge_val_list, "ge")
    
    # save the dfs in the correct directories

    save_df_in_dir(
        df=be_train_df, 
        output_root=output_root, 
        name_of_tsv="Patients",
        site="Bern",
        tv="train",
    )

    save_df_in_dir(
        df=be_val_df, 
        output_root=output_root, 
        name_of_tsv="Patients",
        site="Bern",
        tv="val",
    )

    save_df_in_dir(
        df=ge_train_df, 
        output_root=output_root, 
        name_of_tsv="Patients",
        site="Geneva",
        tv="train",
    )

    save_df_in_dir(
        df=ge_val_df, 
        output_root=output_root, 
        name_of_tsv="Patients",
        site="Geneva",
        tv="val",
    )

    def nii_gz_to_np_array(current_list, output_root, site: str, tv: str):
        
        output_dir = Path(output_root) /  site / tv
    
        for file in current_list:
            file = Path(file)
            saved_filename = file.parent.name

            data_np_array = nib.load(str(file)).get_fdata(dtype=np.float32)

            # normalize the data (in case the fsl_anat preprocessing does not do it), to make sure the data is normalized # in paper they normalized the intensities to the range [0, 1] (i think they normalize after the fsl anat preprocssing)

            data_max = np.max(data_np_array)
            data_min = np.min(data_np_array)
            
            if data_max > data_min:
                data_np_array = (data_np_array - data_min)/(data_max - data_min)
            else:
                raise ValueError(f"Cannot normalize {file.name}, all voxels have the value {data_min}!")
                    

            # center crop to the shape 184x184x64 -> do it after normalization, because in the paper it was also done like that
            
            #fsl_pocessed data has shape 192x192x64, so leave this line below out (not point of cropping to that size, if it already is that size)
            # array_normalized_transformed_cropped = center_crop(transformed_array, (192, 192, 64)) # in the paper it says 184x184x64, but that doesn't work, so try 192x192x64 

            print(
                f"Name of file: {file.name}\n"
                f"Shape: {data_np_array.shape}\n"
                f"Saved file as: {saved_filename}.npy"
            )
            
            output_path = output_dir / f"{saved_filename}.npy"
            np.save(output_path, data_np_array)

    nii_gz_to_np_array(
        current_list=be_train_list,
        output_root=output_root,
        site="Bern",
        tv="train",
    )

    nii_gz_to_np_array(
        current_list=be_val_list,
        output_root=output_root,
        site="Bern",
        tv="val",
    )

    nii_gz_to_np_array(
        current_list=ge_train_list,
        output_root=output_root,
        site="Geneva",
        tv="train",
    )

    nii_gz_to_np_array(
        current_list=ge_val_list,
        output_root=output_root,
        site="Geneva",
        tv="val",
    )
        
if __name__ == "__main__":
    main()