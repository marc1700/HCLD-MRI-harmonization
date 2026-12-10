from pathlib import Path
import argparse
import random
import pandas as pd
import nibabel as nib
import numpy as np

# In this script we create the datasplits train, val and test
# As input we can use the raw nifti files or the preprocessed nifti files from the fsl_anat pipeline
# The 

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--FSL_anat_processed", type=int, required=True, choices=[0, 1],)

    args = parser.parse_args()

    root = Path("/storage/homefs/mn20c068/insel/HCLD")

    FSL_processed = bool(args.FSL_anat_processed)
    
    if FSL_processed == True:
        input_root = Path(root / "data/SwissFirst_GE-BE_HCs_fsl_anat_processed")
    elif FSL_processed == False:
        input_root = Path(root / "data/SwissFirst_GE-BE_HCs")
    else:
        raise ValueError("Invalid input whether data was FSL processed or not!")

    output_root = Path(root / "data" / "Data_as_np_array")

    if FSL_processed == True:
        output_root = Path(output_root / "Fsl_anat_processed")
    elif FSL_processed == False:
        output_root = Path(output_root / "Not_fsl_anat_processed")
    else:
        raise ValueError("Invalid input whether data was FSL processed or not!")

    # get the nifti files
    
    nifti_list = list(input_root.rglob("*.nii.gz")) # get all nifti_files

    def remove_files_from_list(object_with: str, current_list):
        new_list = [element for element in current_list if object_with not in str(element)]
        return new_list

    nifti_no_MP2RAGE_list = remove_files_from_list("MP2RAGE", nifti_list)
    nifti_no_MP2RAGE_no_MDEFT_list = remove_files_from_list("MDEFT", nifti_no_MP2RAGE_list)

    def split_bern_data_into_tvt(current_list): # tvt (train, val, test)
        list_no_ge = remove_files_from_list("sub-CH_GE_HU", current_list)

        list_no_ge = sorted(list_no_ge)

        list_seqc = remove_files_from_list("SeqD", list_no_ge)

        list_seqd = remove_files_from_list("SeqC", list_no_ge)

        list_with_seqc_and_seqd = [list_seqc, list_seqd]
        # set seed
        random.seed(42)

        for this_list in list_with_seqc_and_seqd:
            if this_list == list_seqc:
                train_list_be_seqc = random.sample(this_list, 21)
                
                list_be_no_train_seqc = [element for element in this_list if element not in train_list_be_seqc]
                
                val_list_be_seqc = random.sample(list_be_no_train_seqc, 5)

                test_list_be_seqc = [element for element in list_be_no_train_seqc if element not in val_list_be_seqc]

                len_train_seqc = len(train_list_be_seqc)
                len_val_seqc = len(val_list_be_seqc)
                len_test_seqc = len(test_list_be_seqc)

                if len_train_seqc == 21 and len_val_seqc == 5 and len_test_seqc == 5:
                    print("Datasplit for Bern seqc correct!")
            elif this_list == list_seqd:
                # HC000035 has runs 1 and 2: place both in the training split
                train_list_be_seqd_HC_35 = [patient for patient in this_list if "sub-CH_BE_Insel_HC000035" in str(patient)]

                this_list_no_HC_35 = [patient for patient in this_list if "sub-CH_BE_Insel_HC000035" not in str(patient)]

                assert len(train_list_be_seqd_HC_35) == 2

                # Select another 18 scans to obtain 20 training scans in total
                train_list_be_seqd_no_HC_35 = random.sample(this_list_no_HC_35, 18)

                train_list_be_seqd = (train_list_be_seqd_HC_35 + train_list_be_seqd_no_HC_35)

                list_be_no_train_seqd = [element for element in this_list if element not in train_list_be_seqd]
                
                val_list_be_seqd = random.sample(list_be_no_train_seqd, 4)

                test_list_be_seqd = [element for element in list_be_no_train_seqd if element not in val_list_be_seqd]

                len_train_seqd = len(train_list_be_seqd)
                len_val_seqd = len(val_list_be_seqd)
                len_test_seqd = len(test_list_be_seqd)

                if len_train_seqd == 20 and len_val_seqd == 4 and len_test_seqd == 4:
                    print("Datasplit for Bern seqd correct!")
            
        return train_list_be_seqc, val_list_be_seqc, test_list_be_seqc, train_list_be_seqd, val_list_be_seqd, test_list_be_seqd

    def split_geneva_data_into_tvt(current_list): # tvt (train, val, test)
        list_no_be = remove_files_from_list("sub-CH_BE_Insel", current_list)
        
        list_no_be = sorted(list_no_be)
                
        # set seed
        random.seed(42)
        
        train_list_ge = random.sample(list_no_be, 28)
                
        list_ge_no_train = [element for element in list_no_be if element not in train_list_ge]
                
        val_list_ge = random.sample(list_ge_no_train, 6)
        
        test_list_ge = [element for element in list_ge_no_train if element not in val_list_ge]

        len_train = len(train_list_ge)
        len_val = len(val_list_ge)
        len_test = len(test_list_ge)

        if len_train == 28 and len_val == 6 and len_test == 6:
            print("Datasplit for Geneva correct!")
        
        return train_list_ge, val_list_ge, test_list_ge

    be_train_list_seqc, be_val_list_seqc, be_test_list_seqc, be_train_list_seqd, be_val_list_seqd, be_test_list_seqd = split_bern_data_into_tvt(nifti_no_MP2RAGE_no_MDEFT_list)
    ge_train_list, ge_val_list, ge_test_list = split_geneva_data_into_tvt(nifti_no_MP2RAGE_no_MDEFT_list)

    # to do next: these 6 lists should contain the paths to the nifti files, the lists are already split into train, val test
    # so next up is to convert them to np arrays and then save these np arrays in the data as np array folder
    
    def list_to_df(current_list, site: str): # create a df, which has the filename as the first column and site as the second column (be -> 0, ge -> 1)
        tsv_df = pd.DataFrame(columns=["filename", "site"])

        filenames = [Path(file).name.replace(".nii.gz", ".npy") for file in current_list]

        tsv_df["filename"] = filenames

        if site == "be":
            tsv_df["site"] = 0

        elif site == "ge":
            tsv_df["site"] = 1

        else:
            raise ValueError("Invalid site entry, has to be: be or ge!")

        return tsv_df

    def save_df_in_dir(df, output_root, name_of_tsv: str, site: str, tvt: str, seq_type: str | None = None):
        
        if site == "Bern":
            output_dir = Path(output_root / site / seq_type / tvt)

            df.to_csv(output_dir / f"{name_of_tsv}.tsv", index=False, sep='\t')
        else:
            output_dir = Path(output_root / site / tvt)
        
            df.to_csv(output_dir / f"{name_of_tsv}.tsv", index=False, sep='\t')
        

    # create dfs of the lists

    be_seqc_train_df = list_to_df(be_train_list_seqc, "be")
    be_seqc_val_df = list_to_df(be_val_list_seqc, "be")
    be_seqc_test_df = list_to_df(be_test_list_seqc, "be")

    be_seqd_train_df = list_to_df(be_train_list_seqd, "be")
    be_seqd_val_df = list_to_df(be_val_list_seqd, "be")
    be_seqd_test_df = list_to_df(be_test_list_seqd, "be")

    ge_train_df = list_to_df(ge_train_list, "ge")
    ge_val_df = list_to_df(ge_val_list, "ge")
    ge_test_df = list_to_df(ge_test_list, "ge")

    # save the dfs in the correct directories

    save_df_in_dir(
        df=be_seqc_train_df, 
        output_root=output_root, 
        name_of_tsv="be_seqc_train",
        site="Bern",
        tvt="train",
        seq_type="SeqC"
    )

    save_df_in_dir(
        df=be_seqc_val_df, 
        output_root=output_root, 
        name_of_tsv="be_seqc_val",
        site="Bern",
        tvt="val",
        seq_type="SeqC"
    )

    save_df_in_dir(
        df=be_seqc_test_df, 
        output_root=output_root, 
        name_of_tsv="be_seqc_test",
        site="Bern",
        tvt="test",
        seq_type="SeqC"
    )

    save_df_in_dir(
        df=be_seqd_train_df, 
        output_root=output_root, 
        name_of_tsv="be_seqd_train",
        site="Bern",
        tvt="train",
        seq_type="SeqD"
    )
    
    save_df_in_dir(
        df=be_seqd_val_df, 
        output_root=output_root, 
        name_of_tsv="be_seqd_val",
        site="Bern",
        tvt="val",
        seq_type="SeqD"
    )

    save_df_in_dir(
        df=be_seqd_test_df, 
        output_root=output_root, 
        name_of_tsv="be_seqd_test",
        site="Bern",
        tvt="test",
        seq_type="SeqD"
    )

    save_df_in_dir(
        df=ge_train_df, 
        output_root=output_root, 
        name_of_tsv="ge_train",
        site="Geneva",
        tvt="train"
    )
    
    save_df_in_dir(
        df=ge_val_df, 
        output_root=output_root, 
        name_of_tsv="ge_val",
        site="Geneva",
        tvt="val"
    )
    
    save_df_in_dir(
        df=ge_test_df, 
        output_root=output_root, 
        name_of_tsv="ge_test",
        site="Geneva",
        tvt="test"
    )

    def nii_gz_to_np_array(current_list, output_root, site: str, tvt: str, seq_type: str | None = None):
        if site == "Bern":
            if seq_type is None:
                raise ValueError("Seq type has to be provided for Bern!")
            elif seq_type in {"SeqC", "SeqD"}:
                output_dir = Path(output_root) / site / seq_type /  tvt
        else:
            output_dir = Path(output_root) / site /  tvt
    
        for file in current_list:
            file = Path(file)
            name = file.name.removesuffix(".nii.gz")

            data_np_array = nib.load(str(file)).get_fdata(dtype=np.float32)

            # normalize the data (in case the fsl_anat preprocessing does not do it), to make sure the data is normalized # in paper they normalized the intensities to the range [0, 1] (i think they normalize after the fsl anat preprocssing)

            data_max = np.max(data_np_array)
            data_min = np.min(data_np_array)
            
            if data_max > data_min:
                data_np_array = (data_np_array - data_min)/(data_max - data_min)
            else:
                raise ValueError(f"Cannot normalize {file.name}, all voxels have the value {data_min}!")


            # transform the shape from (b, a, a) to (a, a, b) since the paper uses (184, 184, 64) (for bern all scans are the same shape which is (176, 256, 256), so change that to (256, 256, 176))

            if FSL_processed == True: # fsl processed files don't need to be transformed, becasue we included cropping at the end to give them the shape 192x192x64
                transformed_array = data_np_array
            elif FSL_processed == False: # this cropping was only done for the not fsl processed files
                if site == "Bern":
                    transformed_array = transform(data_np_array)
                elif site == "Geneva":
                    a, b, c = data_np_array.shape

                    if a == b:
                        transformed_array = data_np_array
                    elif b == c:
                        transformed_array = transform(data_np_array)
                    elif (a < b) and (a < c) and (b != c):
                        transformed_array = transform(data_np_array)
                    

            # center crop to the shape 184x184x64 -> do it after normalization, because in the paper it was also done like that
            
            array_normalized_transformed_cropped = center_crop(transformed_array, (192, 192, 64)) # in the paper it says 184x184x64, but that doesn't work, so try 192x192x64

            print(
                f"{file.name}: "
                f"{data_np_array.shape} -> "
                f"{transformed_array.shape} -> "
                f"{array_normalized_transformed_cropped.shape}"
            )
            
            output_path = output_dir / f"{name}.npy"
            np.save(output_path, array_normalized_transformed_cropped)

    def transform(np_array):
        return np.transpose(np_array, (2, 1, 0))
    
    def center_crop(np_array, target_shape):
        cropped_np_array = np_array[((np_array.shape[0]//2) - (target_shape[0]//2)):((np_array.shape[0]//2) + (target_shape[0]//2)), ((np_array.shape[1]//2) - (target_shape[1]//2)):((np_array.shape[1]//2) + (target_shape[1]//2)), ((np_array.shape[2]//2) - (target_shape[2]//2)):((np_array.shape[2]//2) + (target_shape[2]//2))]
        return cropped_np_array


    nii_gz_to_np_array(
        current_list=be_train_list_seqc,
        output_root=output_root,
        site="Bern",
        seq_type="SeqC",
        tvt="train",
    )

    nii_gz_to_np_array(
        current_list=be_val_list_seqc,
        output_root=output_root,
        site="Bern",
        seq_type="SeqC",
        tvt="val",
    )

    nii_gz_to_np_array(
        current_list=be_test_list_seqc,
        output_root=output_root,
        site="Bern",
        seq_type="SeqC",
        tvt="test",
    )

    nii_gz_to_np_array(
        current_list=be_train_list_seqd,
        output_root=output_root,
        site="Bern",
        seq_type="SeqD",
        tvt="train",
    )
    
    nii_gz_to_np_array(
        current_list=be_val_list_seqd,
        output_root=output_root,
        site="Bern",
        seq_type="SeqD",
        tvt="val",
    )

    nii_gz_to_np_array(
        current_list=be_test_list_seqd,
        output_root=output_root,
        site="Bern",
        seq_type="SeqD",
        tvt="test",
    )

    nii_gz_to_np_array(
        current_list=ge_train_list,
        output_root=output_root,
        site="Geneva",
        tvt="train",
    )

    nii_gz_to_np_array(
        current_list=ge_val_list,
        output_root=output_root,
        site="Geneva",
        tvt="val",
    )

    nii_gz_to_np_array(
        current_list=ge_test_list,
        output_root=output_root,
        site="Geneva",
        tvt="test",
    )

        
if __name__ == "__main__":
    main()