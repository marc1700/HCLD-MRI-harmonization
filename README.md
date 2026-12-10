# HCLD MRI Harmonization

This repository extends the original [HCLD repository](https://github.com/MW1798/HCLD) with scripts for preprocessing, dataset preparation, training, and inference on MRI data acquired in Bern and Geneva.

The project investigates MRI style harmonization between different sites and acquisition protocols using a conditional latent diffusion model.

MRI data, NumPy arrays, trained weights, and generated outputs are not included in this repository.

## Computational environments

Two systems were used.

### Linux workstation

FSL preprocessing was performed on a Linux workstation with FSL already installed.

The preprocessing pipeline was executed using:

```text
fsl_anat_pipeline_with_flirt.sh
```

### Ubelix HPC cluster

Dataset preparation, model training, and inference were performed on the University of Bern Ubelix HPC cluster using Slurm.

The original project dependencies are provided in `requirements.txt`.

The Conda environment was activated in the Slurm scripts using:

```bash
module load Anaconda3
eval "$(conda shell.bash hook)"
conda activate hcld # name of venv
export PYTHONNOUSERSITE=1
```

## Data

The following MRI datasets were used.

### Healthy controls

| Site | Acquisition |
|---|---|
| Bern | MPRAGE SeqC |
| Bern | MPRAGE SeqD |
| Geneva | MPRAGE |
| Geneva | MP2RAGE UNIT1 |

### Patients

| Site | Acquisition |
|---|---|
| Bern | MPRAGE SeqD |
| Geneva | MP2RAGE UNIT1 |

## Pipeline overview

The complete processing and modelling workflow was:

1. Preprocess MRI scans with FSL.
2. Convert NIfTI files to NumPy arrays.
3. Normalize voxel intensities to `[0, 1]`.
4. Transform and crop the arrays to `192 × 192 × 64`.
5. Create training, validation, and test/inference splits.
6. Train the HCLD model on Ubelix.
7. Save trained diffusion-model checkpoints.
8. Load a checkpoint and run inference on the selected datasets.

## 1. FSL preprocessing

The script

```text
fsl_anat_pipeline_with_flirt.sh
```

was executed on the Linux workstation which had fsl already installed.

## 2. Healthy-control dataset preparation

The script

```text
create_data_splits.py
```

was used to create training, validation, and test splits for:

- Bern MPRAGE SeqC;
- Bern MPRAGE SeqD;
- Geneva MPRAGE.

The script was run separately for FSL-preprocessed and non-FSL data.

For FSL-preprocessed data:

```bash
python create_data_splits.py --FSL_anat_processed 1
```

For non-FSL data:

```bash
python create_data_splits.py --FSL_anat_processed 0
```

The script:

- selects the relevant NIfTI files;
- creates training, validation, and test splits;
- normalizes voxel intensities to `[0, 1]`;
- saves the scans as `.npy` files;
- creates TSV annotation files.

For non-FSL data, the axes are additionally transformed and the arrays are center-cropped to:

```text
(192, 192, 64)
```

This ensures that the non-FSL arrays have the same dimensions as the FSL-preprocessed arrays.

## 3. Patient training and validation data

The script

```text
create_train_val_split_for_patients.py
```

was used to prepare:

- Bern patient MPRAGE SeqD data;
- Geneva patient MP2RAGE UNIT1 data.

The script:

- separates the scans by site;
- creates training and validation splits;
- normalizes voxel intensities to `[0, 1]`;
- saves the arrays as `.npy` files;
- creates TSV annotation files.

The patient scans had already been FSL-preprocessed to `192 × 192 × 64`, so no additional cropping was required.

## 4. External inference data

The script

```text
create_test_split_for_patients.py
```

was used to prepare the healthy-control datasets used for inference after training on patient data:

- Bern healthy-control MPRAGE SeqD;
- Geneva healthy-control MP2RAGE UNIT1.

The script:

- selects the relevant acquisitions;
- normalizes voxel intensities to `[0, 1]`;
- transforms the array axes;
- center-crops the arrays to `192 × 192 × 64`;
- saves the arrays as `.npy` files;
- creates the corresponding TSV annotation files.

These scans are stored in directories named `test`, but they are healthy-control external inference datasets rather than a held-out patient test cohort.

## 5. Dataset definitions

Dataset classes and data locations are defined in:

```text
data/MRIdata.py
```

For example:

```python
class Patient_geneva_train(MRIdata_3d):
    def __init__(self):
        image_dir = Path(
            "data/Data_as_np_array/Patients/Geneva/train/"
        )
        annotation_file = pd.read_csv(
            "data/Data_as_np_array/Patients/Geneva/train/"
            "Patients_Geneva_train.tsv",
            sep="\t",
        )
        super().__init__(image_dir, annotation_file)


class Patient_geneva_val(MRIdata_3d):
    def __init__(self):
        image_dir = Path(
            "data/Data_as_np_array/Patients/Geneva/val/"
        )
        annotation_file = pd.read_csv(
            "data/Data_as_np_array/Patients/Geneva/val/"
            "Patients_Geneva_val.tsv",
            sep="\t",
        )
        super().__init__(image_dir, annotation_file)
```

The expected patient-data structure is:

```text
data/
└── Data_as_np_array/
    └── Patients/
        ├── Bern/
        │   ├── train/
        │   ├── val/
        │   └── test/
        └── Geneva/
            ├── train/
            ├── val/
            └── test/
```

Each split directory contains:

- processed `.npy` files;
- a TSV file containing the columns `filename` and `site`.

The paths in `data/MRIdata.py` must be adjusted if a different directory structure is used.

## 6. Model training

Model training is performed with:

```text
train_HCLD.py
```

The following dataset arguments are relevant:

| Argument | Dataset |
|---|---|
| `be_seqc_fsl` | FSL-preprocessed Bern healthy-control MPRAGE SeqC |
| `be_seqd_fsl` | FSL-preprocessed Bern healthy-control MPRAGE SeqD |
| `ge_fsl` | FSL-preprocessed Geneva healthy-control MPRAGE |
| `be_seqc` | Not FSL-preprocessed Bern healthy-control MPRAGE SeqC |
| `be_seqd` | Not FSL-preprocessed Bern healthy-control MPRAGE SeqD |
| `ge` | Not FSL-preprocessed Geneva healthy-control MPRAGE |
| `patients_be` | FSL-preprocessed Bern patient MPRAGE SeqD |
| `patients_ge` | FSL-preprocessed Geneva patient MP2RAGE UNIT1 |

Example: training from the Geneva patient domain to the Bern patient domain:

```bash
python train_HCLD.py \
    --train_and_val_src patients_ge \
    --train_and_val_tar patients_be \
    --base_save_dir patients_ge_to_be \
    --run_name patients_ge_to_be
```

The training script uses both the training and validation datasets and periodically saves diffusion-model checkpoints.

Training was submitted to Ubelix using the corresponding scripts in the `slurm/` directory.

## 7. Inference using trained weights

Inference with a trained diffusion-model checkpoint is performed using:

```text
infer_HCLD_DDIM_trained_weights.py
```

The following inference dataset arguments were added:

| Argument | Dataset |
|---|---|
| `be_seqd_fsl` | FSL-preprocessed Bern healthy-control MPRAGE SeqD |
| `ge_fsl` | FSL-preprocessed Geneva healthy-control MPRAGE |
| `be_seqd_raw` | Bern healthy-control MPRAGE SeqD prepared for patient-model inference |
| `ge_MP2RAGE_UNIT1_raw` | Geneva healthy-control MP2RAGE UNIT1 prepared for patient-model inference |

Example:

```bash
python infer_HCLD_DDIM_trained_weights.py \
    --diffusion_model_weights <path/to/checkpoint.pth> \
    --output_dir <output_directory> \
    --test_src ge_MP2RAGE_UNIT1_raw \
    --test_tar be_seqd_raw
```

## Experiments

### Healthy-control experiment

The initial experiment used:

- FSL-preprocessed healthy-control data for training and validation;
- Bern MPRAGE SeqC and Geneva MPRAGE as the training domains;
- non-FSL healthy-control scans for inference.

The non-FSL scans were normalized, transformed, and center-cropped to `192 × 192 × 64` before inference.

### Patient-data experiment

The second experiment used:

- Geneva patient MP2RAGE UNIT1 as the source training domain;
- Bern patient MPRAGE SeqD as the target training domain;
- FSL-preprocessed patient scans for training and validation;
- Geneva healthy-control MP2RAGE UNIT1 and Bern healthy-control MPRAGE SeqD as external inference datasets.
        
The external inference scans were normalized, transformed, and center-cropped to `192 × 192 × 64` before inference.

## Important files

| File | Purpose |
|---|---|
| `fsl_anat_pipeline_with_flirt.sh` | FSL preprocessing |
| `create_data_splits.py` | Healthy-control dataset splitting and conversion to np arrays |
| `create_train_val_split_for_patients.py` | Patient training and validation preparation and conversion to np arrays |
| `create_test_split_for_patients.py` | External inference-data preparation and conversion to np arrays |
| `data/MRIdata.py` | Dataset classes and data paths |
| `train_HCLD.py` | Model training |
| `infer_HCLD_DDIM_trained_weights.py` | Inference using trained weights |
| `slurm/` | Ubelix Slurm batch scripts |
| `requirements.txt` | Python dependencies |

## Data and model weights

The following files are excluded from Git:

- NIfTI files;
- NumPy arrays;
- patient data;
- dataset archives;
- trained model checkpoints;
- pretrained weights;
- training and inference outputs;
- TensorBoard runs;
- Slurm log files;
- local Python environments.

## Original implementation

This repository is based on the original HCLD implementation:

- Original repository: https://github.com/MW1798/HCLD
- Original authors: Wang et al.
- Original paper: *Harmonization with flow-based causal latent diffusion*

Please cite the original work when using this implementation.