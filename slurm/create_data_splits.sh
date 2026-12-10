#!/bin/bash
#SBATCH --job-name=create_data_splits_not_fsl_anat_processed
#SBATCH --time=01:00:00
#SBATCH --mem=16G
#SBATCH --account=gratis
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --output=/storage/homefs/mn20c068/insel/HCLD/data/Data_as_np_array/Not_fsl_anat_processed/%x_%j.out
#SBATCH --error=/storage/homefs/mn20c068/insel/HCLD/data/Data_as_np_array/Not_fsl_anat_processed/%x_%j.err
#SBATCH --mail-user=marc.nanzer@students.unibe.ch
#SBATCH --mail-type=begin,end

# activate env
module load Anaconda3
eval "$(conda shell.bash hook)"
conda activate hcld
export PYTHONNOUSERSITE=1

cd /storage/homefs/mn20c068/insel/HCLD

python create_data_splits.py \
  --FSL_anat_processed 0