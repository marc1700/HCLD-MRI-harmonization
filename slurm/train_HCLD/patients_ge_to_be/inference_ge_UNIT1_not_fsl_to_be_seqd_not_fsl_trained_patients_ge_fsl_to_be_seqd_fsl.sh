#!/bin/bash
#SBATCH --job-name=inference_ge_UNIT1_not_fsl_to_be_seqd_not_fsl_trained_patients_ge_fsl_to_be_seqd_fsl
#SBATCH --time=01:00:00
#SBATCH --mem=16G
#SBATCH --account=gratis
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --output=/storage/homefs/mn20c068/insel/HCLD/outputs/train_HCLD/patients_ge_to_be/inference_ge_UNIT1_not_fsl_to_be_seqd_not_fsl_trained_patients_ge_fsl_to_be_seqd_fsl/%x_%j.out
#SBATCH --error=/storage/homefs/mn20c068/insel/HCLD/outputs/train_HCLD/patients_ge_to_be/inference_ge_UNIT1_not_fsl_to_be_seqd_not_fsl_trained_patients_ge_fsl_to_be_seqd_fsl/%x_%j.err
#SBATCH --mail-user=marc.nanzer@students.unibe.ch
#SBATCH --mail-type=begin,end

# activate env
module load Anaconda3
eval "$(conda shell.bash hook)"
conda activate hcld
export PYTHONNOUSERSITE=1

cd /storage/homefs/mn20c068/insel/HCLD

python infer_HCLD_DDIM_trained_weights.py \
  --diffusion_model_weights patients_ge_to_be/2026-12-03T14-32_patients_ge_to_be/ep_79_ckp_2026-12-04T01-08.pth \
  --output_dir patients_ge_to_be/inference_ge_UNIT1_not_fsl_to_be_seqd_not_fsl_trained_patients_ge_fsl_to_be_seqd_fsl \
  --test_src ge_MP2RAGE_UNIT1_raw \
  --test_tar be_seqd_raw