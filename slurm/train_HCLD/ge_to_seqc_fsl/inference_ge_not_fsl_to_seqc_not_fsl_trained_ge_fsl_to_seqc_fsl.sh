#!/bin/bash
#SBATCH --job-name=inference_ge_not_fsl_to_seqc_not_fsl_trained_ge_fsl_to_seqc_fsl
#SBATCH --time=01:00:00
#SBATCH --mem=16G
#SBATCH --account=gratis
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --output=/storage/homefs/mn20c068/insel/HCLD/outputs/train_HCLD/ge_to_seqc_fsl/inference_ge_not_fsl_to_seqc_not_fsl_trained_ge_fsl_to_seqc_fsl/%x_%j.out
#SBATCH --error=/storage/homefs/mn20c068/insel/HCLD/outputs/train_HCLD/ge_to_seqc_fsl/inference_ge_not_fsl_to_seqc_not_fsl_trained_ge_fsl_to_seqc_fsl/%x_%j.err
#SBATCH --mail-user=marc.nanzer@students.unibe.ch
#SBATCH --mail-type=begin,end

# activate env
module load Anaconda3
eval "$(conda shell.bash hook)"
conda activate hcld
export PYTHONNOUSERSITE=1

cd /storage/homefs/mn20c068/insel/HCLD

python infer_HCLD_DDIM_trained_weights.py \
  --diffusion_model_weights ge_to_seqc_fsl/2026-11-12T15-12_ge_to_seqc_fsl/ep_79_ckp_2026-11-13T03-05.pth \
  --output_dir ge_to_seqc_fsl/inference_ge_not_fsl_to_seqc_not_fsl_trained_ge_fsl_to_seqc_fsl \
  --test_src ge_not_fsl \
  --test_tar be_seqc_not_fsl