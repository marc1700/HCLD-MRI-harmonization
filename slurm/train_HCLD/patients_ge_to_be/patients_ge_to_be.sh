#!/bin/bash
#SBATCH --job-name=patients_ge_to_be
#SBATCH --time=16:00:00
#SBATCH --mem=16G
#SBATCH --account=gratis
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h100:1
#SBATCH --output=/storage/homefs/mn20c068/insel/HCLD/outputs/train_HCLD/patients_ge_to_be/%x_%j.out
#SBATCH --error=/storage/homefs/mn20c068/insel/HCLD/outputs/train_HCLD/patients_ge_to_be/%x_%j.err
#SBATCH --mail-user=marc.nanzer@students.unibe.ch
#SBATCH --mail-type=begin,end

# activate env
module load Anaconda3
eval "$(conda shell.bash hook)"
conda activate hcld
export PYTHONNOUSERSITE=1

cd /storage/homefs/mn20c068/insel/HCLD

python train_HCLD.py \
  --train_and_val_src patients_ge \
  --train_and_val_tar patients_be \
  --base_save_dir patients_ge_to_be \
  --run_name patients_ge_to_be