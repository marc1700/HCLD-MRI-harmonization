#!/bin/bash
#SBATCH --job-name=train_HCLD_ge_to_seqc_fsl
#SBATCH --time=16:00:00
#SBATCH --mem=16G
#SBATCH --account=gratis
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h100:1
#SBATCH --output=/storage/homefs/mn20c068/insel/HCLD/outputs/train_HCLD/ge_to_seqc_fsl/%x_%j.out
#SBATCH --error=/storage/homefs/mn20c068/insel/HCLD/outputs/train_HCLD/ge_to_seqc_fsl/%x_%j.err
#SBATCH --mail-user=marc.nanzer@students.unibe.ch
#SBATCH --mail-type=begin,end

# activate env
module load Anaconda3
eval "$(conda shell.bash hook)"
conda activate hcld
export PYTHONNOUSERSITE=1

cd /storage/homefs/mn20c068/insel/HCLD

python train_HCLD.py \
  --train_and_val_src ge_fsl \
  --train_and_val_tar be_seqc_fsl \
  --base_save_dir ge_to_seqc_fsl \
  --run_name ge_to_seqc_fsl