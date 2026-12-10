#!/bin/bash
#SBATCH --job-name=inference_run_2_patients
#SBATCH --time=01:00:00
#SBATCH --mem=16G
#SBATCH --account=gratis
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --output=/storage/homefs/mn20c068/insel/HCLD/outputs/two_patients/%x_%j.out
#SBATCH --error=/storage/homefs/mn20c068/insel/HCLD/outputs/two_patients/%x_%j.err
#SBATCH --mail-user=marc.nanzer@students.unibe.ch
#SBATCH --mail-type=begin,end

# activate env
module load Anaconda3
eval "$(conda shell.bash hook)"
conda activate hcld
export PYTHONNOUSERSITE=1

cd /storage/homefs/mn20c068/insel/HCLD

python infer_HCLD_DDIM.py