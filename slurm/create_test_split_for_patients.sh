#!/bin/bash
#SBATCH --job-name=create_test_split_for_patients
#SBATCH --time=00:30:00
#SBATCH --mem=4G
#SBATCH --account=gratis
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --output=/storage/homefs/mn20c068/insel/HCLD/data/Data_as_np_array/Patients/%x_%j.out
#SBATCH --error=/storage/homefs/mn20c068/insel/HCLD/data/Data_as_np_array/Patients/%x_%j.err
#SBATCH --mail-user=marc.nanzer@students.unibe.ch
#SBATCH --mail-type=begin,end

# activate env
module load Anaconda3
eval "$(conda shell.bash hook)"
conda activate hcld
export PYTHONNOUSERSITE=1

cd /storage/homefs/mn20c068/insel/HCLD

python create_test_split_for_patients.py