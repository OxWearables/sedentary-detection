#!/bin/bash

#SBATCH --job-name=clean
#SBATCH -p short
#SBATCH --output=sedentary_detection/logs/logs_merge/%A_%a.out
#SBATCH --error=sedentary_detection/logs/logs_merge/%A_%a.err
#SBATCH --array=0-760:1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=10G
#SBATCH --requeue

module purge
module load Anaconda3/2022.05
eval "$(conda shell.bash hook)"
conda deactivate
conda activate actinet

file_list=($(cat sedentary_detection/file_list.txt))
file=${file_list[$SLURM_ARRAY_TASK_ID]}
name=$(basename "$file" .cwa)

echo "$(date): starting SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}"
echo "Processing filename: ${name}"

python sedentary_detection/scripts/merge_ts.py -n $name -d "sedentary_detection/data/prepared/"