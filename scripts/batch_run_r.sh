#!/bin/bash

#SBATCH --job-name=r_sedentary
#SBATCH -p short
#SBATCH --output=sedentary_detection/logs/logs_r/%A_%a.out
#SBATCH --error=sedentary_detection/logs/logs_r/%A_%a.err
#SBATCH --array=0-760:1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=5G
#SBATCH --requeue

module purge
module load R

file_list=($(cat sedentary_detection/file_list.txt))
file=${file_list[$SLURM_ARRAY_TASK_ID]}
name=$(basename "$file" .cwa)

echo "$(date): starting SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}"
echo "Processing file: ${file}"
echo "Base name: ${name}"

# ---- GGIR PROCESSING ----
Rscript sedentary_detection/scripts/run_ggir.R --file ${file} --name ${name} --outdir sedentary_detection/data/model_outputs/

# ---- ACTIMETRIC PROCESSING ----
Rscript sedentary_detection/scripts/run_actimetric.R --file ${file} --name ${name} --outdir sedentary_detection/data/model_outputs/

echo "$(date): finished processing ${file}"
