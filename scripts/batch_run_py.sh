#!/bin/bash

#SBATCH --job-name=python_sedentary
#SBATCH -p short
#SBATCH --output=sedentary_detection/logs/logs_py/%A_%a.out
#SBATCH --error=sedentary_detection/logs/logs_py/%A_%a.err
#SBATCH --array=0-760:1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=10G
#SBATCH --requeue

module purge
module load Anaconda3/2022.05
eval "$(conda shell.bash hook)"
conda deactivate

file_list=($(cat sedentary_detection/file_list.txt))
file=${file_list[$SLURM_ARRAY_TASK_ID]}

name=$(basename "$file" .cwa)

echo "$(date): starting SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}"
echo "Processing file: ${file}"
echo "Base name: ${name}"

# ---- ACCELEROMETER PROCESSING ----
conda activate accelerometer
accProcess "${file}" --timeZone "UTC" --outputFolder "sedentary_detection/data/model_outputs/accelerometer"

if [[ -f "sedentary_detection/data/model_outputs/accelerometer/${name}/${name}-timeSeries.csv.gz" ]]; then
    install -D --mode=644 "sedentary_detection/data/model_outputs/accelerometer/${name}/${name}-timeSeries.csv.gz" \
       "sedentary_detection/data/model_outputs/time_series/accelerometer/${name}.csv.gz"
else
    echo "WARNING: accelerometer output missing for ${name}"
fi

# ---- ACTINET PROCESSING ----
conda activate actinet
actinet "${file}" -o "sedentary_detection/data/model_outputs/actinet" --require-sleep-above "1H"

if [[ -f "sedentary_detection/data/model_outputs/actinet/${name}/${name}-timeSeries.csv.gz" ]]; then
    install -D --mode=644 "sedentary_detection/data/model_outputs/actinet/${name}/${name}-timeSeries.csv.gz" \
       "sedentary_detection/data/model_outputs/time_series/actinet/${name}.csv.gz"
else
    echo "WARNING: actinet output missing for ${name}"
fi

echo "$(date): finished processing ${file}"
