#!/bin/bash

#SBATCH --job-name=clean
#SBATCH -p short
#SBATCH --output=sedentary_detection/logs/logs_clean/%A_%a.out
#SBATCH --error=sedentary_detection/logs/logs_clean/%A_%a.err
#SBATCH --array=0-760:1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=5G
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

python "sedentary_detection/scripts/clean_ts.py" "sedentary_detection/data/model_outputs/time_series/actinet/${name}.csv.gz" -o "sedentary_detection/data/prepared/actinet" -m actinet

python "sedentary_detection/scripts/clean_ts.py" "sedentary_detection/data/model_outputs/time_series/accelerometer/${name}.csv.gz" -o "sedentary_detection/data/prepared/accelerometer" -m accelerometer

python "sedentary_detection/scripts/clean_ts.py" "sedentary_detection/data/model_outputs/time_series/trost/${name}.csv" -o "sedentary_detection/data/prepared/trost" -m trost

python "sedentary_detection/scripts/clean_ts.py" "sedentary_detection/data/model_outputs/time_series/bakrania/${name}.csv" -o "sedentary_detection/data/prepared/bakrania" -m ggir

python "sedentary_detection/scripts/clean_ts.py" "sedentary_detection/data/model_outputs/time_series/ggir_default/${name}.csv" -o "sedentary_detection/data/prepared/ggir_default" -m ggir

python "sedentary_detection/scripts/clean_ts.py" "sedentary_detection/data/model_outputs/time_series/fraysse/${name}.csv" -o "sedentary_detection/data/prepared/fraysse" -m ggir

python "sedentary_detection/scripts/clean_ts.py" "sedentary_detection/data/raw/thigh/${name}.csv.gz" -o "sedentary_detection/data/prepared/palbatch" -m palbatch
