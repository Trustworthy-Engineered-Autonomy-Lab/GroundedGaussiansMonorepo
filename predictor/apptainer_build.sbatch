#!/bin/bash
#SBATCH --job-name=build_apptainer
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

export APPTAINER_TMPDIR=$TMPDIR
module load apptainer

apptainer build predictor_env.sif predictor_env.def