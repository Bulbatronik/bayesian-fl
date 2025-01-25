#!/bin/bash

# Exit immediately if a command exits with a non-zero status
set -e

# Define the Python environment
CONDA_ENV="bayes_fl" # Replace with your conda environment name

# Activate the conda environment
echo "Activating conda environment: $CONDA_ENV"
source /root/miniconda3/etc/profile.d/conda.sh
conda activate "$CONDA_ENV"
# Sheck what is the current environment
conda info --envs

# Set the CUDA device for TensorFlow
#export CUDA_VISIBLE_DEVICES=1

# Define the script to execute and the arguments
SCRIPT="main.py" # Replace with the filename if different
LR=0.0001
ITERATIONS=800
NUM_CLIENTS=10
BURN_IN=700
NUM_EXAMPLES=50
SIGMA=1
RUN=0
BATCH_SIZE=100

# Run the Python script
echo "Running Python script: $SCRIPT"
python "$SCRIPT" \
  -lr $LR \
  -iterations $ITERATIONS \
  -num_clients $NUM_CLIENTS \
  -burn_in $BURN_IN \
  -num_examples $NUM_EXAMPLES \
  -sigma $SIGMA \
  -run $RUN \
  -batch_size $BATCH_SIZE

echo "Script execution completed."
