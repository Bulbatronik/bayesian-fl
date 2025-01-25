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


# Define the script to execute and the arguments
SCRIPT="main.py" 

NUM_RUNS=3 # Number of simulation runs

TRAIN_DAY=0 # Train only with data from the first day
NUM_TEST_DAYS=3 # Evaluate on data from the each of the 3 days (separately)
USE_LAST_PRSTERIOR=False

EXPERIMENT_NAME="exp1_train_d1"

# Define the hyperparameters
LR=0.0001
ITERATIONS=800
NUM_CLIENTS=10
BURN_IN=700
NUM_EXAMPLES=50
SIGMA=1
BATCH_SIZE=100

# Run the Python script
echo "Running Python script: $SCRIPT"

# Loop over the number of runs
for ((i=0; i<$NUM_RUNS; i++)); do
  # Loop over the number of test days
  for ((j=0; j<$NUM_TEST_DAYS; j++)); do
    python "$SCRIPT" \
      -run $i \
      -train_day $TRAIN_DAY \
      -test_day $j \
      -experiment_name $EXPERIMENT_NAME \
      -use_last_posterior "$USE_LAST_POSTERIOR" \
      -num_clients $NUM_CLIENTS \
      -num_examples $NUM_EXAMPLES \
      -iterations $ITERATIONS \
      -burn_in $BURN_IN \
      -sigma $SIGMA \
      -lr $LR \
      -batch_size $BATCH_SIZE

    echo "Run $i completed for test day $j"
  done
done


echo "Script execution completed."
