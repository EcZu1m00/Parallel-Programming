#!/bin/bash
#SBATCH --job-name=matrix_mpi
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --time=08:00:00
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

# Load Intel compiler and MPI
module load intel/icc18
module load intel/mpi5

export I_MPI_HYDRA_BOOTSTRAP=slurm
export OMP_NUM_THREADS=1

echo "Compiler:"
which icpc
icpc --version

echo "MPI compiler:"
which mpiicpc

echo "MPI launcher:"
which mpirun

# Compile MPI program
echo "Compiling..."

mpiicpc -O2 -std=c++17 -Wall -Wextra \
    MatrixMultiplicationMPI.cpp -o matrix_mpi

echo "Compilation completed."

# Run experiments
echo "Starting experiments..."

bash run_experiments.sh

echo "Experiments completed."
echo "Finish: $(date)"
