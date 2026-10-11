#!/bin/bash
#SBATCH --gpus=1
#SBATCH -p medium
#SBATCH -C "16GB&cu132"
#SBATCH --cpus-per-task=8
#SBATCH -o mnist_flow_matching_train_%j.log
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=cnj14135@ict.nitech.ac.jp

set -euo pipefail

cd /work/$USER/projects/mnist_flow_matching/
source .venv/bin/activate

poe encode
poe run