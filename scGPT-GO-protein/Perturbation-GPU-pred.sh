#!/bin/bash
#$ -N Perturbation-GPU-pred-newpertencoder
#$ -cwd
#$ -l ngpus=1
#$ -pe a100 1
#$ -q a100
#$ -l hostname=comput172
source /home/cudasoft/bin/startcuda.sh
CUDA_VISIBLE_DEVICES=1 /home/cliang02/work/bin/cre-python /home/zqliu02/code/scGPT-GO-protein_embedding/Perturbation-GPU-pred.py
source /home/cudasoft/bin/end_cuda.sh
