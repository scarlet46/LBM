#!/bin/bash
#$ -N Perturbation-GPU-pred-adamson-stdmean
#$ -cwd
#$ -l ngpus=1
#$ -pe a100 1
#$ -q a100
#$ -l hostname=comput171
source /home/cudasoft/bin/startcuda.sh
CUDA_VISIBLE_DEVICES=1 /home/cliang02/work/bin/cre-python /home/zqliu02/code/scGPT-trainmean-testall/Perturbation-GPU-pred-siamese.py
source /home/cudasoft/bin/end_cuda.sh
