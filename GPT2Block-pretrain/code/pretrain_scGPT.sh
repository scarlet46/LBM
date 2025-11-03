#!/bin/bash
#$ -N GPT2Block-pretrain
#$ -cwd
#$ -l ngpus=1
#$ -pe a100 1
#$ -q a100
#$ -l hostname=comput171  
source /home/cudasoft/bin/startcuda.sh
CUDA_VISIBLE_DEVICES=1 /home/cliang02/work/bin/cre-python /home/zqliu02/code/GPT2Block-pretrain/code/pretrain_scGPT.py
source /home/cudasoft/bin/end_cuda.sh
