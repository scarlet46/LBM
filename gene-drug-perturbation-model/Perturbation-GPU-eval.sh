#!/bin/bash

# 运行Python脚本 with 参数
CUDA_VISIBLE_DEVICES=1 /home/cliang02/work/bin/cre-python Perturbation-GPU-eval.py \
    --load_model "save/dev_perturb_kaggle_data_4celltype-Jan22-23-34-best-model" \
    --eval_batch_size 64 \
    --use_fast_transformer true \
    --adata_file "/home/zqliu02/code/gene-drug-perturbation-model/data/kaggle_data_4celltype/perturb_processed.h5ad" \
    --data_name "kaggle_data_4celltype" \
    --model_type "drug"
  



