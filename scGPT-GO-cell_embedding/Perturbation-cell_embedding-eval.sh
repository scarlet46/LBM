#!/bin/bash

# 运行Python脚本 with 参数
CUDA_VISIBLE_DEVICES=1 /home/cliang02/work/bin/cre-python Perturbation-cell_embedding-eval.py \
    --load_model "/home/zqliu02/code/share/save/scGPT_GO_adamson" \
    --eval_batch_size 64 \
    --use_fast_transformer true \
    --adata_file "/home/zqliu02/code/scGPT-GO-cell_embedding/data/gse100344/GSE100344_raw.h5ad" \
    --data_name "gse100344" \
    --n_hvg 5000 \
    --raw_data true 
    # --gene_name None 
    # --n_bins 51

#   load model /home/zqliu02/code/share/save/scGPT_GO_adamson_cls   or  "/home/zqliu02/code/share/save/scGPT_GO_adamson"  or  /home/zqliu02/code/share/save/scGPT_human



