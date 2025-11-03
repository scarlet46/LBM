#!/bin/bash

# 运行Python脚本 with 参数
CUDA_VISIBLE_DEVICES=1 /home/cliang02/work/bin/cre-python Perturbation-cell_inSilico_perturb-eval.py \
    --load_model "/home/zqliu02/code/share/save/scGPT_GO_adamson" \
    --eval_batch_size 64 \
    --use_fast_transformer true \
    --adata_file "/home/yzhao02/project/UCE/result/in_silico_perturbation/geneNameSet/modify_expr/GSE100344_sub5000_raw.modified.h5ad" \
    --data_name "gse100344" \
    --n_hvg 5000 \
    --raw_data true \
    --scale_num    100 1000 10000 \
    --gene_list   '[["SAMD11","HES4","ISG15"],["SAMD11","HES4"]]' \
    --cell_class_label 'orig.ident'\
    --cell_class "D0"

    # --gene_name None 
    # --n_bins 51
    # --gene_list   '[["SAMD11","HES4","ISG15"],["SAMD11","HES4"]]'       Selected gene used to change the expression scale
    # --scale_num    100 1000 10000     Number used to scale up or down the expression of selected genes
    # --cell_class_label 'orig.ident' 
    # --cell_class "D0"

#   load model /home/zqliu02/code/share/save/scGPT_GO_adamson_cls   or  "/home/zqliu02/code/share/save/scGPT_GO_adamson"  or  /home/zqliu02/code/share/save/scGPT_human



