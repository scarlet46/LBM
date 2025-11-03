import scanpy as sc
from tqdm import tqdm
import scipy.sparse as sp
from scipy.sparse import csr_matrix
import numpy as np
import scipy.stats as stats
import re
import json
import pickle
import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Single cell perturbation data preprocessing.')
    parser.add_argument('--adata_file', default='/home/lushi02/project/sl_data/scgpt/Adamson.h5ad', type=str, help='adata file')
    parser.add_argument('--save', default='/home/zqliu02/code/scGPT-GPT2Block-GO/data/adamsonsldata/perturb_processed.h5ad', type=str, help='save file dir')
    args = parser.parse_args()
    adata = sc.read_h5ad(args.adata_file)


    adata.var['gene_name'] = adata.var_names
    adata.obs['cell_type'] = 'K562'
    my_dict = adata.obs
    my_dict1 = adata.var
    print(adata)
    print(adata.var['gene_name'])
    print(adata.obs['cell_type'])
    # 遍历每个基因名称并拆分
    split_gene_names = []
    for gene_name in adata.obs['condition']:
        # 使用 '+' 符号拆分基因名称
        parts = gene_name.split('+')
        
        # 去掉 'ctrl' 并添加到新列表中
        clean_parts = [part for part in parts if part != 'ctrl']
        
        # 将拆分后的部分添加到新列表
        split_gene_names.extend(clean_parts)

    missing_genes = [gene for gene in split_gene_names if gene not in adata.var_names]
    missing_genes = list(set(missing_genes))
    print("缺失的基因名:", set(missing_genes))
    pert_miss_gene_names = []
    for gene_name in adata.obs['condition']:
        # 使用 '+' 符号拆分基因名称
        parts = gene_name.split('+')
        
        # 去掉 'ctrl' 并添加到新列表中
        if parts==['ctrl']:
            continue
        if parts[0] in missing_genes or parts[1] in missing_genes:
            pert_miss_gene_names.append(gene_name)
    adata = adata[~adata.obs['condition'].isin(list(set(pert_miss_gene_names)))]

    # sc.pp.highly_variable_genes(adata, n_top_genes=5000)

    split_gene_names.extend(list(adata.var_names[adata.var['vst.variable']]))
    split_gene_names = list(set(split_gene_names))
    split_gene_names = [gene_name for gene_name in split_gene_names if gene_name not in pert_miss_gene_names]
    print(len(split_gene_names))
    print(adata.var['vst.variable'])
    print(adata.obs['condition'])
    # 创建一个空列表来存储拆分后的基因名称
    var_names = split_gene_names
    missing_genes = [gene_name for gene_name in split_gene_names if gene_name not in var_names]

    # 打印不存在于 AnnData 中的基因名称
    print("不存在于 AnnData 中的基因名称:", missing_genes)

    # 打印缺失的基因名

    # 选择高可变基因
    bool_index = np.isin(adata.var_names, split_gene_names)
    adata = adata[:,bool_index]
    print(adata)
    adata.write(args.save)
    print(adata)
