# Function: collect gene expression from single cell dataset and store it into a pickle object.

import argparse
import os
import pickle
import scanpy as sc
from tqdm import tqdm
import scipy
import gc
import numpy as np
# Define functions.
def collect_geneExpr(h5ad_file_path):
    '''Collect gene expression from single cell dataset.'''
    geneExpr_dict = {}
    adata = sc.read_h5ad(h5ad_file_path)
    if adata.raw is not None:
        adata = adata.raw.to_adata()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    non_zero_counts = adata.X.getnnz(axis=0)
    zero_counts = adata.X.shape[0] - non_zero_counts
    print("cells number = ",adata.X.shape[0])
    if not isinstance(adata.X, scipy.sparse.csc_matrix):
        adata.X = scipy.sparse.csc_matrix(adata.X)
    feature_names = adata.var.feature_name
    for each_gene_index, each_gene in tqdm(enumerate(feature_names), total=len(feature_names)):
        non_zero_values = adata.X[:, each_gene_index].data
        zeros_count = zero_counts[each_gene_index]
        current_data = geneExpr_dict.get(each_gene, [0, np.array([], dtype=int)])
        current_data[0] += zeros_count
        current_data[1]=np.concatenate((current_data[1], non_zero_values))
        geneExpr_dict[each_gene] = current_data
    del adata  # 删除变量引用
    gc.collect()  # 强制垃圾收集
    return geneExpr_dict
    
# Define __main__ function.
if __name__ == "__main__":

    # Parse arguments.
    parser = argparse.ArgumentParser(description = "Collect gene expression from single cell dataset and store it into a pickle object.")
    help_desc = "The input list file recording h5ad datasets, required"
    parser.add_argument("--input_h5ad_list", default ="/home/zgzheng/Project/database_download/final-merge-data/merge2/normal/all.human_normal.data_del_4_dataset.list", type = str, help = help_desc)
    help_desc = "The output directory, required"
    parser.add_argument("--output_dir", default = "save/all", type = str, help = help_desc)
    
    args = parser.parse_args()
    input_h5ad_list = args.input_h5ad_list
    output_dir = args.output_dir
    
    # Collect gene expression from single cell dataset.
    print(collect_geneExpr.__doc__)
    

    file_num = 0
    with open(input_h5ad_list) as input_file:
        for line in input_file:
            file_path = line.strip("\n")
            geneExpr_dict = collect_geneExpr(file_path)
            
            file_num += 1
            print("%i expression profile(s) have been collected." %file_num)

    # Store gene expression into a pickle object.
            with open(os.path.join(output_dir, f"geneExpr_singleCellData_pretrain_{str(file_num)}.pickle"), "wb") as output_file:
                pickle.dump(geneExpr_dict, output_file,protocol=pickle.HIGHEST_PROTOCOL) 
