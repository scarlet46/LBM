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

    
# Define __main__ function.
if __name__ == "__main__":

    # Parse arguments.
    parser = argparse.ArgumentParser(description = "Collect gene expression from single cell dataset and store it into a pickle object.")
    parser.add_argument("--output_dir", default = "save/all", type = str)
    parser.add_argument("--save_dir", default = "save", type = str)
    args = parser.parse_args()
    output_dir = args.output_dir
    # Collect gene expression from single cell dataset.
    geneExpr_dict = {}
    geneExpr_list_dict = {} # 用于存储所有要拼接的数组

    for file_num in tqdm(range(1, 874)):
        with open(os.path.join(output_dir, f"geneExpr_singleCellData_pretrain_{str(file_num)}.pickle"), 'rb') as file:
            data = pickle.load(file)
        for each_gene, (count, arr) in data.items():
            if each_gene not in geneExpr_dict:
                geneExpr_dict[each_gene] = [0, []] # 初始化一个空列表用于存储数组
                geneExpr_list_dict[each_gene] = []
            geneExpr_dict[each_gene][0] += count
            geneExpr_list_dict[each_gene].append(arr) # 将数组添加到列表中

    # 一次性进行数组拼接
    for each_gene, arrays in geneExpr_list_dict.items():
        geneExpr_dict[each_gene][1] = np.concatenate(arrays)

    with open(os.path.join(args.save_dir, f"geneExpr_singleCellData_pretrain.pickle"), "wb") as output_file:
        pickle.dump(geneExpr_dict, output_file,protocol=pickle.HIGHEST_PROTOCOL) 
