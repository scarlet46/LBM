# Function: calculate metrics for ordering gene before pretraining.

import argparse
import os
import pickle
import pandas as pd
import numpy as np
from scipy.stats import entropy

# Define functions.
def calculate_metrics(geneExpr_dict, geneMetric_dict):
    '''Calculate metrics for ordering gene before pretraining.'''

    for each_gene in geneExpr_dict.keys():
        geneExpr_list = np.concatenate([np.zeros(geneExpr_dict[each_gene][0]), geneExpr_dict[each_gene][1]])

        if np.sum(geneExpr_list) != 0:
            nonZero_median = np.median(geneExpr_dict[each_gene][1])
            mean = np.mean(geneExpr_list)
            std = np.std(geneExpr_list)
            
            exprProb = geneExpr_list / np.sum(geneExpr_list)
            entropyVal = entropy(exprProb)
    
            geneMetric_dict[each_gene] = [nonZero_median, mean, std, entropyVal]

# Define __main__ function.
if __name__ == "__main__":

    # Parse arguments.
    parser = argparse.ArgumentParser(description = "Calculate metrics for ordering gene before pretraining.")
    parser.add_argument("--input_pickle", default = "/home/zqliu02/code/chatGLM/save/geneExpr_singleCellData_pretrain.pickle", type = str)
    parser.add_argument("--output_dir", default = "/home/zqliu02/code/chatGLM/save", type = str)

    args = parser.parse_args()
    input_pickle = args.input_pickle
    output_dir = args.output_dir
    print("open pkl")
    # Load collected expression profile of single cell datasets. 
    with open(input_pickle, "rb") as input_file:
        geneExpr_dict = pickle.load(input_file)
    print("open pkl end")
    # Calculate metrics for ordering gene before pretraining.
    print(calculate_metrics.__doc__)

    geneMetric_dict = {}
    calculate_metrics(geneExpr_dict, geneMetric_dict)

    # Output metrics.
    geneMetric_df = pd.DataFrame.from_dict(geneMetric_dict, orient = "index")
    geneMetric_df.columns = ["nonZero_median", "mean", "std", "entropyVal"]
    
    geneMetric_df.to_csv(os.path.join(output_dir, "geneMetric_for_ordering.tsv"), index = True, header = True, sep = "\t")
    df = pd.read_csv(os.path.join(output_dir, "geneMetric_for_ordering.tsv"), sep='\t')

    gene_median_value = {}
    gene_mean_value = {}
    gene_std_value = {}
    gene_entropy_value = {}

    for index, row in df.iterrows():
        gene_median_value[row['Unnamed: 0']] = row['nonZero_median']
        gene_mean_value[row['Unnamed: 0']] = row['mean']
        gene_std_value[row['Unnamed: 0']] = row['std']
        gene_entropy_value[row['Unnamed: 0']] = row['entropyVal']
    
    with open(os.path.join(output_dir, "gene_median_value.pkl"), "wb") as output_file:
        pickle.dump(gene_median_value, output_file,protocol=pickle.HIGHEST_PROTOCOL)
    with open(os.path.join(output_dir, "gene_mean_value.pkl"), "wb") as output_file:
        pickle.dump(gene_mean_value, output_file,protocol=pickle.HIGHEST_PROTOCOL)
    with open(os.path.join(output_dir, "gene_std_value.pkl"), "wb") as output_file:
        pickle.dump(gene_std_value, output_file,protocol=pickle.HIGHEST_PROTOCOL)
    with open(os.path.join(output_dir, "gene_entropy_value.pkl"), "wb") as output_file:
        pickle.dump(gene_entropy_value, output_file,protocol=pickle.HIGHEST_PROTOCOL)
