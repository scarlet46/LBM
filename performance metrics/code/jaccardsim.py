import scanpy as sc
from tqdm import tqdm
import scipy.sparse as sp
import numpy as np
import scipy.stats as stats
import re
import json
import pickle
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_squared_error as mse
import pandas as pd
import argparse
import warnings
warnings.filterwarnings("ignore")

def rank_genes_groups_by_cov(
    adata,
    groupby,
    control_group,
    covariate,
    pool_doses=False,
    n_genes=5012,
    rankby_abs=True,
    key_added='rank_genes_groups_cov',
    return_dict=False,
):

    gene_dict = {}
    cov_categories = adata.obs[covariate].unique()
    for cov_cat in cov_categories:
        #name of the control group in the groupby obs column
        control_group_cov = '_'.join([cov_cat, control_group])

        #subset adata to cells belonging to a covariate category
        adata_cov = adata[adata.obs[covariate]==cov_cat]

        #compute DEGs
        sc.tl.rank_genes_groups(
            adata_cov,
            groupby=groupby,
            reference=control_group_cov,
            rankby_abs=rankby_abs,
            n_genes=n_genes,
            use_raw=False,
            method="t-test_overestim_var"
        )

        #add entries to dictionary of gene sets
        de_genes = pd.DataFrame(adata_cov.uns['rank_genes_groups']['names'])
        for group in de_genes:
            gene_dict[group] = de_genes[group].tolist()

    adata.uns[key_added] = gene_dict

    if return_dict:
        return gene_dict
def get_DE_genes(adata, skip_calc_de=False):
    adata.obs.loc[:, 'dose_val'] = adata.obs.condition.apply(lambda x: '1+1' if len(x.split('+')) == 2 else '1')
    adata.obs.loc[:, 'control'] = adata.obs.condition.apply(lambda x: 0 if len(x.split('+')) == 2 else 1)
    adata.obs.loc[:, 'condition_name'] =  adata.obs.apply(lambda x: '_'.join([x.cell_type, x.condition, x.dose_val]), axis = 1) 
    
    adata.obs = adata.obs.astype('category')
    if not skip_calc_de:
        print("getDE")
        rank_genes_groups_by_cov(adata, 
                         groupby='condition_name', 
                         covariate='cell_type', 
                         control_group='ctrl_1', 
                         n_genes=len(adata.var),
                         key_added = 'rank_genes_groups_cov_all')
    return adata


def jaccard_index(array1, array2):
    # 将数组转换为集合
    set1 = set(array1)
    set2 = set(array2)

    # 计算交集
    intersection = set1.intersection(set2)

    # 计算并集
    union = set1.union(set2)

    # 计算交并比
    jaccard_index = len(intersection) / len(union)

    return jaccard_index




if __name__ == "__main__":


    # settings for data prcocessing
    parser = argparse.ArgumentParser(description='json to h5ad.')
    parser.add_argument('--predadata_file', default='/home/zqliu02/code/scGPT-GPT2Block-GO/save/dev_perturb_adamsonnewhv-Nov27-13-38-GPT2-newGO/h5ad/scGPTpred.h5ad', type=str, help='Path to predadata file')
    parser.add_argument('--truthadata_file', default='/home/zqliu02/code/scGPT-GPT2Block-GO/data/adamsonnewhv/perturb_processednew.h5ad', type=str, help='Path to truthadata file')
    args = parser.parse_args()

    predadata = sc.read_h5ad(args.predadata_file)
    truthadata = sc.read_h5ad(args.truthadata_file)

    ctrldata =truthadata[truthadata.obs["condition"]=="ctrl"].X.toarray() # type: ignore

    # 合并数据矩阵
    combined_data = np.vstack([predadata.X, ctrldata]) # type: ignore
    new_obs =  pd.DataFrame({})
    new_obs['cell_type'] = truthadata[truthadata.obs["condition"]=="ctrl"].obs["cell_type"] # type: ignore
    new_obs['condition'] = "ctrl"
    # 合并观测元数据
    combined_obs = pd.concat([predadata.obs, new_obs])

    # 创建新的 AnnData 对象
    new_adata = sc.AnnData(combined_data, obs=combined_obs)
    print("loadend")
    new_adata.var.index = truthadata.var.index
    new_adata = get_DE_genes(new_adata)
    print(new_adata.uns['rank_genes_groups_cov_all'])
    retults20 = []
    retults100 = []
    retults200 = []
    for key in  new_adata.uns['rank_genes_groups_cov_all'].keys():

        jaccard20 = jaccard_index(truthadata.uns['rank_genes_groups_cov_all'][key][:20],new_adata.uns['rank_genes_groups_cov_all'][key][:20])
        jaccard100 = jaccard_index(truthadata.uns['rank_genes_groups_cov_all'][key][:100],new_adata.uns['rank_genes_groups_cov_all'][key][:100])
        jaccard200 = jaccard_index(truthadata.uns['rank_genes_groups_cov_all'][key][:200],new_adata.uns['rank_genes_groups_cov_all'][key][:200])
        
        retults20.append(jaccard20)
        retults100.append(jaccard100)
        retults200.append(jaccard200)

    print("jaccard top 20", sum(retults20) / len(retults20))
    print("jaccard top 100", sum(retults100) / len(retults100))
    print("jaccard top 200", sum(retults200) / len(retults200))

        