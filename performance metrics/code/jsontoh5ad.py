import scanpy as sc
from tqdm import tqdm
import scipy.sparse as sp
import numpy as np
import scipy.stats as stats
import re
import json
import pickle
import numpy as np
import scanpy as sc
import anndata as ad
from scipy import sparse
from typing import Optional
import scanpy as sc
from tqdm import tqdm
import scipy.sparse as sp
from scipy.sparse import csr_matrix
import numpy as np
import scipy.stats as stats
import re
import os
import json
import pandas as pd
from anndata import concat
import pandas as pd
import torch
import pickle
import numpy as np
import argparse
def jsontoctrlh5ad(gene1):


    with open(f"{args.savedir}/{gene1}real.json", "r") as json_file:
        gene1pred = json.load(json_file)
    if  gene1.split("+")[0]=="ctrl":
        pert = gene1.split("+")[1]
        gene1pred = np.array(gene1pred[pert])
    elif  gene1.split("+")[1]=="ctrl":
        pert = gene1.split("+")[0]
        gene1pred = np.array(gene1pred[pert])
    else:
        pert = gene1.split("+")
        gene1pred = np.array(gene1pred["_".join(pert)])
    #GPT2
    if gene_number<gene1pred.shape[1]:
        gene1pred = gene1pred[:,1:-1]
    

    return gene1pred 
def jsontopredh5ad(gene1):


    with open(f"{args.savedir}/{gene1}.json", "r") as json_file:
        gene1pred = json.load(json_file)
    if  gene1.split("+")[0]=="ctrl":
        pert = gene1.split("+")[1]
        gene1pred = np.array(gene1pred[pert])
    elif  gene1.split("+")[1]=="ctrl":
        pert = gene1.split("+")[0]
        gene1pred = np.array(gene1pred[pert])
    else:
        pert = gene1.split("+")
        gene1pred = np.array(gene1pred["_".join(pert)])
    if gene_number<gene1pred.shape[1]:
        gene1pred = gene1pred[:,1:-1]
    
    return gene1pred 


if __name__ == "__main__":


    # settings for data prcocessing
    parser = argparse.ArgumentParser(description='json to h5ad.')
    parser.add_argument('--adata_file', default='/home/zqliu02/code/scGPT-GPT2Block-GO/data/adamsonnewhv/perturb_processednew.h5ad', type=str, help='Path to adata file')
    parser.add_argument('--savedir', default='/home/zqliu02/code/scGPT-GPT2Block-GO/save/dev_perturb_adamsonnewhv-Nov27-13-38-GPT2-newGO', type=str, help='Path to adata file')
    parser.add_argument('--test_pertlist', nargs='+', default=['EIF2B4+ctrl','YIPF5+ctrl','AMIGO3+ctrl','IARS2+ctrl','GNPNAT1+ctrl','SLC39A7+ctrl','DERL2+ctrl','TELO2+ctrl','FARSB+ctrl','MANF+ctrl','MARS+ctrl','SARS+ctrl','DDOST+ctrl','CHERP+ctrl','DHDDS+ctrl','COPZ1+ctrl','TMED2+ctrl','PSMA1+ctrl'], help='test pertlist')
    parser.add_argument('--train_pertlist', nargs='+', default=['ctrl','OST4+ctrl','SEC61A1+ctrl','SRPR+ctrl','SLMO2+ctrl','DAD1+ctrl','DARS+ctrl','ASCC3+ctrl','DNAJC19+ctrl','UFM1+ctrl','QARS+ctrl','UFL1+ctrl','DDRGK1+ctrl','LGALS4+ctrl','SAMM50+ctrl','SEC61B+ctrl','MRGBP+ctrl','SEL1L+ctrl','P4HB+ctrl','PDIA6+ctrl','KCTD16+ctrl','ATP5B+ctrl','CARS+ctrl','PSMD4+ctrl','HSPA9+ctrl','SYVN1+ctrl','HYOU1+ctrl','MTHFD1+ctrl','TMEM167A+ctrl','TTI2+ctrl','NEDD8+ctrl','TARS+ctrl','SEC63+ctrl','MRPL39+ctrl','HSD17B12+ctrl','TTI1+ctrl','XRN1+ctrl','SRP72+ctrl','SCYL1+ctrl','SRP68+ctrl','EIF2S1+ctrl','TIMM44+ctrl','PTDSS1+ctrl','SLC35B1+ctrl','SEC61G+ctrl','SRPRB+ctrl','TMED10+ctrl','AARS+ctrl','SPCS3+ctrl'], help='train pertlist')
    parser.add_argument('--cell_type', default="K562", type=str, help='cell type')
    args = parser.parse_args()

    adata_truth = sc.read_h5ad(args.adata_file)

    gene_number = adata_truth.shape[1]
    cell_type= args.cell_type

    adata = ad.AnnData()
    adatactrl = ad.AnnData()
    adata_list = []  # 用于存储每个Anndata对象
    ctrl_adata_list = []
    combined_list = args.test_pertlist
    for condition in tqdm(combined_list, desc="Processing conditions"):
        pred = jsontopredh5ad(condition)
        ctrl = jsontoctrlh5ad(condition)

        # 创建新观察列
        new_column = [condition] * len(pred)
        ctrl_column = [condition+"(ctrl)"] * len(ctrl)

        # 创建新数据
        new_data = np.array(pred)
        ctrl_data = np.array(ctrl)

        # 创建包含新观察列的 DataFrame
        new_obs = pd.DataFrame({'condition': new_column})
        new_obs['cell_type'] = cell_type
        ctrl_obs = pd.DataFrame({'ctrl_condition': ctrl_column})

        # 创建一个包含新数据和新观察列的 Anndata 对象
        new_adata = ad.AnnData(X=new_data, obs=new_obs)
        ctrl_adata = ad.AnnData(X=ctrl_data, obs=ctrl_obs)

        adata_list.append(new_adata)  # 将每个Anndata对象添加到列表
        ctrl_adata_list.append(ctrl_adata)
    # 使用anndata.concat连接所有Anndata对象
    adata = concat(adata_list, join="outer", axis=0)
    adatactrl = concat(ctrl_adata_list, join="outer", axis=0)

        # 将Anndata对象保存为H5AD文件

    adata.var['gene_name']=list(adata_truth.var['gene_name'])
    adata.var['gene_name'] = adata.var['gene_name'].astype(str)

    adatactrl.var['gene_name']=list(adata_truth.var['gene_name'])
    adatactrl.var['gene_name'] = adata.var['gene_name'].astype(str)

    os.makedirs(args.savedir+'/h5ad', exist_ok=True)
    adata.write_h5ad(args.savedir+'/h5ad/scGPTpred.h5ad') # type: ignore
    adatactrl.write_h5ad(args.savedir+'/h5ad/scGPTpredctrl.h5ad') # type: ignore

    adatatrainpert = adata_truth[adata_truth.obs.condition.isin(args.train_pertlist)] # type: ignore
    adatatestpert = adata_truth[adata_truth.obs.condition.isin(args.test_pertlist)] # type: ignore
    adatactrl =  adata_truth[adata_truth.obs.condition=="ctrl"] # type: ignore

    adatatrainpert.write(args.savedir+'/h5ad/traintruth.h5ad') # type: ignore
    adatatestpert.write(args.savedir+'/h5ad/testtruth.h5ad') # type: ignore
    adatactrl.write(args.savedir+'/h5ad/ctrl.h5ad') # type: ignore





