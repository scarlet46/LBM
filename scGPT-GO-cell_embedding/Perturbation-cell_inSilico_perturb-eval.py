import json
import os
import sys
import time
import pickle
from pathlib import Path
from typing import  Dict
import warnings
import scanpy as sc
import pandas as pd
import torch
import numpy as np
import matplotlib
import anndata as ad
from torch_geometric.loader import DataLoader
from gears.utils import create_cell_graph_dataset_for_prediction,get_similarity_network, GeneSimNetwork
import argparse
sys.path.insert(0, "../")
import scgpt as scg
from scgpt.preprocess import Preprocessor
from scgpt.model import TransformerGenerator
from scgpt.tokenizer.gene_tokenizer import GeneVocab
from scgpt.utils import set_seed, map_raw_id_to_vocab_id
from tqdm import tqdm
from scipy.sparse import csr_matrix
matplotlib.rcParams["savefig.transparent"] = False
warnings.filterwarnings("ignore")



def pred_perturb(
        model,
        batch_data,
        include_zero_gene="batch-wise",
        gene_ids=None,
        amp=True,
    ):
    """
    Args:
        batch_data: a dictionary of input data with keys.

    Returns:
        output Tensor of shape [N, seq_len]
    """
    model.eval()
   
    batch_size = len(batch_data.pert_flags)
    x: torch.Tensor = batch_data.x
    x= x.view(-1)
    ori_gene_values = x.view(batch_size, -1)
    
    if include_zero_gene in ["all", "batch-wise","highly_variable"]:
        if include_zero_gene == "all":
            input_gene_ids = torch.arange(n_genes, device=device, dtype=torch.long)
            
        if include_zero_gene == "batch-wise":
            input_gene_ids = (
                ori_gene_values.nonzero()[:, 1].flatten().unique().sort()[0]
            )
        
        if include_zero_gene == "highly_variable":

            input_gene_ids = torch.arange(n_genes, device=device, dtype=torch.long)
        input_values = ori_gene_values[:, input_gene_ids]
        

        
    
        pert_flags = batch_data.pert_flags
        pert_flags = torch.tensor(pert_flags).long().view(batch_size, -1)
        pert_flags = pert_flags.to(device)
        input_pert_flags = pert_flags[:, input_gene_ids]
        mapped_input_gene_ids = map_raw_id_to_vocab_id(input_gene_ids, gene_ids)
        mapped_input_gene_ids = mapped_input_gene_ids.repeat(batch_size, 1)
        if args.cell_emb_style == "cls":
            input_values = torch.cat([torch.full((input_values.size(0), 1),0).to(device),input_values],dim=1)
            input_pert_flags = torch.cat([torch.full((input_pert_flags.size(0), 1),args.pert_pad_id).to(device),input_pert_flags],dim=1)
            mapped_input_gene_ids = torch.cat([torch.full((mapped_input_gene_ids.size(0), 1),vocab["<cls>"]).to(device), mapped_input_gene_ids],dim=1)

        src_key_padding_mask = torch.zeros_like(
            input_values, dtype=torch.bool, device=device
        )

        
  
        with torch.cuda.amp.autocast(enabled=args.amp):
          
            output_dict = model(
                mapped_input_gene_ids,
                input_values,
                input_pert_flags,
                batch_data.pert_idx,
                src_key_padding_mask=src_key_padding_mask,
                CLS=False,
                CCE=False,
                MVC=False,
                ECS=False,
                do_sample=True,
            )
            #差值
            cell_embedding = output_dict["cell_embedding"]
            
   
      
    return cell_embedding,input_values

def predict(
    model: TransformerGenerator, adata
) -> Dict:
    """
    Predict the gene expression values for the given perturbations.

    Args:
        model (:class:`torch.nn.Module`): The model to use for prediction.
        pert_list (:obj:`List[str]`): The list of perturbations to predict.
        pool_size (:obj:`int`, optional): For each perturbation, use this number
            of cells in the control and predict their perturbation results. Report
            the stats of these predictions. If `None`, use all control cells.
    """
    
   
  


        
    model.eval()
    device = next(model.parameters()).device
    with torch.no_grad():
        results = {}
    
        
        cell_graphs = create_cell_graph_dataset_for_prediction(
         adata, device
        )
        
        loader = DataLoader(cell_graphs, batch_size=args.eval_batch_size, shuffle=False)
        cell_embeddings = []
        cells = []
        for batch_data in tqdm(loader):
            cell_embedding,cell= pred_perturb(
                model,batch_data , args.include_zero_gene, gene_ids=gene_ids, amp=args.amp, 
            )
            cell_embeddings.append(cell_embedding.detach().cpu())
            cells.append(cell.detach().cpu())
        cell_embeddings = torch.cat(cell_embeddings, dim=0)
        cells = torch.cat(cells, dim=0)
            #preds.append(pred_gene_values.detach().cpu().numpy())
        
        results["cell_embeddings"] = cell_embeddings.numpy()
        results["cells"] = cells.numpy()
    return results










if __name__ == "__main__":
    set_seed(42)
    # settings for data prcocessing
    parser = argparse.ArgumentParser(description='Train and evaluate the model.')
    parser.add_argument('--pad_token', default='<pad>', type=str, help='Pad token')
    parser.add_argument('--pad_value', default=0, type=int, help='for padding values')
    parser.add_argument('--pert_pad_id', default=2, type=int, help='for perturbation padding values')
    parser.add_argument('--include_zero_gene', default="all", type=str, help='include zero expr genes in training input, "all", "batch-wise", "highly_variable", or False')
    parser.add_argument('--max_seq_len', default=1536, type=int, help='train max_seq_len')
    parser.add_argument('--MLM', default=True, type=lambda x: (str(x).lower() == 'true'), help='Whether to use masked language modeling, currently it is always on')
    parser.add_argument('--CLS', default=False, type=lambda x: (str(x).lower() == 'true'), help='Celltype classification objective')
    parser.add_argument('--CCE', default=False, type=lambda x: (str(x).lower() == 'true'), help='Contrastive cell embedding objective')
    parser.add_argument('--MVC', default=False, type=lambda x: (str(x).lower() == 'true'), help='Masked value prediction for cell embedding')
    parser.add_argument('--ECS', default=False, type=lambda x: (str(x).lower() == 'true'), help='Elastic cell similarity objective')
    parser.add_argument('--cell_emb_style', default='cls', type=str, help='Cell embedding style')
    parser.add_argument('--mvc_decoder_style', default='inner product, detach', type=str, help='MVC decoder style')
    parser.add_argument('--amp', default=True, type=lambda x: (str(x).lower() == 'true'), help='Automatic mixed precision')
    parser.add_argument('--load_model', default="/home/zqliu02/code/share/save/scGPT_human", type=str, help='Model path to load')# "save/scGPT_human"
    parser.add_argument('--load_param_prefixs', nargs='+', default=None, help='Prefixes of parameters to load')
    parser.add_argument('--lr', default=1e-4, type=float, help='Learning rate')
    parser.add_argument('--batch_size', default=64, type=int, help='Batch size for training')
    parser.add_argument('--eval_batch_size', default=64, type=int, help='Batch size for evaluation')
    parser.add_argument('--n_GNN', default=1, type=int, help='Number of GNN layers')
    parser.add_argument('--embsize', default=512, type=int, help='Embedding dimension')
    parser.add_argument('--d_hid', default=512, type=int, help='Dimension of the feedforward network model in nn.TransformerEncoder')
    parser.add_argument('--nlayers', default=12, type=int, help='Number of nn.TransformerEncoderLayer in nn.TransformerEncoder')
    parser.add_argument('--nhead', default=8, type=int, help='Number of heads in nn.MultiheadAttention')
    parser.add_argument('--n_layers_cls', default=3, type=int, help='Number of layers for cell type classification')
    parser.add_argument('--dropout', default=0.2, type=float, help='Dropout probability')
    parser.add_argument('--use_fast_transformer', default=True, type=lambda x: (str(x).lower() == 'true'), help='Whether to use fast transformer')
    parser.add_argument('--explicit_zero_prob', default=False, type=lambda x: (str(x).lower() == 'true'), help='Explicit zero probability')
    parser.add_argument('--adata_file', default='/home/yzhao02/project/UCE/result/in_silico_perturbation/geneNameSet/modify_expr/GSE100344_sub5000_raw.modified.h5ad', type=str, help='Path to adata file')
    parser.add_argument('--data_name', default="gse100344", type=str, help='Name of the dataset')
    parser.add_argument('--n_hvg', default=5000, type=int, help='number of highly variable genes')
    parser.add_argument('--n_bins', default=51, type=int, help='number of bin')
    parser.add_argument('--gene_name', default=None, type=str, help='name of var gene name')
    parser.add_argument('--raw_data', default=True, type=lambda x: (str(x).lower() == 'true'), help='Raw data or not')
    parser.add_argument('--split', default="no_test", type=str, help='Split type for the dataset simulation, simulation_single, combo_seen0, combo_seen1, combo_seen2, single,no_test,no_split')
    parser.add_argument('--gene_list', type=json.loads, default= [["SAMD11","HES4","ISG15"],["SAMD11","HES4"]], help='Selected gene used to change the expression scale')
    parser.add_argument("--scale_num", default=[100,1000,10000],nargs='+', type=int, help = "Number used to scale up or down the expression of selected genes")
    parser.add_argument('--cell_class_label', default='orig.ident', type=str, help='cell_class_label')
    parser.add_argument('--cell_class', default="D0", type=str, help='name of var gene name')
    args = parser.parse_args()

    special_tokens = [args.pad_token, "<cls>", "<eoc>"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    save_dir = Path(f"./save/dev_perturb_{args.data_name}-{time.strftime('%b%d-%H-%M')}/")
    save_dir.mkdir(parents=True, exist_ok=True)
    print(f"saving to {save_dir}")
    logger = scg.logger
    scg.utils.add_file_handler(logger, save_dir / "run.log")
    # log running date and current git commit
    logger.info(f"Running on {time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    adata = sc.read_h5ad(args.adata_file)
    
   
    if args.gene_name == None:
        adata.var['gene_name'] = adata.var_names
    else:
        adata.var['gene_name'] = adata.var[args.gene_name]
    


    preprocessor_perturb = Preprocessor(
    use_key="X",  # the key in adata.layers to use as raw data
    filter_gene_by_counts=3,  # step 1
    filter_cell_by_counts=False,  # step 2
    normalize_total=1e4,  # 3. whether to normalize the raw data and to what sum
    result_normed_key="X_normed",  # the key in adata.layers to store the normalized data
    log1p=args.raw_data,  # 4. whether to log1p the normalized data
    result_log1p_key="X_log1p",
    subset_hvg=args.n_hvg,  # 5. whether to subset the raw data to highly variable genes
    hvg_flavor="seurat_v3" if args.raw_data else "cell_ranger",
    binning=args.n_bins,  # 6. whether to bin the raw data and to what number of bins
    result_binned_key="X_binned",  # the key in adata.layers to store the binned data
    )
    preprocessor_perturb(adata)

    print("========================================================")
    for gene_list in args.gene_list:
        if set(gene_list).issubset(set(adata.var["gene_name"])):
            print("all gene list is perturb ok")
        else:
        
            not_in_genes = set(gene_list) - set(adata.var["gene_name"])
            print("these genes list is not perturb", not_in_genes)
    print("========================================================")

    
    if args.n_bins is not None:
      
        adata.X = csr_matrix(adata.layers["X_binned"])


        adata_selected = adata[adata.obs[args.cell_class_label] == args.cell_class]

        for gene_list in args.gene_list:

            gene_index_num = []
            
            for each_gene_index in gene_list:
                each_gene_index_num = list(adata.var["gene_name"]).index(each_gene_index)
                gene_index_num.append(each_gene_index_num)
            
            gene_index_num = sorted(gene_index_num)

           
                
            adata_modified = adata_selected.copy()
            adata_modified_X = pd.DataFrame(adata_modified.X.toarray())
            adata_modified_X.iloc[:, gene_index_num] = args.n_bins
            adata_modified.X = csr_matrix(np.array(adata_modified_X))
            adata_modified.obs[args.cell_class_label] = "-".join([",".join(gene_list), str(args.n_bins), args.cell_class])
            adata = ad.concat([adata, adata_modified])
            adata.var = adata_modified.var
        
    else:
        # adata.layers["X_log1p"] = adata.layers["X_log1p"].toarray() 
        # try:
        #     X_log1p = adata.layers["X_log1p"].toarray()
        # except:
        #     X_log1p = adata.layers["X_log1p"]
        adata.X = csr_matrix(adata.layers["X_log1p"])

        adata_selected = adata[adata.obs[args.cell_class_label] == args.cell_class]

        for gene_list in args.gene_list:

            gene_index_num = []
            
            for each_gene_index in gene_list:
                each_gene_index_num = list(adata.var["gene_name"]).index(each_gene_index)
                gene_index_num.append(each_gene_index_num)
            
            gene_index_num = sorted(gene_index_num)

            for each_scaleNum in args.scale_num:
                
                adata_modified = adata_selected.copy()
                adata_modified_X = pd.DataFrame(adata_modified.X.toarray())
                adata_modified_X.iloc[:, gene_index_num] = adata_modified_X.iloc[:, gene_index_num] + each_scaleNum
                adata_modified.X = csr_matrix(np.array(adata_modified_X))
                adata_modified.obs[args.cell_class_label] = "-".join([",".join(gene_list), str(each_scaleNum), args.cell_class])
                adata = ad.concat([adata, adata_modified])
                adata.var = adata_modified.var

    adata.write(f"{save_dir}/modified.h5ad")
    
  

 
    embsize = args.embsize
    nhead = args.nhead
    d_hid = args.d_hid
    nlayers = args.nlayers
    n_layers_cls = args.n_layers_cls
    if args.load_model is not None:
        model_dir = Path(args.load_model)
        model_config_file = model_dir / "args.json"
        model_file = model_dir / "best_model.pt"
        vocab_file = model_dir / "vocab.json"
        vocab = GeneVocab.from_file(vocab_file)
        for s in special_tokens:
            if s not in vocab:
                vocab.append_token(s)
        adata.var["id_in_vocab"] = [
            1 if gene in vocab else -1 for gene in adata.var["gene_name"]
        ]
        gene_ids_in_vocab = np.array(adata.var["id_in_vocab"])
        logger.info(
            f"match {np.sum(gene_ids_in_vocab >= 0)}/{len(gene_ids_in_vocab)} genes "
            f"in vocabulary of size {len(vocab)}."
        )
        genes = adata.var["gene_name"].tolist()
        # model
        with open(model_config_file, "r") as f:
            model_configs = json.load(f)
        logger.info(
            f"Resume model from {model_file}, the model args will override the "
            f"config {model_config_file}."
        )
        embsize = model_configs["embsize"]
        d_hid = model_configs["d_hid"]
        nlayers = model_configs["nlayers"]
        n_layers_cls = model_configs["n_layers_cls"]

    vocab.set_default_index(vocab["<pad>"])
    gene_ids = np.array(
        [vocab[gene] if gene in vocab else vocab["<pad>"] for gene in genes], dtype=int
    )
    n_genes = len(genes)

    ntokens = len(vocab)  # size of vocabulary
    with open(os.path.join("./data", 'gene2go_all.pkl'), 'rb') as f:
        gene2go = pickle.load(f)
    pert_names = np.unique(list(gene2go.keys()))
    num_perts = len(pert_names) 

    edge_list = get_similarity_network(network_type='go',
                                                k=20,
                                                pert_list=pert_names.tolist(),
                                                data_path="./data",
                                                data_name=args.data_name,
                                                default_pert_graph=False)
    edge_list = edge_list.dropna(subset=['source'])
    edge_list.reset_index(drop=True, inplace=True)
    edge_list = edge_list.dropna(subset=['target'])
    edge_list.reset_index(drop=True, inplace=True)
    node_map_pert = {x: it for it, x in enumerate(pert_names)}
    sim_network = GeneSimNetwork(edge_list, pert_names.tolist(), node_map = node_map_pert)
    G_sim= sim_network.edge_index
    G_sim_weight = sim_network.edge_weight
    model = TransformerGenerator(
        ntokens,
        len(genes),
        embsize,
        nhead,
        d_hid,
        nlayers,
        nlayers_cls=n_layers_cls,
        n_cls=1,
        num_perts = num_perts,
        G_sim =G_sim,
        G_sim_weight = G_sim_weight,
        n_GNN=args.n_GNN,
        vocab=vocab,
        dropout=args.dropout,
        pad_token=args.pad_token,
        pad_value=args.pad_value,
        pert_pad_id=args.pert_pad_id,
        do_mvc=args.MVC,
        cell_emb_style=args.cell_emb_style,
        mvc_decoder_style=args.mvc_decoder_style,
        explicit_zero_prob = args.explicit_zero_prob,
        use_fast_transformer=args.use_fast_transformer,
    )
    if args.load_param_prefixs is not None and args.load_model is not None:
        # only load params that start with the prefix
        model_dict = model.state_dict()
        pretrained_dict = torch.load(model_file)
        pretrained_dict = {k : v for k, v in pretrained_dict.items() if any([k.startswith(prefix) for prefix in args.load_param_prefixs])}
        for k, v in pretrained_dict.items():
            logger.info(f"Loading params {k} with shape {v.shape}")
        model_dict.update(pretrained_dict)
        model.load_state_dict(model_dict)
    elif args.load_model is not None:
        try:
            # only load params that are in the model and match the size
            state_dict = torch.load(model_file)
            # If the state_dict was saved with nn.Module wrapper, its keys would contain 'module.' prefix.
            # We need to remove this prefix.
            state_dict = {k.partition('module.')[2]: v for k, v in state_dict.items() if k.startswith('module.')}
            # Load the adjusted state dictionary into the model
            model.load_state_dict(state_dict)
            logger.info(f"Loading all model params from {model_file}")
        except:
            # only load params that are in the model and match the size
            model_dict = model.state_dict()
            pretrained_dict = torch.load(model_file)
            pretrained_dict = {
                k: v
                for k, v in pretrained_dict.items()
                if k in model_dict and v.shape == model_dict[k].shape
            }
            for k, v in pretrained_dict.items():
                logger.info(f"Loading params {k} with shape {v.shape}")
            model_dict.update(pretrained_dict)
            model.load_state_dict(model_dict)
    model.to(device)
    model = torch.nn.DataParallel(model, device_ids=[0])
    cell_embedding = predict(model,adata)
    cell_embedding_dict = {key: value.tolist() for key, value in cell_embedding.items()}
    row_index = adata.obs.index
    df = pd.DataFrame(cell_embedding_dict["cell_embeddings"], index=row_index)
    df[args.cell_class_label] = list(adata.obs[args.cell_class_label])
    df.to_csv(f"{save_dir}/cell_embeddings.csv")
    if args.cell_emb_style =="cls":
        df = pd.DataFrame(np.array(cell_embedding_dict["cells"])[:,1:], index=row_index)
        df[args.cell_class_label] = list(adata.obs[args.cell_class_label])
        df.to_csv(f"{save_dir}/cells.csv")

    else:
        df = pd.DataFrame(cell_embedding_dict["cells"], index=row_index)
        df[args.cell_class_label] = list(adata.obs[args.cell_class_label])
        df.to_csv(f"{save_dir}/cells.csv")



  
