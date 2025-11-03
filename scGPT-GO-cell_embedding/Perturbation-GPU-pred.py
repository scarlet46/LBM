import json
import os
import sys
import time
import copy
from pathlib import Path
from typing import Iterable, List, Tuple, Dict, Union, Optional
import warnings
import scanpy as sc
import torch
import numpy as np
import matplotlib
from scipy.stats import pearsonr, spearmanr
from torch import nn
from torch.nn import functional as F
from torchtext.vocab import Vocab
from torchtext._torchtext import (
    Vocab as VocabPybind,
)
from torch_geometric.loader import DataLoader
from gears import PertData, GEARS
from gears.inference import compute_metrics, deeper_analysis, non_dropout_analysis
from gears.utils import create_cell_graph_dataset_for_prediction,get_similarity_network, GeneSimNetwork
import argparse
sys.path.insert(0, "../")

import scgpt as scg
from scgpt.model import TransformerGenerator
from scgpt.loss import (
    masked_mse_loss,
    criterion_neg_log_bernoulli,
    masked_relative_error,
    pertmean_mse_loss,
    weighted_mse_loss,
)
import subprocess
from scgpt.tokenizer import tokenize_batch, pad_batch, tokenize_and_pad_batch
from scgpt.tokenizer.gene_tokenizer import GeneVocab
from scgpt.utils import set_seed, map_raw_id_to_vocab_id

matplotlib.rcParams["savefig.transparent"] = False
warnings.filterwarnings("ignore")
def get_gpu_memory_usage():
    # 执行 nvidia-smi 命令获取显存使用信息
    result = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], stdout=subprocess.PIPE)
    memory_used = result.stdout.decode('utf-8')
    
    # 提取显存使用量
    memory_used = [int(x) for x in memory_used.split('\n') if x.strip()]
    return memory_used


def train(model: nn.Module, train_loader: torch.utils.data.DataLoader) -> None:
    """
    Train the model for one epoch.
    """
    model.train()
    total_loss, total_mse = 0.0, 0.0
    start_time = time.time()

    num_batches = len(train_loader)
    for batch, batch_data in enumerate(train_loader):
        batch_size = len(batch_data.pert)
        batch_data.to(device)
        x: torch.Tensor = batch_data.x  # (batch_size * n_genes, 2)
        x= x.view(-1)
        ori_gene_values = ctrl_expression.repeat(batch_size, 1).to(dtype=torch.float32).to(device)
        pert_flags = batch_data.pert_flags
        pert_flags = torch.tensor(pert_flags).long().view(batch_size, n_genes)
        pert_flags = pert_flags.to(device)
        target_gene_values = batch_data.y.view(batch_size, n_genes) # (batch_size, n_genes)
        if args.include_zero_gene in ["all", "batch-wise","highly_variable"]:
            if args.include_zero_gene == "all":
                input_gene_ids = torch.arange(n_genes, device=device, dtype=torch.long)
                if len(input_gene_ids) > args.max_seq_len:
                    input_gene_ids = torch.randperm(len(input_gene_ids), device=device)[:args.max_seq_len]      
            if args.include_zero_gene == "batch-wise":
                input_gene_ids = (
                    ori_gene_values.nonzero()[:, 1].flatten().unique().sort()[0]
                )
                
                if len(input_gene_ids) > args.max_seq_len:
                    input_gene_ids = torch.randperm(len(input_gene_ids), device=device)[
                    :args.max_seq_len
                ]
            if args.include_zero_gene == "highly_variable":
                input_gene_ids = pert_data.highly_variable_gene_indices
                input_gene_ids = torch.tensor(input_gene_ids, device=device)
            input_values = ori_gene_values[:, input_gene_ids]
            input_pert_flags = pert_flags[:, input_gene_ids]
            target_values = target_gene_values[:, input_gene_ids]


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
                CLS=args.CLS,
                CCE=args.CCE,
                MVC=args.MVC,
                ECS=args.ECS,
            )
            #差值
            if args.cell_emb_style == "cls":
                output_values = output_dict["mlm_output"][:,1:,]
                    
            else:
                output_values = output_dict["mlm_output"]
            masked_positions = torch.ones_like(
                output_values, dtype=torch.bool
            )  # Use all


            loss = loss_mse = criterion(output_values, target_values, masked_positions)

            if args.explicit_zero_prob:
                loss_zero_log_prob = criterion_neg_log_bernoulli(
                    output_dict["mlm_zero_probs"], target_values, masked_positions
                )

                loss = loss + loss_zero_log_prob
        model.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        with warnings.catch_warnings(record=True) as w:
            warnings.filterwarnings("always")
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0,
                error_if_nonfinite=False if scaler.is_enabled() else True,
            )
            if len(w) > 0:
                logger.warning(
                    f"Found infinite gradient. This may be caused by the gradient "
                    f"scaler. The current scale is {scaler.get_scale()}. This warning "
                    "can be ignored if no longer occurs after autoscaling of the scaler."
                )
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        total_mse += loss_mse.item()
        if batch % args.log_interval == 0 and batch > 0:
            lr = scheduler.get_last_lr()[0]
            ms_per_batch = (time.time() - start_time) * 1000 / args.log_interval
            cur_loss = total_loss / args.log_interval
            cur_mse = total_mse / args.log_interval
            # ppl = math.exp(cur_loss)
            logger.info(
                f"| epoch {epoch:3d} | {batch:3d}/{num_batches:3d} batches | "
                f"lr {lr:05.4f} | ms/batch {ms_per_batch:5.2f} | "
                f"loss {cur_loss:5.2f} | mse {cur_mse:5.2f} |"
            )
            total_loss = 0
            total_mse = 0
            start_time = time.time()
    return model

def evaluate(model: nn.Module, val_loader: torch.utils.data.DataLoader) -> float:
    """
    Evaluate the model on the evaluation data.
    """
    model.eval()
    total_loss = 0.0
    total_error = 0.0

    with torch.no_grad():
        for batch, batch_data in enumerate(val_loader):
            batch_size = len(batch_data.pert)
            batch_data.to(device)
            x: torch.Tensor = batch_data.x  # (batch_size * n_genes, 2)
            x= x.view(-1)
            ori_gene_values = ctrl_expression.repeat(batch_size, 1).to(dtype=torch.float32).to(device)
            pert_flags = batch_data.pert_flags
            pert_flags = torch.tensor(pert_flags).long().view(batch_size, n_genes)
            pert_flags = pert_flags.to(device)

            target_gene_values = batch_data.y.view(batch_size, n_genes)  # (batch_size, n_genes)

            if args.include_zero_gene in ["all", "batch-wise","highly_variable"]:
                if args.include_zero_gene == "all":
                    input_gene_ids = torch.arange(n_genes, device=device, dtype=torch.long)
                    if len(input_gene_ids) > args.max_seq_len:
                        input_gene_ids = torch.randperm(len(input_gene_ids), device=device)[:args.max_seq_len]
     
                if args.include_zero_gene == "batch-wise":
                    input_gene_ids = (
                        ori_gene_values.nonzero()[:, 1].flatten().unique().sort()[0]
                    )
                    if len(input_gene_ids) > args.max_seq_len:
                        input_gene_ids = torch.randperm(len(input_gene_ids), device=device)[
                        :args.max_seq_len
                    ]
                
                if args.include_zero_gene == "highly_variable":
                    input_gene_ids = pert_data.highly_variable_gene_indices
                    input_gene_ids = torch.tensor(input_gene_ids, device=device)
                
                input_values = ori_gene_values[:, input_gene_ids]
                input_pert_flags = pert_flags[:, input_gene_ids]
                target_values = target_gene_values[:, input_gene_ids]

                mapped_input_gene_ids = map_raw_id_to_vocab_id(input_gene_ids, gene_ids)
                mapped_input_gene_ids = mapped_input_gene_ids.repeat(batch_size, 1)
                if args.cell_emb_style == "cls":
                    input_values = torch.cat([torch.full((input_values.size(0), 1),0).to(device),input_values],dim=1)
                    input_pert_flags = torch.cat([torch.full((input_pert_flags.size(0), 1),args.pert_pad_id).to(device),input_pert_flags],dim=1)
                    mapped_input_gene_ids = torch.cat([torch.full((mapped_input_gene_ids.size(0), 1),vocab["<cls>"]).to(device), mapped_input_gene_ids],dim=1)

                src_key_padding_mask = torch.zeros_like(
                    input_values, dtype=torch.bool, device=input_values.device
                )
            
            with torch.cuda.amp.autocast(enabled=args.amp):
                output_dict = model(
                    mapped_input_gene_ids,
                    input_values,
                    input_pert_flags,
                    batch_data.pert_idx,
                    src_key_padding_mask=src_key_padding_mask,
                    CLS=args.CLS,
                    CCE=args.CCE,
                    MVC=args.MVC,
                    ECS=args.ECS,
                    do_sample=True,
                )
                #差值
                if args.cell_emb_style == "cls":
                    output_values = output_dict["mlm_output"][:,1:,]
                    
                else:
                    output_values = output_dict["mlm_output"]

                masked_positions = torch.ones_like(
                    output_values, dtype=torch.bool, device=input_values.device
                )

                loss = loss_mse = criterion(output_values, (target_values), masked_positions)
                if args.explicit_zero_prob:
                    loss_zero_log_prob = criterion_neg_log_bernoulli(
                        output_dict["mlm_zero_probs"], target_values, masked_positions
                    )
                
                
                    loss = loss + loss_zero_log_prob

            total_loss += loss.item()
            total_error += masked_relative_error(
                output_values, target_values, masked_positions
            ).item()
    return total_loss / len(val_loader), total_error / len(val_loader)




if __name__ == "__main__":
    set_seed(42)
    # settings for data prcocessing
    parser = argparse.ArgumentParser(description='Train and evaluate the model.')
    parser.add_argument('--pad_token', default='<pad>', type=str, help='Pad token')
    parser.add_argument('--pad_value', default=0, type=int, help='for padding values')
    parser.add_argument('--pert_pad_id', default=2, type=int, help='for perturbation padding values')
    parser.add_argument('--n_hvg', default=0, type=int, help='number of highly variable genes')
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
    parser.add_argument('--load_param_prefixs', nargs='+', default=["encoder", "value_encoder", "transformer_encoder"], help='Prefixes of parameters to load')
    parser.add_argument('--lr', default=1e-4, type=float, help='Learning rate')
    parser.add_argument('--batch_size', default=64, type=int, help='Batch size for training')
    parser.add_argument('--eval_batch_size', default=64, type=int, help='Batch size for evaluation')
    parser.add_argument('--epochs', default=15, type=int, help='Number of epochs')
    parser.add_argument('--schedule_interval', default=1, type=int, help='Scheduler interval')
    parser.add_argument('--early_stop', default=5, type=int, help='Early stopping criteria')
    parser.add_argument('--n_GNN', default=1, type=int, help='Number of GNN layers')
    parser.add_argument('--embsize', default=512, type=int, help='Embedding dimension')
    parser.add_argument('--d_hid', default=512, type=int, help='Dimension of the feedforward network model in nn.TransformerEncoder')
    parser.add_argument('--nlayers', default=12, type=int, help='Number of nn.TransformerEncoderLayer in nn.TransformerEncoder')
    parser.add_argument('--nhead', default=8, type=int, help='Number of heads in nn.MultiheadAttention')
    parser.add_argument('--n_layers_cls', default=3, type=int, help='Number of layers for cell type classification')
    parser.add_argument('--dropout', default=0.2, type=float, help='Dropout probability')
    parser.add_argument('--use_fast_transformer', default=True, type=lambda x: (str(x).lower() == 'true'), help='Whether to use fast transformer')
    parser.add_argument('--explicit_zero_prob', default=False, type=lambda x: (str(x).lower() == 'true'), help='Explicit zero probability')
    parser.add_argument('--direction_lambda', default=0.1, type=float, help='Direction lambda')
    parser.add_argument('--log_interval', default=100, type=int, help='Logging interval')
    parser.add_argument('--rotary_emb_fraction', default=0.5, type=float, help='Rotary embedding fraction')
    parser.add_argument('--adata_file', default='/home/zqliu02/code/scGPT-GO-cell_embedding/data/adamsonsldata/perturb_processed.h5ad', type=str, help='Path to adata file')
    parser.add_argument('--screen_list', nargs='+', default= ["ARHGAP22+ctrl","ATF4+ctrl","ATF6+ctrl","C7orf26+ctrl", "CAD+ctrl","CCND3+ctrl", "COPB1+ctrl", "EIF2AK3+ctrl", "ERN1+ctrl","GBF1+ctrl", "HSPA5+ctrl",  "IDH3A+ctrl", "IER3IP1+ctrl", "PPWD1+ctrl", "PSMD12+ctrl", "SOCS1+ctrl", "TIMM23+ctrl", "XBP1+ctrl","FECH+ctrl"], help='List of screens to plot')
    # ["ARHGAP22+ctrl","ATF4+ctrl","ATF6+ctrl","C7orf26+ctrl", "CAD+ctrl","CCND3+ctrl", "COPB1+ctrl", "EIF2AK3+ctrl", "ERN1+ctrl","GBF1+ctrl", "HSPA5+ctrl",  "IDH3A+ctrl", "IER3IP1+ctrl", "PPWD1+ctrl", "PSMD12+ctrl", "SOCS1+ctrl", "TIMM23+ctrl", "XBP1+ctrl","FECH+ctrl"]
    parser.add_argument('--perts_to_plot', nargs='+', default=None, help='Perturbations to plot')
    parser.add_argument('--data_name', default="adamsonsldata", type=str, help='Name of the dataset')
    parser.add_argument('--split', default="no_test", type=str, help='Split type for the dataset simulation, simulation_single, combo_seen0, combo_seen1, combo_seen2, single,no_test,no_split')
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
    pert_data = PertData("./data","delete",default_pert_graph=False)
    adata = sc.read_h5ad(args.adata_file)
    if args.screen_list is not None:
        adata = adata[~adata.obs["condition"].isin(args.screen_list)]
   
    pert_data.new_data_process(dataset_name = args.data_name, adata = adata)

    pert_data.prepare_split(split=args.split, seed=1,train_gene_set_size = 1,combo_single_split_test_set_fraction = 0.05)
  
    
    pert_data.get_dataloader(batch_size=args.batch_size)
    adata = pert_data.adata
    pert_full_id2pert = dict(adata.obs[['condition_name', 'condition']].values)
    dict_filter = {pert_full_id2pert[i]: j for i, j in
                                    adata.uns['non_zeros_gene_idx'].items() if
                                    i in pert_full_id2pert}
    ctrl_adata = adata[adata.obs['condition'] == 'ctrl']
    # all
    ctrl_expression = torch.tensor(
                np.mean(adata.X[adata.obs.condition == 'ctrl'],
                        axis=0)).reshape(-1, ).to(device)
    ctrl_mean = np.array(adata[adata.obs["condition"] == "ctrl"].to_df().mean().values)
    ctrl_std = np.array(adata[adata.obs["condition"] == "ctrl"].to_df().std().values)
    pertname = set(adata.obs.condition)
    pertmean = dict()
    for p in pertname:
        pert_expression = torch.tensor(
                np.mean(adata.X[adata.obs.condition == p],
                        axis=0)).reshape(-1, ).to(device)
        pertmean[p]= pert_expression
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
        pert_data.adata.var["id_in_vocab"] = [
            1 if gene in vocab else -1 for gene in pert_data.adata.var["gene_name"]
        ]
        gene_ids_in_vocab = np.array(pert_data.adata.var["id_in_vocab"])
        logger.info(
            f"match {np.sum(gene_ids_in_vocab >= 0)}/{len(gene_ids_in_vocab)} genes "
            f"in vocabulary of size {len(vocab)}."
        )
        genes = pert_data.adata.var["gene_name"].tolist()
        # model
        with open(model_config_file, "r") as f:
            model_configs = json.load(f)
        logger.info(
            f"Resume model from {model_file}, the model args will override the "
            f"config {model_config_file}."
        )
        embsize = model_configs["embsize"]
        nhead = model_configs["nheads"]
        d_hid = model_configs["d_hid"]
        nlayers = model_configs["nlayers"]
        n_layers_cls = model_configs["n_layers_cls"]
    else:
        
        genes = pert_data.adata.var["gene_name"].tolist()
        vocab = Vocab(
            VocabPybind(genes + special_tokens, None)
        )  # bidirectional lookup [gene <-> int]
    vocab.set_default_index(vocab["<pad>"])
  
    with open(save_dir / "vocab.json", "w") as f:
        json.dump(vocab.get_stoi(), f, indent=2)
    configs_args = vars(args) 
    with open(save_dir / "args.json", "w") as f:
        json.dump(configs_args, f, indent=4)

    gene_ids = np.array(
        [vocab[gene] if gene in vocab else vocab["<pad>"] for gene in genes], dtype=int
    )
    n_genes = len(genes)

    ntokens = len(vocab)  # size of vocabulary
    num_perts = len(pert_data.pert_names)

    edge_list = get_similarity_network(network_type='go',
                                                k=20,
                                                pert_list=pert_data.pert_names.tolist(),
                                                data_path=pert_data.data_path,
                                                data_name=pert_data.dataset_name,
                                                default_pert_graph=pert_data.default_pert_graph)
    edge_list = edge_list.dropna(subset=['source'])
    edge_list.reset_index(drop=True, inplace=True)
    edge_list = edge_list.dropna(subset=['target'])
    edge_list.reset_index(drop=True, inplace=True)

    sim_network = GeneSimNetwork(edge_list, pert_data.pert_names.tolist(), node_map = pert_data.node_map_pert)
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
            model.load_state_dict(torch.load(model_file))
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
    criterion = masked_mse_loss
    criterion_cls = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, args.schedule_interval, gamma=0.9)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)
    best_val_loss = float("inf")
    best_model = None
    patience = 0
    # 查看显卡占用
    while True:
        memory_used = get_gpu_memory_usage()
        cuda_visible_devices = int(os.getenv('CUDA_VISIBLE_DEVICES', default=0))
        # 检查GPU的显存使用是否超过3GB
        if memory_used[cuda_visible_devices] > 3074:
            print(f"Video memory usage exceeds 3 GB, current usage: {memory_used[cuda_visible_devices]} MB, the program waits 10 seconds")
            time.sleep(10)
        else:
            print(f"Video memory usage is normal, current usage: {memory_used[cuda_visible_devices]} MB, continue executing the program")
            break
    for epoch in range(1, args.epochs + 1):
        epoch_start_time = time.time()
        train_loader = pert_data.dataloader["train_loader"]
        valid_loader = pert_data.dataloader["val_loader"]

        model = train(
            model,
            train_loader,
        )
        val_loss, val_mre = evaluate(
            model,
            valid_loader,
        )
        elapsed = time.time() - epoch_start_time
        logger.info("-" * 89)
        logger.info(
            f"| end of epoch {epoch:3d} | time: {elapsed:5.2f}s | "
            f"valid loss/mse {val_loss:5.4f} |"
        )
        logger.info("-" * 89)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model = None
            best_model = copy.deepcopy(model)
            logger.info(f"Best model with score {best_val_loss:5.4f}")
            patience = 0
        else:
            patience += 1
            if patience >= args.early_stop:
                logger.info(f"Early stop at epoch {epoch}")
                break
        torch.save(
            model.module.state_dict(),
            save_dir / f"model_{epoch}.pt",
        )

        scheduler.step()
   
    torch.save(best_model.module.state_dict(), save_dir / "best_model.pt")
