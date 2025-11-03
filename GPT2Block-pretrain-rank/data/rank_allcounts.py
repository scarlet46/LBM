import os
import sys
import argparse
from pathlib import Path
from datetime import datetime
import logging
import numpy as np
from datasets import Dataset, load_dataset
import pickle
sys.path.insert(0, "/mnt/data/zqliu/code/GPT2pretrain-rank/code")
import scgpt
from scgpt.tokenizer import tokenize_and_pad_batch
from collections import defaultdict
t_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
Path("./log").mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    filename='./log/rank_allcounts.log',  # Specify the file name for the log
    level=logging.DEBUG,  # Set the minimum log level (you can adjust this)
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logging.info(t_stamp)


parser = argparse.ArgumentParser("Processing allcounts.")
parser.add_argument(
    '--data_source',
    type=str,
    default='./preprocessed_demo/all_counts/'
)
parser.add_argument(
    '--cache_dir',
    type=str,
    default='./cache/'
)
parser.add_argument(
    '--rank_dir',
    type=str,
    default='./ranked_demo/'
)
# vocabulary
parser.add_argument(
    "--vocab_file",
    type=str,
    default="new_gene_vocab.json",
    help="File containing the gene vocabulary, default to None. If None, will "
    "use the default gene vocabulary from scFormer, which use HGNC gene symbols.",
)
parser.add_argument(
        "--vocab_size",
        type=int,
        default=91406
    )   
parser.add_argument(
    "--include_files",
    type=str,
    nargs="*",
    help="Space separated file names to include, default to all files in input_dir",
)

parser.add_argument(
    '--rank_method',
    type=str,
    default='entropy',
    help=" rank_method must be median z-score entropy "
)
args = parser.parse_args()



# Global variables
pad_token = "<pad>"
special_tokens = [pad_token, "<cls>", "<eoc>"]

if args.vocab_file is None:
    vocab = scgpt.tokenizer.get_default_gene_vocab()
else:
    # vocab_file = "./default_census_vocab.json"
    vocab = scgpt.tokenizer.GeneVocab.from_file(args.vocab_file)

for s in special_tokens:
    if s not in vocab.keys():
        args.vocab_size = args.vocab_size+1
        vocab[s]=args.vocab_size
flipped_vocab = defaultdict(list)

for key in vocab.keys():
    flipped_vocab[vocab[key]].append(key)

print("start")
with open("./rank/gene_median_value.pkl", 'rb') as file:
    gene_median_value = pickle.load(file)
with open("./rank/gene_mean_value.pkl", 'rb') as file:
    gene_mean_value = pickle.load(file)
with open("./rank/gene_std_value.pkl", 'rb') as file:
    gene_std_value = pickle.load(file)
with open("./rank/gene_entropy_value.pkl", 'rb') as file:
    gene_entropy_value = pickle.load(file)
    


logging.info(f"ntokens: {args.vocab_size}")


def _prepare_data(
    data,
    gene_ids,
    vocab,
    max_seq_len=1200,
    pad_value=-2,
    append_cls=True,
    include_zero_gene=True
):
    tokenized_x = tokenize_and_pad_batch(
        data,
        gene_ids,
        max_len=max_seq_len,
        vocab=vocab,
        pad_token=pad_token,
        pad_value=pad_value,
        append_cls=append_cls,  # append <cls> token at the beginning
        include_zero_gene=include_zero_gene
    )

    data_pt = {
        "gene_ids": tokenized_x['genes'].view(-1),
        "values": tokenized_x["values"].view(-1),  # to input the masked values
        "target_values": tokenized_x['values'].view(-1),  # unmasked values
    
    }
    return data_pt

def prepare_data(
    x,
    vocab,
    rank_method=None
):
    x_arr = np.array(x['expressions'])
    data = x_arr.copy()
    
    gene_ids = np.array(x['genes'])
    
    if rank_method =="median":
        median_values = np.full_like(gene_ids, -100,dtype=float)
        for i ,id in enumerate(gene_ids):
       
            for gene_names in flipped_vocab[id]:
                if (gene_names in gene_median_value) and (gene_median_value[gene_names] !=0):
                    median_values[i] = gene_median_value[gene_names]
                    break
 
   
        data  = data / median_values
      
        zero_id = np.where(median_values == -100)[0]

        sort_indices = np.argsort(-data)

        
  
        sort_indices = np.concatenate([sort_indices[~np.isin(sort_indices, zero_id)], sort_indices[np.isin(sort_indices, zero_id)]])

        gene_ids = gene_ids[sort_indices]
        x_arr = x_arr[sort_indices].reshape(1, -1)
    elif rank_method =="z-score":
        mean_values = np.full_like(gene_ids, -100,dtype=float)
        std_values = np.full_like(gene_ids, -100,dtype=float)
        for i ,id in enumerate(gene_ids):
     
            for gene_names in flipped_vocab[id]:
                if (gene_names in gene_median_value) and (gene_std_value[gene_names]!=0):
                    mean_values[i] = gene_mean_value[gene_names]
                    std_values[i] = gene_std_value[gene_names]
                    break

        data =(data-mean_values)/ std_values

        zero_id = np.where(mean_values == -100)[0]

        sort_indices = np.argsort(-data)


        sort_indices = np.concatenate([sort_indices[~np.isin(sort_indices, zero_id)], sort_indices[np.isin(sort_indices, zero_id)]])
  
        gene_ids = gene_ids[sort_indices]
   
        x_arr = x_arr[sort_indices].reshape(1, -1)
    elif rank_method =="entropy":
        entropy_value = np.full_like(gene_ids, -100,dtype=float)
        
        for i ,id in enumerate(gene_ids):
 
            for gene_names in flipped_vocab[id]:
                if gene_names in gene_entropy_value:
                    entropy_value[i] = gene_entropy_value[gene_names]
            
                    break
        zero_id = np.where(entropy_value == -100)[0]

        sort_indices = np.argsort(entropy_value)

   
        sort_indices = np.concatenate([sort_indices[~np.isin(sort_indices, zero_id)], sort_indices[np.isin(sort_indices, zero_id)]])

        gene_ids = gene_ids[sort_indices]
        x_arr = x_arr[sort_indices].reshape(1, -1)
    else:
        print("rank_method must be median z-score entropy")
        sys.exit(1)
    data_pt = _prepare_data(x_arr, gene_ids, vocab=vocab)
    return data_pt
    

data_source = args.data_source
cache_dir = args.cache_dir
Path(cache_dir).mkdir(parents=True, exist_ok=True)


parquet_files = [str(f) for f in Path(data_source).glob("*.parquet")]
num_parquet_files = len(parquet_files)
logging.info(f"#parquet_files: {num_parquet_files}")

if args.include_files is not None:
    parquet_files = [f for f in parquet_files if f.name in args.include_files]
print(f"Found {len(parquet_files)} files filtered.")

logging.info(f"Loading raw_dataset ...")
raw_dataset = load_dataset(
    "parquet",
    data_files=parquet_files,
    split="train",
    cache_dir=str(cache_dir)
)
logging.info(f"raw_dataset {raw_dataset}")


rank_dataset_dir = Path(args.rank_dir)
rank_dataset_dir.mkdir(parents=True, exist_ok=True)
rank_dataset_path = f"{rank_dataset_dir}/{args.rank_method}databanks_ranked.parquet"

logging.info(f"Creating ranked_dataset ...")
binned_dataset = raw_dataset.map(
    lambda example: prepare_data(
            example,
            vocab,
            rank_method=args.rank_method
        ),
        num_proc=len(os.sched_getaffinity(0))-3,
        remove_columns=raw_dataset.column_names
    )
binned_dataset.to_parquet(str(rank_dataset_path))
logging.info(f"Finished.")

