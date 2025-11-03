# GPT2Block-pretrain
This code is pre-trained using the GPT2 architecture

#### Quick start

* cd data : run gene_rank/collect_singleCell_geneExpr.py    CUDA_VISIBLE_DEVICES=0 /home/cliang02/work/bin/cre-python gene_rank/collect_singleCell_geneExpr.py 
* cd data : run gene_rank/collect_all_geneExpr.py           CUDA_VISIBLE_DEVICES=0 /home/cliang02/work/bin/cre-python gene_rank/collect_all_geneExpr.py
* cd data : run gene_rank/calculate_geneOrder_metric.py     CUDA_VISIBLE_DEVICES=0 /home/cliang02/work/bin/cre-python gene_rank/calculate_geneOrder_metric.py
* cd data : run data_link.py                                CUDA_VISIBLE_DEVICES=0 /home/cliang02/work/bin/cre-python data_link.py
* cd data : run build_large_scale_data.py                   CUDA_VISIBLE_DEVICES=0 /home/cliang02/work/bin/cre-python build_large_scale_data.py 
* cd data : run rank_allcounts.py                           CUDA_VISIBLE_DEVICES=0 /home/cliang02/work/bin/cre-python rank_allcounts.py
* cd code : run pretrain_scGPT.py                           CUDA_VISIBLE_DEVICES=0 /home/cliang02/work/bin/cre-python pretrain_scGPT.py

#### Folder

* code: Model code of GPT2Block-pretrain.  
* data: Data required by GPT2Block-pretrain. 

#### collect_singleCell_geneExpr.py
Switch to the data directory to run
Required parameter

* input_h5ad_list   Input pretrain h5ad file path list
* output_dir        Output file path

#### collect_all_geneExpr.py
Switch to the data directory to run
Required parameter

* input_dir         collect_singleCell_geneExpr.py output_dir 
* save_dir          Output file path

#### calculate_geneOrder_metric.py
Switch to the data directory to run
Required parameter

* input_pickle        collect_all_geneExpr.py output file 
* output_dir          Output file path

#### data_link.py
Switch to the data directory to run
Required parameter

* file_path           Input pretrain h5ad file path list
* target_directory    Output file path

#### build_large_scale_data.py
Switch to the data directory to run
Required parameter

* input-dir  Input file path
* output-dir Output file path

#### rank_allcounts.py
Switch to the data directory to run
Required parameter

* data_source   The script "build_large_scale_data.py" specifies the path to the folder named "all_counts" that is generated after processing.
* rank_method   rank_method must be median z-score entropy

#### pretrain_scGPT.py
Switch to the code directory and rank mode to run
Required parameter

* data_source   The name of the data source






