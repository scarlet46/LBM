# GPT2Block-pretrain
This code is pre-trained using the GPT2 architecture

#### Quick start
* run data\build_large_scale_data.py   CUDA_VISIBLE_DEVICES=0 /home/cliang02/work/bin/cre-python build_large_scale_data.py 
* run data\binning_mask_allcounts.py   CUDA_VISIBLE_DEVICES=0 /home/cliang02/work/bin/cre-python binning_mask_allcounts.py
* run code\pretrain_scGPT.py           CUDA_VISIBLE_DEVICES=0 /home/cliang02/work/bin/cre-python pretrain_scGPT.py

#### Folder

* code: Model code of GPT2Block-pretrain.  
* data: Data required by GPT2Block-pretrain.  

#### build_large_scale_data.py
Switch to the data directory to run
Required parameter

* input-dir  Input file path
* output-dir Output file path

#### binning_mask_allcounts.py
Switch to the data directory to run
Required parameter

* data_source  The script "build_large_scale_data.py" specifies the path to the folder named "all_counts" that is generated after processing.

#### pretrain_scGPT.py
Switch to the code directory to run




