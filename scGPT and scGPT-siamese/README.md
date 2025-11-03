# Siamese
This code is Siamese model

#### Quick start
* run Perturbation-GPU-pred-siamese.py   CUDA_VISIBLE_DEVICES=0 /home/cliang02/work/bin/cre-python Perturbation-GPU-pred-siamese.py 
* run Perturbation-GPU-pred.py  CUDA_VISIBLE_DEVICES=0 /home/cliang02/work/bin/cre-python Perturbation-GPU-pred.py

#### Folder

* gears: Model code of Siamese.  
* scgpt: Model code of Siamese.  

#### Perturbation-GPU-pred-siamese.py
Required parameter

* load_model  Reading pre-training weights, the default: /home/zqliu02/code/share/save/scGPT_human
* adata_file  Input file path
* screen_list Single cell perturbation that does not want to train or test
* perts_to_plot Plot box plots of single cell perturbations
* data_name  Data name


#### Perturbation-GPU-pred.py

Required parameter

* load_model  Reading pre-training weights, the default: /home/zqliu02/code/share/save/scGPT_human
* adata_file  Input file path
* screen_list Single cell perturbation that does not want to train or test
* perts_to_plot Plot box plots of single cell perturbations
* data_name  Data name







