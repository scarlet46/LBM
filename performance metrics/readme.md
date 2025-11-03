# performance metrics
Evaluate Large Biomedical Language Model performance metrics

#### Folder

* code: Code that evaluates LBM's performance metrics


#### all_evaluation.py
Required parameter

* savedir  The result folder after the LBM model is run
* adata_file  Input adata file path
* pertlist List of single-cell perturbation metrics to be computed

#### jsontoh5ad.py
Required parameter

* savedir  The result folder after the LBM model is run
* adata_file  Input adata file path
* test_pertlist List of single-cell perturbation metrics test set
* train_pertlist List of single-cell perturbation metrics train set
* cell type Cell types in the dataset

#### jaccardsim.py

Required parameter

* predadata_file  File obtained via jsontoh5ad.py
* truthadata_file  Ground truth adata file path

