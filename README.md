# TRACE: Transformation-Aware Graph Refinement for Reaction Condition Prediction

This is the framework of TRACE, a transformation-aware graph refinement model to enhance reaction condition prediction.

# Abstract

Identifying suitable reaction conditions is critical for chemical synthesis, as they directly affect yield, selectivity, and transformation feasibility. While recent methods have shown promising results, most approaches rely on static molecular representations and fail to explicitly capture the structural transformations between reactants and products that are essential for condition prediction. In this work, we propose TRACE, a transformation-aware graph refinement framework for reaction condition prediction. TRACE constructs atom-level joint graphs that integrate structures from both reactants and products to represent condition-relevant transformations. A structure-aware encoder enriches atom features with chemical context, followed by a dynamic interaction refinement module that adaptively infers task-relevant edges. A mechanism-regularized graph encoder further incorporates reaction center information to guide learning toward condition-relevant interactions, enabling the model to better capture reaction patterns for accurate condition prediction. Experiments on benchmark datasets show that TRACE achieves state-of-the-art performance across multiple condition types. The integration of transformation-aware refinement leads to improvements in prediction accuracy and generalization, while maintaining robust performance in challenging and realistic synthesis planning scenarios. 

# Requirements
```bash
pip install torch==1.13.1+cu116 torchvision==0.14.1+cu116 torchaudio==0.13.1+cu116 \
    -f https://download.pytorch.org/whl/torch_stable.html
pip install torch-scatter==2.1.1+pt113cu116 -f https://data.pyg.org/whl/torch-1.13.1+cu116.html
pip install dgl-cu116==0.9.1.post1 -f https://data.dgl.ai/wheels/repo.html
pip install dgllife==0.3.2
pip install rdkit==2022.9.3
```

# Project Structure
```text
.
├── data
│   └── USPTO_condition_final
│       ├── USPTO_condition.csv
│       ├── USPTO_condition_weaksupervised.jsonl
│       └── condition_split_5_dict_final.json
├── model
│   └── model.py
├── utils
│   └── loss_utils.py
├── checkpoint
│   └── best_model.pth
├── output
│   ├── error_analysis.csv
│   ├── inference_results.csv
│   └── topk_accuracy.csv
├── dataset.py
├── main.py
├── inference.py
├── api_infer.py
└── README.md
```


# Experiments

## Data Preparation

### USPTO Condition Dataset
We use the USPTO condition prediction benchmark curated by Parrot:
```bash
https://github.com/wangxr0526/Parrot
```
The dataset contains reaction SMILES and corresponding reaction condition labels, including catalysts, solvents, and reagents.


### Atom-mapping Tool
Atom-mapped reactions are required to construct transformation-aware reaction graphs.
We use RXNMapper for atom mapping:
```bash
https://github.com/rxn4chemistry/rxnmapper/tree/main
```

### Reaction Center Annotation
Reaction center information is used as mechanism-inspired supervision or regularization.
We follow the reaction center extraction strategy from GLN:
```
https://github.com/Hanjun-Dai/GLN
```
The processed dataset should contain the following information:
```
canonical_rxn
rxn_smi
core
core_edits
lg_edits
catalyst1
solvent1
solvent2
reagent1
reagent2
dataset
```
where `canonical_rxn` is used for reaction-level matching, `rxn_smi` denotes the atom-mapped reaction SMILES, and `core/core_edits/lg_edits` provide reaction center annotations.


## Model Training
To train TRACE, run:
```bash
CUDA_VISIBLE_DEVICES=0 python main.py
```
The model will load the processed reaction data, construct reaction graphs, and train condition-specific prediction heads.

## Model Inference
To perform inference with a trained model, run:
```bash
CUDA_VISIBLE_DEVICES=0 python inference.py
```
The inference script predicts reaction conditions for input reactions, including catalysts, solvents, and reagents.


# Reproducibility

## Data

The processed data can be downloaded from Google Drive:

```text
https://drive.google.com/file/d/1tY1mI7-djV6yO0u3Ax6hjmxKm47hSguU/view?usp=drive_link
````

The downloaded archive directly contains the `data/` directory. After downloading, please extract it to the project root directory:

```bash
tar -xzvf data.tar.gz
```

After extraction, the expected directory structure is:

```text
data/
└── USPTO_condition_final
    ├── USPTO_condition.csv
    ├── USPTO_condition_weaksupervised.jsonl
    └── condition_split_5_dict_final.json
```

## Checkpoint

The trained TRACE checkpoint can be downloaded from Google Drive:

```text
https://drive.google.com/file/d/1dBoE8KrsEqiNJ7n_N2bJ-OXeUyKiwTLR/view?usp=drive_link
```

The downloaded archive directly contains the `checkpoint/` directory. After downloading, please extract it to the project root directory:

```bash
tar -xzvf checkpoint.tar.gz
```

After extraction, the expected checkpoint structure is:

```text
checkpoint/
└── best_model.pth
```


# Acknowledgement
The USPTO-Condition benchmark is based on reaction data originally extracted and published by Daniel Lowe. We sincerely thank the authors of Parrot, RXNMapper, and GLN for making their datasets and tools publicly available.
