# Learning Transformation-Aware Graph Structures for Reaction Condition Prediction via Information Bottleneck Regularization

This is the framework of ReGraSP, a transformation-aware graph refinement model to enhance reaction condition prediction.

# Abstract

Predicting suitable reaction conditions is essential for chemical synthesis, as they directly affect yield, stereoselectivity, and transformation feasibility. However, accurate prediction remains challenging due to the intricate dependencies between structural changes and underlying reaction mechanisms. Existing methods primarily focus on molecular structures, overlooking the structural transformations that drive reactivity and guide condition selection. To address this, we propose \textbf{ReGraSP}, a transformation-aware graph refinement framework for reaction condition prediction. It jointly encodes reactants and products to construct reaction-specific graphs that reflect structural and electronic changes critical to reactivity. To better model atom-level interactions underlying chemical transformations, ReGraSP incorporates electron-aware features into a structure-aware encoder to model electron redistribution patterns during transformation. The enriched representations are used by the \textit{Dynamic Interaction Induction Module} to construct transformation-relevant graphs via variational edge selection. These graphs are further refined by the \textit{Mechanism-Regularized Graph Encoder}, which integrates the reaction center to guide learning toward reactive regions and produces final representations for condition prediction. Experiments on benchmark demonstrate that ReGraSP achieves state-of-the-art performance, with its induced interaction graphs supporting robust generalization and practical applicability in synthesis planning. 

# Requirements
```bash
pip install torch==1.13.1+cu116 torchvision==0.14.1+cu116 torchaudio==0.13.1+cu116 \
    -f https://download.pytorch.org/whl/torch_stable.html
pip install torch-scatter==2.1.1+pt113cu116 -f https://data.pyg.org/whl/torch-1.13.1+cu116.html
pip install dgl-cu116==0.9.1.post1 -f https://data.dgl.ai/wheels/repo.html
pip install dgllife==0.3.2
pip install rdkit==2022.9.3
```

# Experiment

## Data Processing

### USPTO curated datset
```bash
USPTO_Condition from Parrot: https://github.com/wangxr0526/Parrot
```

### Atom-mapping Tool
```bash
RXNMapper: https://github.com/rxn4chemistry/rxnmapper/tree/main
```

### Reaction center post proposing
```bash
GLN: https://github.com/Hanjun-Dai/GLN
```

## Model training
```bash
CUDA_VISIBLE_DEVICES=0 python main.py
```

## Model Inference
```bash
CUDA_VISIBLE_DEVICES=0 python inference.py
```

# Reproducibility

To reproduce the results of ReGraSP, we will release the checkpoints and guidelines on Google Drive.
All code and checkpoints will be made publicly available upon acceptance of the article.

# Acknowledgement
The benchmark datasets, USPTO-Condiiton, are subsets of data originally extracted and published by Daniel Lowe. We sincerely appreciate the authors for sharing their work.