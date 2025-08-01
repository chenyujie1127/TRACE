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

# Experiment

## Data Processing

### USPTO curated dataset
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
