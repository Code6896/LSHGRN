# LSHGRN

**LSHGRN: A Large Language Model Semantic Enhancement and Cross-Modal Uncertainty-Aware Alignment Method for Single-Cell Gene Regulatory Network Inference**

LSHGRN is a graph-learning framework for inferring transcription factor (TF)–target gene regulatory relationships from single-cell RNA sequencing (scRNA-seq) data. It combines expression-driven graph learning with gene-level semantic knowledge extracted from pretrained single-cell models.

## Overview

LSHGRN contains three main components:

1. **Large-model-guided variational graph inference.** Gene semantic embeddings define a prior distribution over graph structures, while gene expression features define the posterior distribution. Differentiable sampling introduces high-confidence candidate connections and allows the initial graph to be refined during training.
2. **Semantic-driven node-specific feature modulation.** Gene-level semantic priors generate node-specific modulation coefficients, enabling shared graph transformations to preserve functional differences among genes.
3. **Heteroscedastic uncertainty-aware cross-modal alignment.** Gene-level uncertainty adaptively controls the alignment between expression-driven graph representations and semantic representations, reducing the influence of noisy or poorly mapped semantic information.

The model was evaluated across seven cell types, four benchmark/reference networks, and two gene-set scales (`TFs+500` and `TFs+1000`), covering 44 experimental settings.

## Requirements

The LSHGRN training code was developed with the following environment:

```text
Python          3.7.3
PyTorch         1.9.1
scikit-learn    1.0.2
NumPy           1.19.3
pandas          1.2.4
SciPy           1.7.3
```

A compatible environment can be created as follows:

```bash
conda create -n lshgrn python=3.7.3
conda activate lshgrn
pip install torch==1.9.1 scikit-learn==1.0.2 numpy==1.19.3 pandas==1.2.4 scipy==1.7.3
```

The pretrained-model toolchain may require a newer and model-specific environment. It is therefore recommended to extract the semantic embeddings in a separate environment and then use the saved embedding matrices for LSHGRN training.

## Data

### scRNA-seq datasets

The seven cell types used in the experiments were obtained from five Gene Expression Omnibus (GEO) studies.

| GEO accession | Cell type(s) | Species | Link |
|---|---|---|---|
| GSE75748 | hESC | Human | [GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE75748) |
| GSE81252 | hHEP | Human | [GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE81252) |
| GSE48968 | mDC | Mouse | [GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE48968) |
| GSE98664 | mESC | Mouse | [GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE98664) |
| GSE81682 | mHSC-E, mHSC-GM, and mHSC-L | Mouse | [GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE81682) |

The processed scRNA-seq datasets and the four benchmark/reference networks are available from [Zenodo](https://doi.org/10.5281/zenodo.3378975).

### Recommended directory structure

```text
project_root/
├── Dataset/
│   └── Benchmark Dataset/
│       ├── Lofgof Dataset/
│       │   └── mESC/
│       │       ├── TFs+500/
│       │       └── TFs+1000/
│       ├── Non-Specific Dataset/
│       │   └── {hESC,hHEP,mDC,mESC,mHSC-E,mHSC-GM,mHSC-L}/
│       │       ├── TFs+500/
│       │       └── TFs+1000/
│       ├── Specific Dataset/
│       │   └── {hESC,hHEP,mDC,mESC,mHSC-E,mHSC-GM,mHSC-L}/
│       │       ├── TFs+500/
│       │       └── TFs+1000/
│       └── STRING Dataset/
│           └── {hESC,hHEP,mDC,mESC,mHSC-E,mHSC-GM,mHSC-L}/
│               ├── TFs+500/
│               └── TFs+1000/
├── Lofgof/
├── Non-Specific/
├── Specific/
└── STRING/
    └── <cell_type> <scale>/
        ├── Train_set.csv
        ├── Validation_set.csv
        └── Test_set.csv
```

Each `TFs+500` or `TFs+1000` directory under `Benchmark Dataset` should contain `BL--ExpressionData.csv`, `BL--network.csv`, `Label.csv`, `Target.csv`, and `TF.csv`. The LOF/GOF benchmark is available only for mESC in the benchmark collection, which results in 44 rather than 56 experimental settings.

## Pretrained Models and Semantic Embeddings

Large checkpoint files and the upstream pretrained-model implementation are not redistributed in this repository. Download the appropriate pretrained model separately and follow its license and usage requirements.

| Data | Pretrained model | Resource |
|---|---|---|
| Human datasets (`hESC`, `hHEP`) | Geneformer | [Hugging Face model repository](https://huggingface.co/ctheodoris/Geneformer) |
| Mouse datasets (`mDC`, `mESC`, `mHSC-*`) | Mouse-Geneformer | [Official repository and trained checkpoints](https://github.com/machine-perception-robotics-group/Mouse-Geneformer#trained-model) |
| Mouse pretraining corpus | Mouse-Genecorpus-20M | [Hugging Face dataset repository](https://huggingface.co/datasets/MPRG/Mouse-Genecorpus-20M) |

The Mouse-Genecorpus-20M link provides the pretraining corpus, not a trained checkpoint. The official Mouse-Geneformer project page provides the released model checkpoints.

## Running LSHGRN

1. Select the benchmark network, cell type, and gene-set scale.
2. Confirm that the expression matrix, initial network, TF list, target list, labels, and train/validation/test splits are available in the expected directories.
3. Generate or provide the gene semantic embedding matrix described above.
5. Run the corresponding training entry script from the project root.

The reported AUROC and AUPRC values in the paper are averages over 10 independent runs. For comparable results, retain the released data splits and report the mean performance across the same number of runs.

## Outputs

Depending on the experiment configuration, LSHGRN produces:

- AUROC and AUPRC evaluation results;

## Citation

If this repository is useful in your research, please cite the LSHGRN paper. The complete BibTeX record will be added after publication.

## Third-Party Resources

The scRNA-seq datasets, benchmark networks, pretrained-model code, model checkpoints, and pretraining corpora remain subject to the terms and licenses of their original providers. Please cite the corresponding GEO studies, benchmark dataset, Geneformer, and Mouse-Geneformer resources when they are used.
