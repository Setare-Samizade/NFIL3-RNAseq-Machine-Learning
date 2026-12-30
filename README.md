# NFIL3-RNAseq-Machine-Learning

Machine learning analysis of mouse RNA-seq data comparing Nfil3 wild-type (WT) and knock-out (KO) samples in HSC, MPP, LMPP and ALP populations.

**Authors:** Setare Samizade and Alireza Nasresfahani

## Workflow

1. Filtering of low expressed genes and log2(CPM + 1) transformation
2. Quantile normalization (exploratory analysis)
3. Unsupervised analysis: PCA, UMAP, K-Means
4. WT/KO classification with Decision Trees
5. Ensemble models: Bagging, Random Forest, Extra Trees, AdaBoost, Voting
6. Permutation importance and repeated cross-validation
7. Cell identity: Random Forest trained on WT samples, applied to KO samples

## Data

The data are not publicly available and are not included in this repository.

## Requirements

Python 3 with numpy, pandas, matplotlib, seaborn, scikit-learn and umap-learn.
