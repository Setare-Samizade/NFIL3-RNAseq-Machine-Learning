# NFIL3-RNAseq-Machine-Learning
Machine learning analysis of RNA-seq data from Nfil3 WT and KO mouse hematopoietic populations (HSC, MPP, LMPP, ALP)

Code used to analyse mouse RNA-seq data comparing Nfil3 wild-type (WT) and knock-out (KO) samples in HSC, MPP, LMPP and ALP populations.

Authors: Setare Samizade and Alireza Nasresfahani

##Workflow
Filtering of low expressed genes and log2(CPM + 1) transformation
Quantile normalization (exploratory analysis)
Unsupervised analysis: PCA, UMAP, K-Means
WT/KO classification with Decision Trees
Ensemble models: Bagging, Random Forest, Extra Trees, AdaBoost, Voting
Permutation importance and repeated cross-validation
Cell identity: Random Forest trained on WT samples, applied to KO samples
Data

## Data

The data are not publicly available and are not included in this repository.

## Requirements

Python 3 with numpy, pandas, matplotlib, seaborn, scikit-learn and umap-learn.
