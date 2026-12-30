#!/usr/bin/env python3

#===============================================================================
## DESCRIPTION -----------------------------------------------------------------
#===============================================================================
# Script used to perform machine learning analysis of mouse RNA-seq data
# (Nfil3 WT vs KO in HSC, MPP, LMPP and ALP populations)
#
# Load counts and sample sheet
# Filter low expressed genes and apply log2(CPM+1) transformation
# Apply quantile normalization (exploratory analysis only)
# Perform unsupervised analysis using PCA, UMAP and K-Means
# Classify WT vs KO using Decision Trees and ensemble models
# Evaluate cell identity of KO samples with a Random Forest trained on WT
#
# Data are not publicly available



#===============================================================================
## SETUP -----------------------------------------------------------------------
#===============================================================================

from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier,
                              ExtraTreesClassifier, RandomForestClassifier,
                              VotingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix,
                             roc_auc_score, roc_curve, silhouette_score)
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, plot_tree

warnings.filterwarnings('ignore')
sns.set_theme(style='whitegrid')

################################################################################
#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ PROJECT INFO ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
################################################################################

PATH         = Path('.')
RAW_FILE     = PATH / 'Data' / 'Table_Raw.txt'
SAMPLE_SHEET = PATH / 'Data' / 'SampleSheet_Bulk_RNA.csv'

RANDOM_STATE  = 2024
CPM_THRESHOLD = 1.0
CPM_FRACTION  = 0.10
CELL_TYPES    = ['HSC', 'MPP', 'LMPP', 'ALP']
NFIL3_ID      = 'ENSMUSG00000056749'
VERSIONS      = ['without QT', 'with QT']

################################################################################
#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
################################################################################

# Create required directories
PATH_FIG  = PATH / 'Figures'
PATH_SAVE = PATH / 'Saves'
PATH_FIG.mkdir(exist_ok=True)
PATH_SAVE.mkdir(exist_ok=True)



#===============================================================================
## CUSTOM FUNCTIONS ------------------------------------------------------------
#===============================================================================

# Quantile normalization between samples (rows = samples, columns = genes)
def quantile_normalize(matrix):
    values     = matrix.to_numpy(dtype=float)
    reference  = np.sort(values, axis=1).mean(axis=0)
    normalized = np.empty_like(values)

    for i, row in enumerate(values):
        order      = np.argsort(row, kind='mergesort')
        sorted_row = row[order]
        new_sorted = np.empty(len(row))
        # Tied values receive the mean of the reference quantiles they cover
        start = 0
        while start < len(row):
            end = start + 1
            while end < len(row) and sorted_row[end] == sorted_row[start]:
                end += 1
            new_sorted[start:end] = reference[start:end].mean()
            start = end
        normalized[i, order] = new_sorted

    return pd.DataFrame(normalized, index=matrix.index, columns=matrix.columns)


# Build a pipeline, QuantileTransformer being fitted on training data only
def build_pipe(estimator, version, n_train, random_state):
    steps = []
    if version == 'with QT':
        steps.append(('quantile', QuantileTransformer(
            n_quantiles=max(2, min(100, int(n_train))),
            output_distribution='normal',
            subsample=10**9,
            random_state=random_state)))
    steps.append(('model', clone(estimator)))
    return Pipeline(steps)



#===============================================================================
## READING FILES ---------------------------------------------------------------
#===============================================================================

# Read count table (genes x samples) and transpose it
raw = pd.read_csv(RAW_FILE, sep=r'\s+', index_col=0, engine='python',
                  on_bad_lines='skip')
raw.index   = raw.index.astype(str)
raw.columns = raw.columns.astype(str)
counts      = raw.T.copy()

# Read metadata sample sheet
meta              = pd.read_csv(SAMPLE_SHEET)
meta['cell_type'] = meta['CellType'].astype(str).str.split('_').str[0]
meta['genotype']  = meta['CellType'].apply(
    lambda x: 'WT' if '_WT' in str(x) else ('KO' if '_KO' in str(x) else 'other'))
meta              = meta.set_index('SampleName')

# Check that both files contain the same samples
if meta.index.duplicated().any() or set(counts.index) != set(meta.index):
    raise ValueError('Sample names do not match between counts and sample sheet')
meta = meta.loc[counts.index]



#===============================================================================
## FILTERING & QUALITY CONTROL -------------------------------------------------
#===============================================================================

# Remove low expressed genes
cpm         = counts.div(counts.sum(axis=1), axis=0) * 1e6
min_samples = min(len(counts), max(2, int(np.ceil(CPM_FRACTION * len(counts)))))
keep        = (cpm > CPM_THRESHOLD).sum(axis=0) >= min_samples
print(f'Genes: {counts.shape[1]} -> {keep.sum()}')
print(f'Nfil3 kept after filtering: {NFIL3_ID in counts.columns[keep]}')
counts      = counts.loc[:, keep].copy()

df        = meta[['cell_type', 'genotype', 'Batch']].join(counts)
gene_cols = counts.columns.tolist()
print(pd.crosstab(df['cell_type'], df['genotype'], margins=True))

# Plot library size
plt.figure(figsize=(12, 5))
plt.bar(counts.index, counts.sum(axis=1))
plt.xticks(rotation=90, fontsize=7)
plt.ylabel('Total counts')
plt.title('Library size per sample')
plt.savefig(f'{PATH_FIG}/Library_size.png',
            dpi=100, bbox_inches='tight')
plt.show()
plt.close()



#===============================================================================
## NORMALIZATION ---------------------------------------------------------------
#===============================================================================

logcpm    = np.log2(counts.div(counts.sum(axis=1), axis=0) * 1e6 + 1)
logcpm_qn = quantile_normalize(logcpm)
logcpm_z  = pd.DataFrame(StandardScaler().fit_transform(logcpm),
                         index=logcpm.index, columns=logcpm.columns)

# Distribution before and after quantile normalization
order      = df.sort_values(['cell_type', 'genotype']).index
cell_types = sorted(df['cell_type'].unique())
palette    = dict(zip(cell_types, sns.color_palette('tab10', len(cell_types))))
colors     = [palette[df.loc[s, 'cell_type']] for s in order]
is_ko      = [df.loc[s, 'genotype'] == 'KO' for s in order]

fig, axes = plt.subplots(2, 2, figsize=(18, 10))

for ax, data, title in [(axes[0, 0], logcpm, 'Before quantile normalization'),
                        (axes[0, 1], logcpm_qn, 'After quantile normalization')]:
    bp = ax.boxplot([data.loc[s].values for s in order],
                    showfliers=False, patch_artist=True)
    for patch, color, ko in zip(bp['boxes'], colors, is_ko):
        patch.set_facecolor(color)
        if ko:
            patch.set_hatch('//')
    ax.set_xticks(range(1, len(order) + 1))
    ax.set_xticklabels(order, rotation=90, fontsize=6)
    ax.set_ylabel('log2(CPM + 1)')
    ax.set_title(title)

for ax, data in [(axes[1, 0], logcpm), (axes[1, 1], logcpm_qn)]:
    for sample, color, ko in zip(order, colors, is_ko):
        sns.kdeplot(data.loc[sample].values, ax=ax, color=color, linewidth=1,
                    alpha=0.6, linestyle='--' if ko else '-')
    ax.set_xlabel('log2(CPM + 1)')
    ax.set_ylabel('Density')

handles  = [plt.Line2D([0], [0], color=palette[c], lw=4, label=c)
            for c in cell_types]
handles += [plt.Line2D([0], [0], color='gray', ls='-', label='WT'),
            plt.Line2D([0], [0], color='gray', ls='--', label='KO (hatched)')]
fig.legend(handles=handles, loc='center right')
plt.tight_layout(rect=[0, 0, 0.9, 1])
plt.savefig(f'{PATH_FIG}/Distrib_QuantileNorm.png',
            dpi=100, bbox_inches='tight')
plt.show()
plt.close()

# Most variable gene in the three spaces
example_gene = logcpm.var(axis=0).idxmax()
fig, axes    = plt.subplots(1, 3, figsize=(16, 4))
for ax, matrix, label in zip(axes, [logcpm, logcpm_qn, logcpm_z],
                             ['log2(CPM + 1)', 'Quantile normalized',
                              'StandardScaler']):
    sns.histplot(matrix[example_gene], kde=True, ax=ax, color='steelblue')
    ax.set_title(label)
plt.tight_layout()
plt.savefig(f'{PATH_FIG}/Example_gene.png',
            dpi=100, bbox_inches='tight')
plt.show()
plt.close()

# Sample correlation heatmap
plt.figure(figsize=(12, 10))
sns.heatmap(logcpm.loc[order].T.corr(), cmap='RdYlGn', center=0,
            xticklabels=True, yticklabels=True)
plt.xticks(fontsize=6)
plt.yticks(fontsize=6)
plt.title('Sample correlation')
plt.savefig(f'{PATH_FIG}/Correlation_heatmap.png',
            dpi=100, bbox_inches='tight')
plt.show()
plt.close()



#===============================================================================
## UNSUPERVISED ANALYSIS -------------------------------------------------------
#===============================================================================

def plot_before_after(before, after, labels_before, labels_after, variable, name):
    values     = df[variable].astype(str)
    categories = sorted(values.unique())
    colmap     = dict(zip(categories,
                          sns.color_palette('tab10', len(categories))))
    fig, axes  = plt.subplots(1, 2, figsize=(14, 5.5))
    for ax, coords, labels, title in [
        (axes[0], before, labels_before, 'Before quantile normalization'),
        (axes[1], after, labels_after, 'After quantile normalization')]:
        for cat in categories:
            mask = (values == cat).values
            ax.scatter(coords.iloc[mask, 0], coords.iloc[mask, 1],
                       label=cat, color=colmap[cat], alpha=0.85, s=45)
        ax.set_xlabel(labels[0])
        ax.set_ylabel(labels[1])
        ax.set_title(title)
    axes[1].legend(title=variable, bbox_to_anchor=(1.02, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(f'{PATH_FIG}/{name}_{variable}.png',
                dpi=100, bbox_inches='tight')
    plt.show()
    plt.close()


## PCA - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
def run_pca(matrix):
    pca    = PCA(n_components=2, random_state=RANDOM_STATE)
    scores = pd.DataFrame(pca.fit_transform(matrix), index=df.index,
                          columns=['PC1', 'PC2'])
    labels = [f'PC{i + 1} ({v * 100:.1f} %)'
              for i, v in enumerate(pca.explained_variance_ratio_)]
    return scores, labels


pca_before, pca_lab_before = run_pca(logcpm)
pca_after, pca_lab_after   = run_pca(logcpm_qn)

for variable in ['cell_type', 'genotype', 'Batch']:
    plot_before_after(pca_before, pca_after, pca_lab_before, pca_lab_after,
                      variable, 'PCA')

# Check batch distribution
print(pd.crosstab(df['cell_type'], df['Batch']))
print(pd.crosstab(df['genotype'], df['Batch']))


## UMAP (requires umap-learn)  - - - - - - - - - - - - - - - - - - - - - - - - -
try:
    import umap

    def run_umap(matrix):
        reducer = umap.UMAP(n_neighbors=min(15, len(df) - 1),
                            random_state=RANDOM_STATE)
        return pd.DataFrame(reducer.fit_transform(matrix), index=df.index,
                            columns=['UMAP1', 'UMAP2'])

    umap_before, umap_after = run_umap(logcpm), run_umap(logcpm_qn)
    for variable in ['cell_type', 'genotype', 'Batch']:
        plot_before_after(umap_before, umap_after, ['UMAP1', 'UMAP2'],
                          ['UMAP1', 'UMAP2'], variable, 'UMAP')
except ImportError:
    print('UMAP skipped: install umap-learn')


## K-MEANS - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
k_values          = list(range(2, min(10, len(df) - 1) + 1))
sse, silhouettes  = [], []
for k in k_values:
    km     = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE)
    labels = km.fit_predict(logcpm_qn)
    sse.append(km.inertia_)
    silhouettes.append(silhouette_score(logcpm_qn, labels))

for values, ylabel, name in [(sse, 'Inertia (SSE)', 'KMeans_elbow'),
                             (silhouettes, 'Silhouette score',
                              'KMeans_silhouette')]:
    plt.figure(figsize=(7, 4))
    plt.plot(k_values, values, marker='o')
    plt.xlabel('Number of clusters (k)')
    plt.ylabel(ylabel)
    plt.savefig(f'{PATH_FIG}/{name}.png',
                dpi=100, bbox_inches='tight')
    plt.show()
    plt.close()

best_k   = k_values[int(np.argmax(silhouettes))]
clusters = KMeans(n_clusters=best_k, n_init=20,
                  random_state=RANDOM_STATE).fit_predict(logcpm_qn)
print(pd.crosstab(df['cell_type'], clusters, colnames=['cluster']))
print(pd.crosstab(df['genotype'], clusters, colnames=['cluster']))

plt.figure(figsize=(8, 6))
points = plt.scatter(pca_after['PC1'], pca_after['PC2'], c=clusters,
                     cmap='viridis')
plt.colorbar(points, label='Cluster')
plt.xlabel(pca_lab_after[0])
plt.ylabel(pca_lab_after[1])
plt.title(f'K-Means (k={best_k}) on PCA')
plt.savefig(f'{PATH_FIG}/KMeans_PCA.png',
            dpi=100, bbox_inches='tight')
plt.show()
plt.close()



#===============================================================================
## WT / KO CLASSIFICATION - DECISION TREES -------------------------------------
#===============================================================================

df_wtko = df[df['genotype'].isin(['WT', 'KO'])]
X       = logcpm.loc[df_wtko.index, gene_cols]
y       = df_wtko['genotype'].astype(str)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y)


def make_tree(criterion):
    return DecisionTreeClassifier(criterion=criterion, max_depth=3,
                                  random_state=RANDOM_STATE,
                                  class_weight='balanced')


# Fit a model and return its performances
def evaluate(name, version, estimator):
    pipe = build_pipe(estimator, version, len(X_train), RANDOM_STATE).fit(X_train, y_train)
    pred = pipe.predict(X_test)
    print(f'\n{name} | {version}')
    print(pd.DataFrame(confusion_matrix(y_test, pred, labels=['KO', 'WT']),
                       index=['True KO', 'True WT'],
                       columns=['Pred KO', 'Pred WT']))
    scores = {'Model': name, 'Version': version,
              'Train accuracy': accuracy_score(y_train, pipe.predict(X_train)),
              'Test accuracy': accuracy_score(y_test, pred),
              'Balanced accuracy': balanced_accuracy_score(y_test, pred)}
    return pipe, scores


trees, rows = {}, []
for criterion in ['gini', 'entropy']:
    for version in VERSIONS:
        pipe, scores = evaluate(f'Tree_{criterion}', version,
                                make_tree(criterion))
        trees[(criterion, version)] = pipe
        rows.append(scores)
        if version == 'with QT':
            print(classification_report(y_test, pipe.predict(X_test),
                                        zero_division=0))

results_trees = pd.DataFrame(rows)
print(results_trees.round(3).to_string(index=False))
# = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =
results_trees.to_csv(f'{PATH_SAVE}/Results_DecisionTrees.txt',
                     sep='\t', index=False)
# = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =

# Plot Entropy trees
for version in VERSIONS:
    model = trees[('entropy', version)].named_steps['model']
    plt.figure(figsize=(18, 9))
    plot_tree(model, feature_names=list(X.columns),
              class_names=list(model.classes_), filled=True, rounded=True)
    plt.title(f'Decision Tree - Entropy - {version}')
    plt.savefig(f'{PATH_FIG}/Tree_entropy_{version.replace(" ", "_")}.png',
                dpi=100, bbox_inches='tight')
    plt.show()
    plt.close()

# ROC curves (positive class: WT)
y_binary = (y_test == 'WT').astype(int)
plt.figure(figsize=(7, 6))
for (criterion, version), pipe in trees.items():
    proba       = pipe.predict_proba(X_test)[:, list(pipe.classes_).index('WT')]
    fpr, tpr, _ = roc_curve(y_binary, proba)
    plt.plot(fpr, tpr, ls='-' if version == 'with QT' else '--',
             label=f'{criterion} | {version} '
                   f'(AUC = {roc_auc_score(y_binary, proba):.3f})')
plt.plot([0, 1], [0, 1], 'k:')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend(fontsize=8)
plt.savefig(f'{PATH_FIG}/ROC_DecisionTrees.png',
            dpi=100, bbox_inches='tight')
plt.show()
plt.close()

# Gene importance in Entropy trees
importance = {}
fig, axes  = plt.subplots(1, 2, figsize=(14, 5), sharex=True)
for ax, version in zip(axes, VERSIONS):
    model = trees[('entropy', version)].named_steps['model']
    table = pd.DataFrame({'feature': X.columns,
                          'importance': model.feature_importances_})
    table = table[table['importance'] > 0]
    table = table.sort_values('importance', ascending=False)
    importance[version] = table
    # = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =
    table.to_csv(f'{PATH_SAVE}/Importance_tree_{version.replace(" ", "_")}.txt',
                 sep='\t', index=False)
    # = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =
    sns.barplot(data=table.head(10), x='importance', y='feature',
                color='steelblue', ax=ax)
    ax.set_title(f'Entropy ({version})')
plt.tight_layout()
plt.savefig(f'{PATH_FIG}/Importance_DecisionTrees.png',
            dpi=100, bbox_inches='tight')
plt.show()
plt.close()

# Effect of QuantileTransformer on the best gene
best_gene  = importance['with QT'].iloc[0]['feature']
qt_step    = trees[('entropy', 'with QT')].named_steps['quantile']
X_train_qt = qt_step.transform(X_train)
gene_idx   = list(X_train.columns).index(best_gene)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, values, title in [
    (axes[0], X_train[best_gene].values, 'Before QT'),
    (axes[1], X_train_qt[:, gene_idx], 'After QT')]:
    for genotype, color in [('WT', 'tab:blue'), ('KO', 'tab:red')]:
        ax.hist(values[(y_train == genotype).values], bins=10, alpha=0.6,
                label=genotype, color=color)
    ax.set_title(title)
    ax.set_xlabel(best_gene)
    ax.legend()
plt.tight_layout()
plt.savefig(f'{PATH_FIG}/Best_gene_QT.png',
            dpi=100, bbox_inches='tight')
plt.show()
plt.close()


## REPEATED CROSS VALIDATION - - - - - - - - - - - - - - - - - - - - - - - - - -
repeated_cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10,
                                      random_state=RANDOM_STATE)


def run_repeated_cv(estimator, version, n_train):
    pipe = build_pipe(estimator, version, n_train, RANDOM_STATE)
    return cross_val_score(pipe, X_train, y_train, cv=repeated_cv,
                           scoring='balanced_accuracy', n_jobs=-1)


n_fold = len(X_train) - int(np.ceil(len(X_train) / 5))
cv_trees = pd.DataFrame([
    {'Version': v, 'CV mean': s.mean(), 'CV std': s.std()}
    for v in VERSIONS
    for s in [run_repeated_cv(make_tree('entropy'), v, n_fold)]])
print(cv_trees.round(3).to_string(index=False))
# = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =
cv_trees.to_csv(f'{PATH_SAVE}/CV_DecisionTree.txt',
                sep='\t', index=False)
# = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =

plt.figure(figsize=(7, 5))
sns.barplot(data=cv_trees, x='Version', y='CV mean')
plt.ylim(0, 1.05)
plt.ylabel('Balanced accuracy')
plt.savefig(f'{PATH_FIG}/CV_DecisionTree.png',
            dpi=100, bbox_inches='tight')
plt.show()
plt.close()



#===============================================================================
## ENSEMBLE MODELS -------------------------------------------------------------
#===============================================================================

estimators = {
    'Bagging': BaggingClassifier(
        estimator=DecisionTreeClassifier(random_state=RANDOM_STATE),
        n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1),
    'Random Forest': RandomForestClassifier(
        n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1,
        class_weight='balanced_subsample'),
    'Extra Trees': ExtraTreesClassifier(
        n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1,
        class_weight='balanced'),
    'AdaBoost': AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=1,
                                         random_state=RANDOM_STATE),
        n_estimators=50, random_state=RANDOM_STATE),
    'Voting': VotingClassifier(voting='soft', estimators=[
        ('tree', DecisionTreeClassifier(max_depth=3,
                                        random_state=RANDOM_STATE)),
        ('svm', SVC(probability=True, gamma='scale', class_weight='balanced',
                    random_state=RANDOM_STATE)),
        ('logistic', LogisticRegression(max_iter=3000, class_weight='balanced',
                                        solver='liblinear',
                                        random_state=RANDOM_STATE))])
}

models, rows = {}, []
for name, estimator in estimators.items():
    for version in VERSIONS:
        models[(name, version)], scores = evaluate(name, version, estimator)
        rows.append(scores)

results_ensemble = pd.DataFrame(rows)
print(results_ensemble.round(3).to_string(index=False))
# = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =
results_ensemble.to_csv(f'{PATH_SAVE}/Results_Ensemble.txt',
                        sep='\t', index=False)
# = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =

# Plot train and test accuracy
fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
for ax, col in zip(axes, ['Train accuracy', 'Test accuracy']):
    sns.barplot(data=results_ensemble, x='Model', y=col, hue='Version', ax=ax)
    ax.set_ylim(0, 1.05)
    ax.set_title(col)
    ax.tick_params(axis='x', rotation=30)
plt.tight_layout()
plt.savefig(f'{PATH_FIG}/Accuracy_Ensemble.png',
            dpi=100, bbox_inches='tight')
plt.show()
plt.close()


## PERMUTATION IMPORTANCE  - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Top 50 candidate genes are selected on train, then permuted on test
def permutation_table(pipe, top_n=50, repeats=5):
    model    = pipe.named_steps['model']
    X_test_t = pipe.named_steps['quantile'].transform(X_test)
    cols     = list(X_test.columns)
    ranking  = pd.Series(model.feature_importances_, index=cols)
    genes    = ranking.sort_values(ascending=False).head(top_n).index
    baseline = balanced_accuracy_score(y_test, model.predict(X_test_t))
    rng      = np.random.RandomState(RANDOM_STATE)
    rows     = []
    for gene in genes:
        j        = cols.index(gene)
        original = X_test_t[:, j].copy()
        drops    = []
        for _ in range(repeats):
            X_test_t[:, j] = rng.permutation(original)
            drops.append(baseline - balanced_accuracy_score(
                y_test, model.predict(X_test_t)))
        X_test_t[:, j] = original
        rows.append({'feature': gene,
                     'importance_mean': np.mean(drops),
                     'importance_std': np.std(drops, ddof=1)})
    return pd.DataFrame(rows).sort_values('importance_mean', ascending=False)


top_genes = []
for name in ['Random Forest', 'Extra Trees']:
    table = permutation_table(models[(name, 'with QT')])
    # = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =
    table.to_csv(f'{PATH_SAVE}/Permutation_{name.replace(" ", "_")}.txt',
                 sep='\t', index=False)
    # = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =
    print(f'\n{name}\n{table.head(10).to_string(index=False)}')
    top_genes.append(set(table.head(10)['feature']))
print('Common Top 10 genes:', sorted(set.intersection(*top_genes)))


## STRATIFIED CROSS VALIDATION - - - - - - - - - - - - - - - - - - - - - - - - -
X_all    = pd.concat([X_train, X_test])
y_all    = pd.concat([y_train, y_test])
n_splits = min(5, int(y_all.value_counts().min()))
cv       = StratifiedKFold(n_splits=n_splits, shuffle=True,
                           random_state=RANDOM_STATE)
n_fold   = len(X_all) - int(np.ceil(len(X_all) / n_splits))

rows = []
for name, estimator in estimators.items():
    for version in VERSIONS:
        s = cross_val_score(build_pipe(estimator, version, n_fold, RANDOM_STATE),
                            X_all, y_all, cv=cv, scoring='balanced_accuracy')
        rows.append({'Model': name, 'Version': version,
                     'CV mean': s.mean(), 'CV std': s.std()})
cv_ensemble = pd.DataFrame(rows)
print(cv_ensemble.round(3).to_string(index=False))
# = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =
cv_ensemble.to_csv(f'{PATH_SAVE}/CV_Ensemble.txt',
                   sep='\t', index=False)
# = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =

plt.figure(figsize=(10, 5))
sns.barplot(data=cv_ensemble, x='Model', y='CV mean', hue='Version')
plt.ylim(0, 1.05)
plt.ylabel('Balanced accuracy')
plt.xticks(rotation=30, ha='right')
plt.savefig(f'{PATH_FIG}/CV_Ensemble.png',
            dpi=100, bbox_inches='tight')
plt.show()
plt.close()


## TUNING MAX_FEATURES - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
for name in ['Random Forest', 'Extra Trees']:
    for max_features in ['sqrt', 0.3]:
        model = clone(estimators[name]).set_params(max_features=max_features)
        s     = run_repeated_cv(model, 'without QT', len(X_train))
        print(f'{name} | {max_features}: {s.mean():.3f} +/- {s.std():.3f}')


## FINAL MODEL COMPARISON  - - - - - - - - - - - - - - - - - - - - - - - - - - -
rows = []
for name, estimator in estimators.items():
    model = clone(estimator)
    if name in ['Random Forest', 'Extra Trees']:
        model.set_params(max_features=0.3)
    for version in VERSIONS:
        s = run_repeated_cv(model, version, len(X_train))
        rows.append({'Model': name, 'Version': version,
                     'CV mean': s.mean(), 'CV std': s.std()})

final_table = pd.DataFrame(rows)
print(final_table.sort_values('CV mean', ascending=False)
      .round(3).to_string(index=False))
# = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =
final_table.to_csv(f'{PATH_SAVE}/CV_Final.txt',
                   sep='\t', index=False)
# = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =

x, width = np.arange(len(estimators)), 0.35
fig, ax  = plt.subplots(figsize=(10, 6))
for offset, version in zip([-width / 2, width / 2], VERSIONS):
    sub = final_table[final_table['Version'] == version]
    ax.bar(x + offset, sub['CV mean'], width, yerr=sub['CV std'], capsize=5,
           label=version)
ax.set_xticks(x)
ax.set_xticklabels(list(estimators))
ax.set_ylim(0, 1.1)
ax.set_ylabel('Balanced accuracy')
ax.legend()
plt.savefig(f'{PATH_FIG}/CV_Final.png',
            dpi=100, bbox_inches='tight')
plt.show()
plt.close()



#===============================================================================
## CELL IDENTITY ANALYSIS ------------------------------------------------------
#===============================================================================

in_types = df['cell_type'].isin(CELL_TYPES)
wt_mask  = (df['genotype'] == 'WT') & in_types
ko_mask  = (df['genotype'] == 'KO') & in_types

X_wt, y_wt = logcpm.loc[wt_mask, gene_cols], df.loc[wt_mask, 'cell_type']
X_ko, y_ko = logcpm.loc[ko_mask, gene_cols], df.loc[ko_mask, 'cell_type']


def build_rf(n_estimators, n_train):
    rf = RandomForestClassifier(
        n_estimators=n_estimators, random_state=RANDOM_STATE, n_jobs=-1,
        class_weight='balanced_subsample')
    return build_pipe(rf, 'with QT', n_train, RANDOM_STATE)


# Probability given to the annotated cell type of each sample
def annotated_proba(pipe, X, observed):
    classes = list(pipe.classes_)
    proba   = pipe.predict_proba(X)
    return np.array([proba[i, classes.index(o)] if o in classes else np.nan
                     for i, o in enumerate(observed)])


## VALIDATION ON UNSEEN WT - - - - - - - - - - - - - - - - - - - - - - - - - - -
X_fit, X_valid, y_fit, y_valid = train_test_split(
    X_wt, y_wt, test_size=0.25, random_state=RANDOM_STATE, stratify=y_wt)
identity = build_rf(500, len(X_fit)).fit(X_fit, y_fit)
print(classification_report(y_valid, identity.predict(X_valid),
                            zero_division=0))
wt_valid = pd.DataFrame({
    'cell_type': y_valid.values,
    'proba': annotated_proba(identity, X_valid, y_valid.values)})

n_splits = min(5, int(y_wt.value_counts().min()))
wt_cv    = StratifiedKFold(n_splits=n_splits, shuffle=True,
                           random_state=RANDOM_STATE)
n_fold   = len(X_wt) - int(np.ceil(len(X_wt) / n_splits))
s        = cross_val_score(build_rf(300, n_fold), X_wt, y_wt, cv=wt_cv,
                           scoring='balanced_accuracy')
print(f'WT CV balanced accuracy: {s.mean():.3f} +/- {s.std():.3f}')


## APPLY WT MODEL TO KO SAMPLES  - - - - - - - - - - - - - - - - - - - - - - - -
identity = build_rf(500, len(X_wt)).fit(X_wt, y_wt)
ko_pred  = identity.predict(X_ko)

ko_results = pd.DataFrame({
    'observed': y_ko,
    'predicted': ko_pred,
    'proba': annotated_proba(identity, X_ko, y_ko.values)}, index=X_ko.index)
ko_results['mismatch'] = ko_results['observed'] != ko_results['predicted']
print(ko_results.round(3).to_string())
print(classification_report(y_ko, ko_pred, zero_division=0))
print(ko_results.groupby('observed')['mismatch'].mean())
print(ko_results.groupby('observed')['proba'].agg(['mean', 'std', 'min']))
print(wt_valid.groupby('cell_type')['proba'].agg(['mean', 'count']))
# = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =
ko_results.to_csv(f'{PATH_SAVE}/KO_identity_predictions.txt',
                  sep='\t')
# = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =

# Plot probability of the annotated type (KO: dots, unseen WT: diamonds)
types = [t for t in CELL_TYPES if t in set(y_ko)]
fig, ax = plt.subplots(figsize=(8, 5))
sns.barplot(data=ko_results, x='observed', y='proba', order=types,
            palette='tab10', errorbar=None, alpha=0.6, ax=ax)
sns.stripplot(data=ko_results, x='observed', y='proba', order=types,
              color='black', size=6, jitter=0.15, ax=ax)
sns.stripplot(data=wt_valid, x='cell_type', y='proba', order=types,
              color='white', edgecolor='black', linewidth=1.2, marker='D',
              size=7, jitter=0.0, ax=ax)
ax.axhline(0.5, color='gray', ls='--', lw=1)
ax.set_ylim(0, 1.05)
ax.set_xlabel('Annotated cell type')
ax.set_ylabel('Probability of annotated type')
plt.savefig(f'{PATH_FIG}/KO_identity_proba.png',
            dpi=100, bbox_inches='tight')
plt.show()
plt.close()

# Confusion matrix of KO samples
labels = [t for t in CELL_TYPES if t in set(y_ko) | set(ko_pred)]
cm_ko  = pd.DataFrame(confusion_matrix(y_ko, ko_pred, labels=labels),
                      index=labels, columns=labels)
plt.figure(figsize=(6, 4.5))
sns.heatmap(cm_ko, annot=True, fmt='d', cmap='Blues', cbar=False)
plt.xlabel('Predicted')
plt.ylabel('Annotated')
plt.savefig(f'{PATH_FIG}/KO_confusion_matrix.png',
            dpi=100, bbox_inches='tight')
plt.show()
plt.close()

# Mean probability of each class for KO samples
prob = pd.DataFrame(identity.predict_proba(X_ko), index=X_ko.index,
                    columns=identity.classes_)
prob = prob.groupby(y_ko).mean()
prob = prob.loc[types, [t for t in CELL_TYPES if t in prob.columns]]
# = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =
prob.to_csv(f'{PATH_SAVE}/KO_mean_probabilities.txt',
            sep='\t')
# = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =
plt.figure(figsize=(6.5, 4.5))
sns.heatmap(prob, annot=True, fmt='.2f', cmap='YlGnBu', vmin=0, vmax=1)
plt.xlabel('Predicted cell type')
plt.ylabel('Annotated cell type (KO)')
plt.savefig(f'{PATH_FIG}/KO_mean_probabilities.png',
            dpi=100, bbox_inches='tight')
plt.show()
plt.close()
