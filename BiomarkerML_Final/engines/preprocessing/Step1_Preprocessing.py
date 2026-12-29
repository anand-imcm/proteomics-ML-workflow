import argparse
import sys
import warnings
import random
import numpy as np
from pathlib import Path
from sklearn.utils.parallel import Parallel, delayed

import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
try:
    import seaborn as sns
except Exception:
    sns = None
from core.publication_utils import (
    BorutaProteinSelector,
    DEFAULT_RANDOM_STATE,
    classification_colors,
    configure_publication_plots,
    set_global_seed,
    task_run_context,
)
from core.adaptive_optuna import run_adaptive_study, tolerance_for_objective
from core.data_contracts import read_identity_csv, resolve_feature_roles
from core.classification_metrics import canonical_class_axis, encode_class_labels
from core.sample_feasibility import StructuralInfeasibility
from core.task_interfaces import validate_tabular_input

configure_publication_plots()

from sklearn.decomposition import PCA, KernelPCA
from sklearn.manifold import TSNE
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import ElasticNetCV
from sklearn.model_selection import KFold, cross_val_score
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.base import BaseEstimator, TransformerMixin

try:
    from umap import UMAP
except ModuleNotFoundError as exc:
    if exc.name != "umap":
        raise
    UMAP = None
import optuna
from optuna.samplers import TPESampler
from sklearn.exceptions import ConvergenceWarning
from matplotlib.colors import Normalize

def set_seed(seed: int = DEFAULT_RANDOM_STATE):
    random.seed(seed)
    np.random.seed(seed)

set_seed(DEFAULT_RANDOM_STATE)

warnings.filterwarnings("ignore", category=FutureWarning, message="use_inf_as_na option is no longer recommended")
warnings.filterwarnings("ignore", category=UserWarning, message="n_jobs value 1 overridden to 1 by setting random_state")


class OptionalEmbeddingUnavailable(ImportError):
    """An explicitly optional exploratory dependency is not installed."""


def _safe_umap_n_neighbors(data, n_neighbors: int) -> int:
    matrix = np.asarray(data)
    if matrix.ndim != 2 or not matrix.shape[1]:
        raise ValueError("UMAP requires a two-dimensional feature matrix.")
    if matrix.shape[0] < 3:
        raise StructuralInfeasibility("UMAP needs at least three samples for two neighbors.")
    return min(max(2, int(n_neighbors)), matrix.shape[0] - 1)


def _umap_initialization(data, n_neighbors: int) -> str:
    """Use deterministic non-spectral UMAP initialization to avoid disconnected-graph spectral warnings."""
    return "random"


def _build_umap(data, *, n_components: int, n_neighbors: int, min_dist: float, random_state: int):
    if UMAP is None:
        raise ImportError("UMAP requires the optional 'umap-learn' package.")
    safe_neighbors = _safe_umap_n_neighbors(data, n_neighbors)
    return UMAP(
        n_components=n_components,
        n_neighbors=safe_neighbors,
        min_dist=min_dist,
        random_state=random_state,
        init=_umap_initialization(data, safe_neighbors),
    )

def parse_arguments():
    parser = argparse.ArgumentParser(description="Generate exploratory embeddings or standalone protein feature-selection outputs.")
    parser.add_argument('--input', '--csv', '-i', dest='csv', type=str, help='Input CSV file.', required=True)
    parser.add_argument('-m', '--methods', type=str, nargs='+', choices=['pca', 'umap', 'tsne', 'kpca', 'pls', 'elasticnet', 'boruta'], help='Method name(s)', required=True)
    parser.add_argument('--prefix', '-p', type=str, help='Output prefix')
    parser.add_argument('--outdir', type=str, default='.', help='Base output directory.')
    parser.add_argument('--feature_selection', choices=['yes', 'no'], default='no', help='Accepted for CLI consistency; preprocessing methods are selected with --methods.')
    parser.add_argument('--jobs', type=int, default=1, help='Parallel workers.')
    parser.add_argument('--seed', type=int, default=DEFAULT_RANDOM_STATE, help='Random seed.')
    parser.add_argument('--task-type', choices=['classification', 'regression'], default=None)
    parser.add_argument('--label', default='Label', help='Target column in the input CSV.')
    parser.add_argument('--covariates', nargs='*', default=None)
    parser.add_argument('--categorical-covariates', nargs='*', default=None)
    parser.add_argument('-d', '--dimensions', type=int, help='Number of dimensions (for dimensionality reduction methods)', default=3)
    return parser.parse_args()

class UMAPEstimator(BaseEstimator, TransformerMixin):
    def __init__(self, n_components=3, n_neighbors=15, min_dist=0.1, random_state=DEFAULT_RANDOM_STATE):
        self.n_components = n_components
        self.n_neighbors = n_neighbors
        self.min_dist = min_dist
        self.random_state = random_state
        if UMAP is None:
            raise ImportError("UMAP requires the optional 'umap-learn' package.")
        self.umap_model = None

    def _model_for(self, X):
        return _build_umap(
            X,
            n_components=self.n_components,
            n_neighbors=self.n_neighbors,
            min_dist=self.min_dist,
            random_state=self.random_state,
        )

    def fit(self, X, y=None):
        self.umap_model = self._model_for(X)
        self.umap_model.fit(X)
        return self

    def transform(self, X):
        if self.umap_model is None:
            raise ValueError("UMAPEstimator must be fitted before transform.")
        return self.umap_model.transform(X)
    
    def fit_transform(self, X, y=None):
        self.umap_model = self._model_for(X)
        return self.umap_model.fit_transform(X)

def plot_pairplot(data, plot_prefix, labels, method, dims, label_type):
    dim_columns = [f"{method}{i+1}" for i in range(dims)]
    df = pd.DataFrame(data, columns=dim_columns)
    df['Label'] = np.asarray(labels)
    if label_type == "categorical":
        class_axis = getattr(labels, "attrs", {}).get("classification_class_axis")
        if class_axis is None:
            class_axis = canonical_class_axis(df["Label"].dropna())
        palette = classification_colors(class_axis)
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)
    if label_type == "categorical":
        df["Label"] = df["Label"].map(str)
        observed = set(df["Label"])
        if not observed.issubset(palette):
            raise ValueError("Exploratory labels do not match the run class axis.")
        hue_order = [label for label in palette if label in observed]

    if sns is None:
        fig, axes = plt.subplots(dims, dims, figsize=(12, 12), squeeze=False)
        for i, y_col in enumerate(dim_columns):
            for j, x_col in enumerate(dim_columns):
                ax = axes[i, j]
                if i < j:
                    ax.axis("off")
                elif i == j:
                    if label_type == "categorical" and hue_order:
                        ax.hist([df.loc[df["Label"].eq(label), x_col].to_numpy() for label in hue_order],
                                bins=25, stacked=True, color=[palette[label] for label in hue_order], alpha=.75)
                    else:
                        ax.hist(df[x_col], bins=25, color="#4C78A8", alpha=0.75)
                else:
                    if label_type == 'categorical':
                        for label in hue_order:
                            subset = df[df['Label'] == label]
                            ax.scatter(subset[x_col], subset[y_col], s=18, alpha=0.7, label=label, color=palette[label])
                    else:
                        ax.scatter(df[x_col], df[y_col], c=df['Label'], cmap='viridis', s=18, alpha=0.7)
                if i == dims - 1:
                    ax.set_xlabel(x_col)
                if j == 0 and i > 0:
                    ax.set_ylabel(y_col)
        fig.suptitle(f"Dimensions' view from {method.upper()}", fontsize=18, fontweight='bold')
        if label_type == "categorical" and hue_order:
            from matplotlib.lines import Line2D

            handles = [Line2D([], [], color=palette[label], marker="o", linestyle="none", label=label)
                       for label in hue_order]
            fig.legend(handles=handles, loc="lower center", ncol=min(4, len(handles)), frameon=False, title="Label")
            fig.tight_layout(rect=(0, min(.55, .065 + .025 * ((len(handles) - 1) // 4)), 1, .96))
        else:
            plt.tight_layout()
        plt.savefig(f"{plot_prefix}_{method}_result.png", bbox_inches='tight', dpi=300)
        plt.close(fig)
        return

    sns.set(style="white", palette="muted", context="talk", font_scale=2)
    
    if label_type == 'categorical':
        g = sns.PairGrid(df, vars=dim_columns, hue='Label', hue_order=hue_order, palette=palette, corner=True)
        g.map_lower(sns.scatterplot, s=40, edgecolor="w", linewidth=0.5)
        g.map_diag(sns.histplot, kde=True, fill=True, alpha=0.6)
        g.add_legend(fontsize=22, title_fontsize=24)
    else:
        g = sns.PairGrid(df, vars=dim_columns, corner=True)
        def scatter_continuous(x, y, **kwargs):
            idx = x.index
            plt.scatter(x, y, c=df.loc[idx, 'Label'], cmap='viridis', s=40, edgecolor="w", linewidth=0.5, alpha=0.6)
        g.map_lower(scatter_continuous)
        g.map_diag(sns.histplot, kde=True, fill=True, alpha=0.6)
        norm = Normalize(df['Label'].min(), df['Label'].max())
        sm = plt.cm.ScalarMappable(cmap="viridis", norm=norm)
        sm.set_array([])
        g.fig.subplots_adjust(right=0.92)
        cbar_ax = g.fig.add_axes([0.94, 0.15, 0.02, 0.7])
        g.fig.colorbar(sm, cax=cbar_ax, orientation="vertical", label="Label").ax.tick_params(labelsize=18)
        cbar_ax.set_ylabel("Label", fontsize=22)

    g.fig.set_size_inches(12, 12)
    plt.subplots_adjust(top=0.95, wspace=0.3, hspace=0.3)
    g.fig.suptitle(f"Dimensions' view from {method.upper()}", fontsize=30, fontweight='bold')

    if method == 'kpca':
        for ax in g.axes.flatten():
            if ax is not None:
                ax.ticklabel_format(style='sci', scilimits=(0,0))
                ax.xaxis.offsetText.set_visible(False)
                ax.yaxis.offsetText.set_visible(False)
                ax.set_xlabel(ax.get_xlabel().split('[')[0])
                ax.set_ylabel(ax.get_ylabel().split('[')[0])
    
    plt.savefig(f"{plot_prefix}_{method}_result.png", bbox_inches='tight', dpi=300)
    plt.close(g.fig)

def detect_label_type(labels, threshold=10):
    if labels.dtype == 'object':
        return 'categorical'
    elif pd.api.types.is_numeric_dtype(labels):
        unique_values = labels.nunique()
        if unique_values <= threshold:
            return 'categorical'
        else:
            return 'continuous'
    else:
        return 'categorical'


def _exploratory_result(values, columns, labels, sample_ids):
    matrix = np.asarray(values)
    if matrix.shape != (len(labels), len(columns)) or not np.isfinite(matrix).all():
        raise ValueError("Exploratory result has misaligned samples/features or non-finite coordinates.")
    if sample_ids is not None and len(sample_ids) != len(labels):
        raise ValueError("Exploratory result SampleID and target axes do not match.")
    result = pd.DataFrame(matrix, columns=columns)
    if sample_ids is not None:
        result["SampleID"] = np.asarray(sample_ids)
    result["Label"] = np.asarray(labels)
    return result


def perform_pca(data, out_prefix, labels, sample_ids, dims=3, random_state=DEFAULT_RANDOM_STATE, label_type='categorical'):
    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(data)
    dims = min(dims, *data_scaled.shape)
    pca = PCA(n_components=dims, svd_solver='full')
    pca_result = pca.fit_transform(data_scaled)
    df_result = _exploratory_result(pca_result, [f"PC{i+1}" for i in range(dims)], labels, sample_ids)
    plot_pairplot(pca_result, out_prefix, labels, "pca", dims, label_type)
    df_result.to_csv(f"{out_prefix}_pca_result.csv", index=False)
    explained_var = pca.explained_variance_ratio_
    print(f"PCA explained variance by component: {explained_var}")

def perform_umap(data, out_prefix, labels, sample_ids, dims=3, random_state=DEFAULT_RANDOM_STATE, label_type='categorical'):
    if len(data) < 3:
        raise StructuralInfeasibility("UMAP needs at least three samples for two neighbors.")
    if UMAP is None:
        raise OptionalEmbeddingUnavailable("UMAP requires the optional 'umap-learn' package.")
    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(data)
    n_samples = data_scaled.shape[0]
    max_neighbors = max(2, min(50, n_samples - 1))
    
    def objective(trial):
        n_neighbors = trial.suggest_int('n_neighbors', 2, max_neighbors)
        min_dist = trial.suggest_float('min_dist', 0.1, 0.9)
        umap_model = _build_umap(
            data_scaled,
            n_components=dims,
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            random_state=random_state,
        )
        umap_result = umap_model.fit_transform(data_scaled)
        score = umap_result.var(axis=0).sum()
        if not np.isfinite(score):
            raise ValueError("Non-finite score")
        return score

    study = optuna.create_study(direction='maximize', sampler=TPESampler(seed=random_state))
    study_artifact = Path(f"{out_prefix}_umap_optuna_study.json").resolve()
    run_adaptive_study(
        study,
        objective,
        task="preprocessing",
        model="UMAP",
        study_scope="full_input_embedding",
        objective_name="umap_embedding_variance",
        direction="maximize",
        tolerance=tolerance_for_objective(
            "umap_embedding_variance",
            scale_floor=max(float(np.var(data_scaled, axis=0).sum()), np.finfo(float).eps),
        ),
        seed=random_state,
        study_id=f"preprocessing-umap-{Path(out_prefix).name}",
        provenance_path=study_artifact,
    )
    
    best_params = study.best_params
    umap_model = _build_umap(
        data_scaled,
        n_components=dims,
        n_neighbors=int(best_params["n_neighbors"]),
        min_dist=float(best_params["min_dist"]),
        random_state=random_state,
    )
    umap_result = umap_model.fit_transform(data_scaled)
    df_result = _exploratory_result(umap_result, [f"UMAP{i+1}" for i in range(dims)], labels, sample_ids)
    plot_pairplot(umap_result, out_prefix, labels, "umap", dims, label_type)
    df_result.to_csv(f"{out_prefix}_umap_result.csv", index=False)
    print(f"Best UMAP params: {best_params}")
    return study_artifact

def perform_tsne(data, out_prefix, labels, sample_ids, dims=3, random_state=DEFAULT_RANDOM_STATE, label_type='categorical'):
    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(data)
    n_samples = data_scaled.shape[0]
    dims = min(dims, *data_scaled.shape)
    low_perp = min(2, n_samples - 1)
    max_perp = max(low_perp, min(50, (n_samples - 1) // 3 if n_samples > 3 else n_samples - 1))
    
    def objective(trial):
        perplexity = trial.suggest_int('perplexity', low_perp, max_perp)
        tsne = TSNE(n_components=dims, perplexity=perplexity, random_state=random_state, method='exact')
        tsne_result = tsne.fit_transform(data_scaled)
        score = tsne_result.var(axis=0).sum()
        if not np.isfinite(score):
            raise ValueError("Non-finite score")
        return score

    study = optuna.create_study(direction='maximize', sampler=TPESampler(seed=random_state))
    study_artifact = Path(f"{out_prefix}_tsne_optuna_study.json").resolve()
    run_adaptive_study(
        study,
        objective,
        task="preprocessing",
        model="t-SNE",
        study_scope="full_input_embedding",
        objective_name="tsne_embedding_variance",
        direction="maximize",
        tolerance=tolerance_for_objective(
            "tsne_embedding_variance",
            scale_floor=max(float(np.var(data_scaled, axis=0).sum()), np.finfo(float).eps),
        ),
        seed=random_state,
        study_id=f"preprocessing-tsne-{Path(out_prefix).name}",
        provenance_path=study_artifact,
    )
    
    best_perplexity = study.best_params['perplexity']
    tsne = TSNE(n_components=dims, perplexity=best_perplexity, random_state=random_state, method='exact')
    tsne_result = tsne.fit_transform(data_scaled)
    df_result = _exploratory_result(tsne_result, [f"t-SNE{i+1}" for i in range(dims)], labels, sample_ids)
    plot_pairplot(tsne_result, out_prefix, labels, "tsne", dims, label_type)
    df_result.to_csv(f"{out_prefix}_tsne_result.csv", index=False)
    print(f"Best t-SNE perplexity: {best_perplexity}")
    return study_artifact

def _fit_kernel_pca(data, dims, kernel, gamma, random_state):
    params = {
        "n_components": dims,
        "kernel": kernel,
        "gamma": gamma,
    }
    try:
        return KernelPCA(**params).fit_transform(data)
    except ValueError as exc:
        if "zero-size array to reduction operation maximum" not in str(exc):
            raise
        return KernelPCA(
            **params,
            eigen_solver="arpack",
            random_state=random_state,
        ).fit_transform(data)


def perform_kernel_pca(data, out_prefix, labels, sample_ids, dims=3, random_state=DEFAULT_RANDOM_STATE, label_type='categorical'):
    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(data)
    
    def objective(trial):
        gamma = trial.suggest_float('gamma', 1e-3, 1e-1, log=True)
        kernel = trial.suggest_categorical('kernel', ['linear', 'poly', 'rbf', 'cosine'])
        kpca_result = _fit_kernel_pca(data_scaled, dims, kernel, gamma, random_state)
        score = kpca_result.var(axis=0).sum()
        if not np.isfinite(score):
            raise ValueError("Non-finite score")
        return score

    study = optuna.create_study(direction='maximize', sampler=TPESampler(seed=random_state))
    study_artifact = Path(f"{out_prefix}_kpca_optuna_study.json").resolve()
    run_adaptive_study(
        study,
        objective,
        task="preprocessing",
        model="KernelPCA",
        study_scope="full_input_embedding",
        objective_name="kernel_pca_embedding_variance",
        direction="maximize",
        tolerance=tolerance_for_objective(
            "kernel_pca_embedding_variance",
            scale_floor=max(float(np.var(data_scaled, axis=0).sum()), np.finfo(float).eps),
        ),
        seed=random_state,
        study_id=f"preprocessing-kernel-pca-{Path(out_prefix).name}",
        provenance_path=study_artifact,
    )
    
    best_params = study.best_params
    kpca_result = _fit_kernel_pca(data_scaled, dims, best_params["kernel"], best_params["gamma"], random_state)
    kpca_result = StandardScaler().fit_transform(kpca_result)

    df_result = _exploratory_result(kpca_result, [f"KPCA{i+1}" for i in range(dims)], labels, sample_ids)
    plot_pairplot(kpca_result, out_prefix, labels, "kpca", dims, label_type)
    df_result.to_csv(f"{out_prefix}_kpca_result.csv", index=False)
    print(f"Best KPCA params: {best_params}")
    return study_artifact

def perform_pls(data, out_prefix, labels, sample_ids, dims=3, random_state=DEFAULT_RANDOM_STATE, label_type='categorical'):
    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(data)

    if label_type == 'categorical':
        numeric_labels, le = encode_class_labels(labels)
        if len(le.classes_) > 2:
            # Nominal classes have no numerical ordering or spacing.
            numeric_labels = np.eye(len(le.classes_))[numeric_labels]
    else:
        numeric_labels = labels

    n_comp = min(dims, data_scaled.shape[1], data_scaled.shape[0] - 1)
    pls = PLSRegression(n_components=n_comp)
    pls.fit(data_scaled, numeric_labels)
    pls_result = pls.transform(data_scaled)

    df_result = _exploratory_result(pls_result, [f"PLS{i+1}" for i in range(n_comp)], labels, sample_ids)
    plot_pairplot(pls_result, out_prefix, labels, "pls", n_comp, label_type)
    df_result.to_csv(f"{out_prefix}_pls_result.csv", index=False)

def perform_elastic_net(data, out_prefix, labels, sample_ids, random_state=DEFAULT_RANDOM_STATE, label_type='categorical'):
    if label_type == 'categorical':
        y, le = encode_class_labels(labels)
        if len(le.classes_) > 2:
            y = np.eye(len(le.classes_))[y]
            print("Exploratory ElasticNet uses one response indicator per nominal class.")
    else:
        y = labels
    
    if len(y) < 3:
        raise StructuralInfeasibility("Nested exploratory ElasticNet CV needs at least three samples.")
    splits = list(KFold(n_splits=min(5, len(y))).split(data, y))
    inner_folds = min(5, min(len(train) for train, _ in splits))
    multiclass = np.ndim(y) == 2

    def estimator_for(l1_ratio, alpha, cv):
        estimator = ElasticNetCV(l1_ratio=[l1_ratio], alphas=[alpha], cv=cv,
                                  random_state=random_state, max_iter=100000, tol=1e-5)
        return MultiOutputRegressor(estimator) if multiclass else estimator

    def objective(trial):
        l1_ratio = trial.suggest_float('l1_ratio', 0.1, 0.9)
        alpha = trial.suggest_float('alpha', 1e-4, 10, log=True)
        elastic_net = estimator_for(l1_ratio, alpha, inner_folds)
        score = cross_val_score(elastic_net, data, y, cv=splits, scoring='neg_mean_squared_error', error_score='raise').mean()
        if not np.isfinite(score):
            raise ValueError("Non-finite score")
        return score

    study = optuna.create_study(direction='maximize', sampler=TPESampler(seed=random_state))
    study_artifact = Path(f"{out_prefix}_elasticnet_optuna_study.json").resolve()
    run_adaptive_study(
        study,
        objective,
        task="preprocessing",
        model="ElasticNet",
        study_scope="full_input_feature_selection",
        objective_name="elastic_net_neg_mean_squared_error",
        direction="maximize",
        tolerance=tolerance_for_objective("elastic_net_neg_mean_squared_error", scale_floor=max(
            float(np.var(np.asarray(y, dtype=float), axis=0).mean()), np.finfo(float).eps)),
        seed=random_state,
        study_id=f"preprocessing-elastic-net-{Path(out_prefix).name}",
        provenance_path=study_artifact,
    )
    
    best_alpha = study.best_params["alpha"]
    best_l1_ratio = study.best_params["l1_ratio"]
    elastic_net = estimator_for(best_l1_ratio, best_alpha, min(5, len(y)))
    elastic_net.fit(data, y)

    # Averaging absolute coefficients preserves the scalar ranking and is
    # invariant to the order of the class-indicator columns.
    magnitude = (np.mean([np.abs(model.coef_) for model in elastic_net.estimators_], axis=0)
                 if multiclass else np.abs(elastic_net.coef_))
    if magnitude.shape != (data.shape[1],) or not np.isfinite(magnitude).all():
        raise ValueError("Exploratory ElasticNet returned invalid feature coefficients.")
    min_features = max(int(0.1 * data.shape[1]), 30)
    important_features = np.argsort(magnitude)[-min_features:]
    important_features = np.unique(important_features)
    if len(important_features) > min_features:
        important_features = important_features[-min_features:]
    
    X_selected = data.iloc[:, important_features]
    scaler = StandardScaler()
    X_selected_scaled = scaler.fit_transform(X_selected)
    
    print(f'Original number of features: {data.shape[1]}')
    print(f'Number of selected features after Elastic Net: {X_selected_scaled.shape[1]}')
    print(f'Best alpha: {best_alpha}')
    print(f'Best l1_ratio: {best_l1_ratio}')
    
    selected_feature_names = data.columns[important_features]
    selected_features_df = _exploratory_result(X_selected_scaled, selected_feature_names, labels, sample_ids)
    selected_features_df.to_csv(f'{out_prefix}_elasticnet_result.csv', index=False)
    return study_artifact

def perform_boruta(data, out_prefix, labels, sample_ids, random_state=DEFAULT_RANDOM_STATE, label_type='categorical'):
    selector = BorutaProteinSelector(
        task='regression' if label_type == 'continuous' else 'classification',
        random_state=random_state,
    )
    y = pd.to_numeric(labels, errors='raise').to_numpy() if label_type == 'continuous' else encode_class_labels(labels)[0]
    selector.fit(data, y)
    support = selector.get_support()
    if not support.any():
        raise ValueError("Fitted Boruta selector returned no features after its ranked-feature policy.")
    selected_feature_names = data.columns[support]
    selected_scaled = StandardScaler().fit_transform(data[selected_feature_names])
    selected_features_df = _exploratory_result(selected_scaled, selected_feature_names, labels, sample_ids)
    selected_features_df.to_csv(f'{out_prefix}_boruta_result.csv', index=False)

    ranking_df = pd.DataFrame({
        'Feature': data.columns,
        'Selected': support,
        'Boruta_Rank': selector.ranking_,
    }).sort_values(['Selected', 'Boruta_Rank'], ascending=[False, True])
    ranking_df.to_csv(f'{out_prefix}_boruta_feature_ranking.csv', index=False)

def perform_dimensionality_reduction(file_path, file_prefix, method, dims=3, standardize=True, random_state=DEFAULT_RANDOM_STATE, task_type=None, covariates=None, categorical_covariates=None, *, label="Label"):
    if method not in {"pca", "umap", "tsne", "kpca", "pls", "elasticnet", "boruta"}:
        raise ValueError("Unsupported method.")
    if task_type not in {None, 'classification', 'regression'}:
        raise ValueError("task_type must be 'classification', 'regression', or None.")
    data = read_identity_csv(file_path, ("SampleID", label))
    if label not in data or label == "SampleID" or (label != "Label" and "Label" in data):
        raise ValueError(f"Invalid or ambiguous exploratory target column {label!r}.")
    sample_ids = data.get("SampleID")
    if sample_ids is not None and (sample_ids.isna().any() or sample_ids.duplicated().any()
                                   or sample_ids.astype(str).str.strip().eq("").any()):
        raise ValueError("Exploratory SampleID values must be non-missing, non-blank and unique.")
    labels = data[label]
    roles = resolve_feature_roles(
        data, target=label, identifier='SampleID',
        covariates=covariates, categorical_covariates=categorical_covariates,
    )
    feature_data = data.loc[:, list(roles.biomarkers)].apply(pd.to_numeric, errors="raise")
    if task_type is None:
        numeric = pd.to_numeric(labels, errors="coerce")
        label_type = detect_label_type(numeric) if numeric[labels.notna()].notna().all() else "categorical"
    else:
        label_type = 'continuous' if task_type == 'regression' else 'categorical'
    if label_type == "continuous":
        labels = pd.to_numeric(labels, errors="raise")
    print(f"Detected label type: {label_type}")
    feature_data = feature_data.replace([np.inf, -np.inf], np.nan)
    labels = labels.replace([np.inf, -np.inf], np.nan)
    keep = feature_data.notna().all(axis=1) & labels.notna()
    data_clean, labels_clean = feature_data.loc[keep], labels.loc[keep]
    if label_type == "categorical":
        labels_clean.attrs["classification_class_axis"] = canonical_class_axis(labels.dropna())
    sample_ids_clean = sample_ids.loc[keep] if sample_ids is not None else None

    if not standardize:
        raise ValueError("Exploratory outputs use the configured standardized feature representation.")
    if type(dims) is not int or dims < 1:
        raise ValueError("Exploratory dimensions must be a positive integer.")
    if len(data_clean) < 2:
        raise StructuralInfeasibility("Exploratory analysis requires at least two complete observations.")
    if method in {"pls", "elasticnet", "boruta"} and labels_clean.nunique() < 2:
        raise StructuralInfeasibility(f"{method} requires at least two distinct observed targets.")
    if method == "kpca":
        dims = min(dims, len(data_clean) - 1)
    study_artifact = None
    if method == 'pca':
        perform_pca(data_clean, file_prefix, labels_clean, sample_ids_clean, dims, random_state, label_type)
    elif method == 'umap':
        study_artifact = perform_umap(data_clean, file_prefix, labels_clean, sample_ids_clean, dims, random_state, label_type)
    elif method == 'tsne':
        study_artifact = perform_tsne(data_clean, file_prefix, labels_clean, sample_ids_clean, dims, random_state, label_type)
    elif method == 'kpca':
        study_artifact = perform_kernel_pca(data_clean, file_prefix, labels_clean, sample_ids_clean, dims, random_state, label_type)
    elif method == 'pls':
        perform_pls(data_clean, file_prefix, labels_clean, sample_ids_clean, dims, random_state, label_type)
    elif method == 'elasticnet':
        study_artifact = perform_elastic_net(data_clean, file_prefix, labels_clean, sample_ids_clean, random_state, label_type)
    elif method == 'boruta':
        perform_boruta(data_clean, file_prefix, labels_clean, sample_ids_clean, random_state, label_type)
    return study_artifact

def _run_exploratory_method(file_path, prefix, method, **kwargs):
    try:
        study = perform_dimensionality_reduction(file_path, prefix, method, **kwargs)
    except (StructuralInfeasibility, OptionalEmbeddingUnavailable) as exc:
        return {"Method": method, "Status": "Skipped", "Reason": str(exc)}, None
    return {"Method": method, "Status": "Completed", "Reason": ""}, study


def _require_fresh_exploratory_outputs(prefix, methods):
    owned = [f"{prefix}_exploratory_status.csv"]
    for method in methods:
        owned.extend(f"{prefix}_{method}_result.{suffix}" for suffix in ("csv", "png", "pdf", "tiff", "figure-formats.json"))
        owned.extend([f"{prefix}_{method}_optuna_study.json", f"{prefix}_{method}_feature_ranking.csv"])
    for name in owned:
        path = Path(name)
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Exploratory output already exists: '{path}'. Use a fresh prefix or output directory.")


if __name__ == "__main__":
    args = parse_arguments()
    validate_tabular_input(args.csv, args.label, args.covariates, args.categorical_covariates, task=args.task_type)
    set_global_seed(args.seed)
    prefix = Path(args.csv).stem
    if args.prefix:
        prefix = args.prefix
    methods = args.methods
    if len(set(methods)) != len(methods):
        raise SystemExit("ERROR: Cannot schedule duplicate exploratory method outputs.")
    dims = args.dimensions

    with task_run_context(args.outdir, "preprocess"):
        _require_fresh_exploratory_outputs(prefix, methods)
        results = Parallel(n_jobs=args.jobs, backend='multiprocessing', verbose=100)(
            delayed(_run_exploratory_method)(
                args.csv,
                prefix,
                method=method_name,
                dims=dims,
                standardize=True,
                random_state=args.seed,
                task_type=args.task_type,
                covariates=args.covariates,
                categorical_covariates=args.categorical_covariates,
                label=args.label,
            ) for method_name in methods
        )
        pd.DataFrame([status for status, _ in results]).to_csv(f"{prefix}_exploratory_status.csv", index=False)
