"""Bridge step: reproduce one of the Moussa Lab's published results before doing anything new.

Target: the table the lab committed at output/test/Labeled_PBMC/Labeled_PBMC_evaluation.csv,
made by their main.py on the sorted-PBMC data (2,882 cells, 7,174 genes, 7 labelled populations).

The lab's route ("lab route"), step by step:
    1. reduce each cell to 500 numbers with PCA (full / randomized SVD) or a random projection;
    2. squeeze those 500 numbers to 3 with UMAP (n_neighbors=5, min_dist=0.3);
    3. group the cells with spherical k-means, k = 7;
    4. score the groups against the labels: Hungarian accuracy, mutual information, ARI, Dunn index.
Every random step uses random_state = 42.

This script runs four experiments:
    A. the lab route exactly as written, with today's library versions;
    B. the same, but k-means gets 10 random starts (scikit-learn's default before version 1.4);
    C. the lab route with seeds 0-4 for every random step, to measure the run-to-run spread;
    D. a preview of this project's route: spherical k-means directly on the 500 numbers, no UMAP.
Experiments A-C include the lab's newer Matching Sparsity RP (journal version), which has no committed number.

Run from the project root:
    uv run python scripts/01_bridge_pbmc.py
Outputs: results/bridge_pbmc_runs.csv (one row per run) and results/bridge_pbmc.md (summary).
"""

import hashlib
import sys
import time
import urllib.request
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import umap
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, mutual_info_score, normalized_mutual_info_score
from sklearn.random_projection import GaussianRandomProjection, SparseRandomProjection

sys.path.insert(0, str(Path(__file__).resolve().parent))
from third_party.moussa_lab import (  # noqa: E402  (the lab's code, copied unchanged)
    MatchingSparseRandomProjection,
    SphericalKMeans,
    calculate_accuracy,
    cluster_and_evaluate,
    dunn_index,
)

warnings.filterwarnings("ignore", category=UserWarning)     # UMAP: "n_jobs overridden by random_state"
warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "lab_pbmc"
RESULTS = ROOT / "results"

# ---------------------------------------------------------------------------------------------
# 1. Inputs, pinned to one commit of the lab's repository and checked by SHA-256.
# ---------------------------------------------------------------------------------------------
COMMIT = "e6d0f920076f045ec198c267202f5771688f9871"
BASE = f"https://raw.githubusercontent.com/moussa-lab/BenchmarkingPCA-RP/{COMMIT}/"
FILES = {
    "PBMC_SC1.csv": ("Datasets/PBMC-Zheng2017/PBMC_SC1.csv",
                     "c34d53240df90295bf81acb0a0e6ed30c83e734d24002a560ae3ce15853cb3b5"),
    "PBMCLabels_SC1ClusterLabels.csv": ("Datasets/PBMC-Zheng2017/PBMCLabels_SC1ClusterLabels.csv",
                                        "b97d0dcd12da51baa21f6ee03e7d3f239b27cd6756179edff172d1a6c155c680"),
    "Labeled_PBMC_evaluation.csv": ("output/test/Labeled_PBMC/Labeled_PBMC_evaluation.csv",
                                    "97e3a22d2da450a1df6cf6b9371b7cccda26e530a1d867d4e2af59b4d39840ca"),
}

N_COMPONENTS = 500       # the lab's main.py setting
N_CLUSTERS = 7           # 7 labelled populations
LAB_SEED = 42            # every random_state in the lab's code
EXTRA_SEEDS = [0, 1, 2, 3, 4]
METHODS = ["PCA Full", "PCA Randomized", "GRP", "SRP", "MatchingSRP"]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch_inputs():
    DATA.mkdir(parents=True, exist_ok=True)
    for name, (remote, expected) in FILES.items():
        path = DATA / name
        if not path.exists():
            print(f"downloading {remote}")
            urllib.request.urlretrieve(BASE + remote, path)
        if sha256(path) != expected:
            sys.exit(f"{name}: checksum mismatch. Delete it and run again.")


def load_like_main_py():
    """Load the data exactly as the lab's main.py does (lines 'Load dataset' to 'labels_matched')."""
    dataset = pd.read_csv(DATA / "PBMC_SC1.csv", index_col=0)          # genes x cells
    data_transposed = dataset.T.values                                  # cells x genes
    labels_df = pd.read_csv(DATA / "PBMCLabels_SC1ClusterLabels.csv")
    labels = labels_df.set_index("Unnamed: 0").reindex(dataset.columns)["x"].astype(int).values
    return dataset, data_transposed, labels


# ---------------------------------------------------------------------------------------------
# 2. The five reduction methods, as the lab sets them up.
#    main.py gives PCA (full) no random_state; every other method gets one.
# ---------------------------------------------------------------------------------------------
def make_reducer(method, seed):
    if method == "PCA Full":
        return PCA(n_components=N_COMPONENTS, svd_solver="full")
    if method == "PCA Randomized":
        return PCA(n_components=N_COMPONENTS, svd_solver="randomized", random_state=seed)
    if method == "GRP":
        return GaussianRandomProjection(n_components=N_COMPONENTS, random_state=seed)
    if method == "SRP":
        return SparseRandomProjection(n_components=N_COMPONENTS, random_state=seed)
    if method == "MatchingSRP":
        return MatchingSparseRandomProjection(n_components=N_COMPONENTS, random_state=seed)
    raise ValueError(method)


def reduce(X, method, seed):
    start = time.perf_counter()
    Z = make_reducer(method, seed).fit_transform(X)
    seconds = time.perf_counter() - start
    if hasattr(Z, "toarray"):        # sparse RP output can be a sparse matrix; make it a plain array
        Z = Z.toarray()
    return np.asarray(Z), seconds


def umap_3d(Z, seed):
    return umap.UMAP(n_neighbors=5, min_dist=0.3, n_components=3, random_state=seed).fit_transform(Z)


def scores(labels, predicted, points):
    """The lab's four metrics, plus NMI (the normalised version of mutual information)."""
    return {
        "accuracy": calculate_accuracy(labels, predicted),
        "mutual_info": mutual_info_score(labels, predicted),
        "ari": adjusted_rand_score(labels, predicted),
        "dunn": dunn_index(points, predicted),
        "nmi": normalized_mutual_info_score(labels, predicted),
    }


def spherical_kmeans(points, seed, n_init=None):
    """The lab's SphericalKMeans. n_init=None keeps today's scikit-learn default (1 start)."""
    km = SphericalKMeans(n_clusters=N_CLUSTERS, random_state=seed)
    if n_init is not None:
        km.n_init = n_init          # the class doesn't expose n_init; set the attribute KMeans reads
    return km.fit_predict(points)


# ---------------------------------------------------------------------------------------------
# 3. The experiments.
# ---------------------------------------------------------------------------------------------
def run_all(X, labels):
    rows = []
    cache = {}

    def embedding(method, seed):
        key = (method, None if method == "PCA Full" else seed)
        if key not in cache:
            cache[key] = reduce(X, method, seed)
        return cache[key]

    # A. Exactly the lab's route: the lab's own cluster_and_evaluate (k-means random_state 42 inside).
    for method in METHODS:
        Z, secs = embedding(method, LAB_SEED)
        U = umap_3d(Z, LAB_SEED)
        predicted, lab_metrics = cluster_and_evaluate(U, labels, N_CLUSTERS, True)
        row = {"experiment": "A: lab route, exact", "method": method, "seed": LAB_SEED, "kmeans_starts": "default (1)",
               "reduce_seconds": secs}
        row.update(scores(labels, predicted, U))
        assert np.isclose(row["accuracy"], lab_metrics["Accuracy"]) and np.isclose(row["ari"], lab_metrics["Adjusted Rand Index"])
        rows.append(row)
        print_row(row)

    # B. Same, with 10 k-means starts (scikit-learn's default before 1.4).
    for method in METHODS:
        Z, secs = embedding(method, LAB_SEED)
        U = umap_3d(Z, LAB_SEED)
        predicted = spherical_kmeans(U, LAB_SEED, n_init=10)
        row = {"experiment": "B: lab route, 10 k-means starts", "method": method, "seed": LAB_SEED,
               "kmeans_starts": "10", "reduce_seconds": secs}
        row.update(scores(labels, predicted, U))
        rows.append(row)
        print_row(row)

    # C and D. Seeds 0-4 for the reduction, UMAP and k-means.
    for seed in EXTRA_SEEDS:
        for method in METHODS:
            Z, secs = embedding(method, seed)
            U = umap_3d(Z, seed)
            predicted = spherical_kmeans(U, seed)
            row = {"experiment": "C: lab route, seeds 0-4", "method": method, "seed": seed,
                   "kmeans_starts": "default (1)", "reduce_seconds": secs}
            row.update(scores(labels, predicted, U))
            rows.append(row)
            print_row(row)

            predicted = spherical_kmeans(Z, seed)
            row = {"experiment": "D: no UMAP, k-means on 500 numbers", "method": method, "seed": seed,
                   "kmeans_starts": "default (1)", "reduce_seconds": secs}
            row.update(scores(labels, predicted, Z))
            rows.append(row)
            print_row(row)
    return pd.DataFrame(rows)


def sanity_checks(X):
    """Two checks that help read the results.
    1. Is the route repeatable on this machine (same seed -> same answer)?
    2. How alike are the full-SVD and randomized-SVD PCA embeddings? (Spearman correlation of all
       cell-to-cell distances on 500 random cells; 1.0 = the same geometry.)"""
    from scipy.spatial.distance import pdist
    from scipy.stats import spearmanr
    Z, _ = reduce(X, "GRP", LAB_SEED)
    U1, U2 = umap_3d(Z, LAB_SEED), umap_3d(Z, LAB_SEED)
    repeatable = bool(np.allclose(U1, U2) and (spherical_kmeans(U1, LAB_SEED) == spherical_kmeans(U2, LAB_SEED)).all())
    Zf, _ = reduce(X, "PCA Full", LAB_SEED)
    Zr, _ = reduce(X, "PCA Randomized", LAB_SEED)
    idx = np.random.default_rng(0).choice(X.shape[0], 500, replace=False)
    rho = spearmanr(pdist(Zf[idx]), pdist(Zr[idx]))[0]
    return {"repeatable": repeatable, "pca_full_vs_randomized_rho": rho}


def print_row(r):
    print(f"{r['experiment'][:2]} {r['method']:15s} seed {r['seed']:>2}  "
          f"acc {r['accuracy']:.3f}  ARI {r['ari']:.3f}  NMI {r['nmi']:.3f}")


# ---------------------------------------------------------------------------------------------
# 4. The summary file.
# ---------------------------------------------------------------------------------------------
def md_table(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in r.values) + " |")
    return "\n".join(lines)


def spread(df, metric):
    g = df.groupby("method", sort=False)[metric]
    return g.apply(lambda s: f"{s.median():.3f} ({s.min():.3f}–{s.max():.3f})")


def write_summary(runs, dataset, X, labels, checks):
    target = pd.read_csv(DATA / "Labeled_PBMC_evaluation.csv").set_index("Method")
    a = runs[runs.experiment.str.startswith("A")].set_index("method")
    b = runs[runs.experiment.str.startswith("B")].set_index("method")
    c = runs[runs.experiment.str.startswith("C")]
    d = runs[runs.experiment.str.startswith("D")]

    comp = []
    for m in METHODS:
        t_acc = f"{target.loc[m, 'Accuracy']:.3f}" if m in target.index else "—"
        t_ari = f"{target.loc[m, 'Adjusted Rand Index']:.3f}" if m in target.index else "—"
        comp.append({"Method": m, "Lab: accuracy": t_acc, "Ours (A): accuracy": f"{a.loc[m, 'accuracy']:.3f}",
                     "Ours (B, 10 starts): accuracy": f"{b.loc[m, 'accuracy']:.3f}",
                     "Lab: ARI": t_ari, "Ours (A): ARI": f"{a.loc[m, 'ari']:.3f}",
                     "Ours (B, 10 starts): ARI": f"{b.loc[m, 'ari']:.3f}"})
    comp = pd.DataFrame(comp)

    sp = pd.DataFrame({"Method": METHODS,
                       "Accuracy, lab route (C)": spread(c, "accuracy").reindex(METHODS).values,
                       "ARI, lab route (C)": spread(c, "ari").reindex(METHODS).values,
                       "ARI, no UMAP (D)": spread(d, "ari").reindex(METHODS).values,
                       "NMI, no UMAP (D)": spread(d, "nmi").reindex(METHODS).values})

    counts = pd.Series(labels).value_counts().sort_index()
    timing = runs.drop_duplicates(["method", "seed"]).groupby("method", sort=False)["reduce_seconds"].median()

    text = f"""# Bridge: reproducing the lab's sorted-PBMC result

Written by `scripts/01_bridge_pbmc.py`. Do not edit by hand.

## Setup
- Lab code and data: [moussa-lab/BenchmarkingPCA-RP](https://github.com/moussa-lab/BenchmarkingPCA-RP), commit `{COMMIT[:7]}`; every file checked by SHA-256.
- Data: {X.shape[0]:,} cells × {X.shape[1]:,} genes; {np.mean(X == 0):.1%} of entries are zero; values are whole-number counts from {X.min()} to {X.max()} (no normalisation, as in the lab's code).
- Labels: {len(counts)} populations with {", ".join(f"{v:,}" for v in counts.values)} cells (smallest: {counts.min() / counts.sum():.1%} of cells).
- Route: {N_COMPONENTS} components → 3-D UMAP (n_neighbors=5, min_dist=0.3) → the lab's spherical k-means (k = {N_CLUSTERS}).
- Library versions: scikit-learn {sklearn.__version__}, umap-learn {umap.__version__}, numpy {np.__version__}, pandas {pd.__version__}.

## 1. The lab's committed numbers vs. ours (seed 42)

A = the lab's code exactly as written, today's libraries (k-means uses 1 random start, scikit-learn's default since 1.4).
B = the same with 10 k-means starts (the default before scikit-learn 1.4). Matching Sparsity RP has no committed number.

{md_table(comp)}

## 2. Run-to-run spread (seeds 0–4): median (min–max)

C = the lab's route with a different seed for every random step. D = no UMAP: spherical k-means directly on the {N_COMPONENTS} components (a preview of this project's route).

{md_table(sp)}

## 3. Two checks

- Same seed, same answer on this machine (UMAP and k-means run twice): **{"yes" if checks["repeatable"] else "no"}**.
- PCA full SVD vs. randomized SVD: Spearman correlation of all cell-to-cell distances (500 random cells) = **{checks["pca_full_vs_randomized_rho"]:.4f}** (1 = identical geometry).

## 4. Reduction time on this Mac (median over runs, seconds)

{md_table(pd.DataFrame({"Method": timing.index, "Seconds": [f"{v:.2f}" for v in timing.values]}))}

All rows: `results/bridge_pbmc_runs.csv`.
"""
    (RESULTS / "bridge_pbmc.md").write_text(text)
    print(text)


def main():
    RESULTS.mkdir(exist_ok=True)
    fetch_inputs()
    dataset, X, labels = load_like_main_py()
    print(f"data: {X.shape[0]} cells x {X.shape[1]} genes; labels: {np.bincount(labels)[1:]}")
    runs = run_all(X, labels)
    runs.round(6).to_csv(RESULTS / "bridge_pbmc_runs.csv", index=False)
    write_summary(runs, dataset, X, labels, sanity_checks(X))


if __name__ == "__main__":
    main()
