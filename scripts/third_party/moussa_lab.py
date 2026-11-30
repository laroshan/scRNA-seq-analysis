"""Functions copied UNCHANGED from the Moussa Lab's benchmark code.

Source: https://github.com/moussa-lab/BenchmarkingPCA-RP
File:   code_updated_journal_version.py
Commit: e6d0f920076f045ec198c267202f5771688f9871 (2025-10-20)
SHA-256 of that file: 5ae03bcdcea8454b1722d5113a7f203ecf2ba4d561bdd76d16f1cf84ca1aa6ad

Paper: Abdelnaby & Moussa, "Random Projection Methods Outperform Principal Component Analysis
for Dimensionality Reduction in Single Cell RNA-Seq", J. Comput. Biol. 33:660-679 (2026),
doi:10.1177/15578666261436821.

Only the imports these functions need are kept; the function and class bodies below are
byte-for-byte copies (checked by scripts/check_third_party.py). The same SphericalKMeans,
dunn_index, gap_statistic and calculate_accuracy also appear in the repo's main.py with
identical logic.

Original licence:

    MIT License

    Copyright (c) 2024 moussa-lab

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize
from sklearn.random_projection import SparseRandomProjection
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, mutual_info_score
from scipy.spatial.distance import pdist, squareform
from scipy.optimize import linear_sum_assignment
from scipy import sparse

class MatchingSparseRandomProjection(SparseRandomProjection):
    """
    A version of SparseRandomProjection that creates a projection matrix
    with sparsity matching that of the input data matrix.
    """
    
    def __init__(self, n_components='auto', density=None, eps=0.1,
                 dense_output=False, random_state=None):
        super(MatchingSparseRandomProjection, self).__init__(
            n_components=n_components, density=density, eps=eps,
            dense_output=dense_output, random_state=random_state)
        
    def fit(self, X, y=None):
        """
        Generate a sparse random projection matrix adapted to the sparsity
        pattern of the input data X.
        """
        if sparse.issparse(X):
            input_density = X.nnz / (X.shape[0] * X.shape[1])
        else:
            input_density = np.count_nonzero(X) / (X.shape[0] * X.shape[1])
            
        print(f"Detected input matrix density: {input_density:.4f}")
        
        self.density = input_density
        
        n_components = self.n_components
        n_features = X.shape[1]
        
        random_state = self.random_state
        if random_state is None:
            random_state = np.random.RandomState()
        elif isinstance(random_state, int):
            random_state = np.random.RandomState(random_state)
            
        self.components_ = self._make_random_matrix(n_components, n_features, self.density, random_state)
        
        print(f"Created projection matrix with density: {self.density:.4f}")
        
        return self
    
    def _make_random_matrix(self, n_components, n_features, density, random_state):
        """
        Generate a sparse random matrix with the given density.
        """
        components = sparse.random(n_components, n_features, 
                                    density=density,
                                    format='csr', 
                                    random_state=random_state)
        
        non_zero_indices = components.nonzero()
        components.data = random_state.normal(0, 1, len(components.data))
        
        components.data *= np.sqrt(1.0 / density) / np.sqrt(n_components)
        
        return components

class SphericalKMeans(KMeans):
    def __init__(self, n_clusters=2, max_iter=300, random_state=None):
        super(SphericalKMeans, self).__init__(n_clusters=n_clusters, max_iter=max_iter, random_state=random_state)

    def fit(self, X, y=None, sample_weight=None):
        X_normalized = normalize(X, norm='l2')
        return super(SphericalKMeans, self).fit(X_normalized, y=y, sample_weight=sample_weight)

    def predict(self, X, sample_weight=None):
        X_normalized = normalize(X, norm='l2')
        return super(SphericalKMeans, self).predict(X_normalized, sample_weight=sample_weight)

    def fit_predict(self, X, y=None, sample_weight=None):
        X_normalized = normalize(X, norm='l2')
        return super(SphericalKMeans, self).fit_predict(X_normalized, y=y, sample_weight=sample_weight)

def dunn_index(X, labels):
    distances = squareform(pdist(X, metric='cosine'))
    unique_labels = np.unique(labels)

    intra_cluster_max = 0
    for label in unique_labels:
        indices = np.where(labels == label)[0]
        if len(indices) > 1: 
            intra_distances = distances[np.ix_(indices, indices)]
            np.fill_diagonal(intra_distances, np.nan)
            max_intra = np.nanmax(intra_distances)
            intra_cluster_max = max(intra_cluster_max, max_intra)

    inter_cluster_min = np.inf
    for i, label_i in enumerate(unique_labels[:-1]):
        for label_j in unique_labels[i + 1:]:
            indices_i = np.where(labels == label_i)[0]
            indices_j = np.where(labels == label_j)[0]
            if len(indices_i) > 0 and len(indices_j) > 0: 
                inter_distances = distances[np.ix_(indices_i, indices_j)]
                min_inter = np.min(inter_distances)
                inter_cluster_min = min(inter_cluster_min, min_inter)
                
    if intra_cluster_max == 0:
        intra_cluster_max = np.nan

    return inter_cluster_min / intra_cluster_max if intra_cluster_max > 0 else 0

def gap_statistic(data, refs=None, n_refs=10, k_max=10):
    if refs is None:
        shape = data.shape
        tops = data.max(axis=0)
        bottoms = data.min(axis=0)
        dists = np.diag(tops - bottoms)
        rands = np.random.random_sample(size=(n_refs, shape[0], shape[1]))
        refs = rands.dot(dists) + bottoms

    gaps = np.zeros(k_max)
    for k in range(1, k_max + 1):
        km = KMeans(n_clusters=k, random_state=42)
        km.fit(data)
        Wk = km.inertia_

        Wk_refs = np.zeros(n_refs)
        for i in range(n_refs):
            km_ref = KMeans(n_clusters=k, random_state=42)
            km_ref.fit(refs[i])
            Wk_refs[i] = km_ref.inertia_

        gaps[k-1] = np.log(np.mean(Wk_refs)) - np.log(Wk)

    return gaps

def calculate_accuracy(true_labels, predicted_labels):
    if true_labels is None:
        return None
    contingency_matrix = pd.crosstab(pd.Series(true_labels, name='True'), pd.Series(predicted_labels, name='Predicted'))
    row_ind, col_ind = linear_sum_assignment(-contingency_matrix.values)
    total = contingency_matrix.values[row_ind, col_ind].sum()
    accuracy = total / np.sum(contingency_matrix.values)
    return accuracy

def cluster_and_evaluate(data, true_labels, n_clusters, labeled):
    spherical_kmeans = SphericalKMeans(n_clusters=n_clusters, random_state=42)
    predicted_labels = spherical_kmeans.fit_predict(data)
    
    metrics = {}
    if labeled and true_labels is not None:
        accuracy = calculate_accuracy(true_labels, predicted_labels)
        mutual_info = mutual_info_score(true_labels, predicted_labels)
        ari = adjusted_rand_score(true_labels, predicted_labels)
        metrics['Accuracy'] = accuracy
        metrics['Mutual Information'] = mutual_info
        metrics['Adjusted Rand Index'] = ari
        print(f"Clustering Accuracy: {accuracy:.4f}, Mutual Information: {mutual_info:.4f}")
        print(f"Adjusted Rand Index: {ari:.4f}")
    
    dunn = dunn_index(data, predicted_labels)
    metrics['Dunn Index'] = dunn
    print(f"Dunn Index: {dunn:.4f}")

    return predicted_labels, metrics
