# Random projection vs. PCA for single-cell RNA-seq at up to 250,000 cells

**Status:** the rules are fixed in advance in [ANALYSIS_PLAN.md](ANALYSIS_PLAN.md).
- **Step 1 is done: reproducing the lab's sorted-PBMC result.** See [results/bridge_findings.md](results/bridge_findings.md) for what it showed, and [results/bridge_pbmc.md](results/bridge_pbmc.md) for the numbers.
- **Step 2 is next:** the 10k–250k-cell scaling experiment.

**What this is:** This project extends a public benchmark of random projection and PCA for single-cell RNA-seq ([Abdelnaby & Moussa, J. Comput. Biol. 2026](https://doi.org/10.1177/15578666261436821); code: [moussa-lab/BenchmarkingPCA-RP](https://github.com/moussa-lab/BenchmarkingPCA-RP)). The original benchmark goes up to 10,000 cells. This one uses one public blood dataset from the CELLxGENE Census, at 10,000 to 250,000 cells, with the data kept sparse.

For each method and size it measures:
- run time;
- peak memory;
- agreement with the authors' cell-type labels;
- whether rare cell types are still found.

**Methods:**
- PCA (full SVD);
- PCA (randomized SVD);
- PCA (covariance method, which works on sparse data);
- Gaussian random projection;
- sparse random projection;
- the lab's Matching Sparsity random projection.

**New to the topic?** [CONCEPTS.md](CONCEPTS.md) explains every idea in pictures, starting from basic maths: points, distance, variance and regression, then PCA, random projection, clustering and the scores.

**Credit:** the Matching Sparsity random projection class and the lab's clustering and metric functions will be copied unchanged from the lab's repository (MIT licence, © 2024 moussa-lab).

Results, figures and limitations will be added here once the runs are done.
