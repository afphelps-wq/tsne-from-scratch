"""Write the static data files that the t-SNE page and its Node tests load.

Run once from the repo root:    python prep/prepare_pbmc3k.py
The file formats are defined in data/README.md.
"""
import json
import re
from pathlib import Path

import numpy as np
import scanpy as sc
from sklearn.manifold import TSNE, trustworthiness

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
# Colorblind-safe fallback (Okabe-Ito, with gray instead of black).
PALETTE = ["#0072b2", "#e69f00", "#009e73", "#d55e00", "#cc79a7", "#56b4e9", "#f0e442", "#999999"]

# Step 1: load the processed PBMC3k dataset (downloaded on the first run).
# scanpy's default download folder is ./data, which here is the committed data
# folder, so send the raw download to prep/cache/ (git-ignored) instead.
sc.settings.datasetdir = ROOT / "prep" / "cache"
adata = sc.datasets.pbmc3k_processed()
X = np.asarray(adata.obsm["X_pca"]).astype("<f4")   # little-endian float32
labels = adata.obs["louvain"]                        # categorical: one cell type per cell
assert X.shape == (2638, 50), f"expected shape (2638, 50), got {X.shape}"
assert not np.isnan(X).any(), "X_pca contains NaN"
n, d = X.shape

# Step 2: pca50.bin = X row-major (all 50 values of cell 0, then cell 1, ...), no header.
DATA.mkdir(exist_ok=True)
X.tofile(DATA / "pca50.bin")

# Step 3: meta.json = an integer code per cell, plus a name and a color per code.
# Use the dataset's own colors if it has one valid #rrggbb per cell type.
names = [str(name) for name in labels.cat.categories]
colors = [str(color).lower() for color in adata.uns.get("louvain_colors", [])]
if len(colors) != len(names) or not all(re.fullmatch("#[0-9a-f]{6}", c) for c in colors):
    colors = PALETTE[: len(names)]
meta = {
    "n": n,
    "d": d,
    "labels": [int(code) for code in labels.cat.codes],   # row order, same as pca50.bin
    "labelNames": names,                                  # code order
    "colors": colors,
}
(DATA / "meta.json").write_text(json.dumps(meta) + "\n")

# Step 4: test_reference.json = scikit-learn's answer on a fixed 600-cell subset.
indices = np.sort(np.random.default_rng(0).choice(n, size=600, replace=False))
subset = X[indices].astype(np.float64)   # the same numbers tsne.js reads from pca50.bin
# method='exact' because tsne.js is exact t-SNE. scikit-learn's default (Barnes-Hut)
# is an approximation and would not be a fair comparison.
model = TSNE(n_components=2, perplexity=30, init="pca", method="exact",
             random_state=0, learning_rate="auto")
embedding = model.fit_transform(subset)
reference = {
    "indices": [int(i) for i in indices],
    "perplexity": 30,
    "k": 10,
    "sklearn_embedding": [[float(x), float(y)] for x, y in embedding],
    "sklearn_kl": float(model.kl_divergence_),
    "sklearn_trustworthiness": float(trustworthiness(subset, embedding, n_neighbors=10)),
}
(DATA / "test_reference.json").write_text(json.dumps(reference) + "\n")

# Step 5: print a summary to check against the tables in data/README.md.
print(f"n = {n}, d = {d}, {len(names)} labels:")
for name, count in zip(names, np.bincount(labels.cat.codes, minlength=len(names))):
    print(f"  {name:<20}{count:>6}")
for filename in ("pca50.bin", "meta.json", "test_reference.json"):
    print(f"{filename:<22}{(DATA / filename).stat().st_size / 1024:>8.1f} KB")
print(f"sklearn_kl = {reference['sklearn_kl']:.4f}")
print(f"sklearn_trustworthiness = {reference['sklearn_trustworthiness']:.4f}")
print(f"X[0, :3] = {[float(v) for v in X[0, :3]]}")
