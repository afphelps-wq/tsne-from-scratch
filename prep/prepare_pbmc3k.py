"""Build the data files the page and tests read (format: data/README.md).

Run from the repo root:  pip install -r prep/requirements.txt && python prep/prepare_pbmc3k.py
"""
import json
from pathlib import Path

import numpy as np
import scanpy as sc
from sklearn.manifold import TSNE, trustworthiness

DATA = Path(__file__).resolve().parent.parent / "data"
DATA.mkdir(exist_ok=True)
# Okabe-Ito colorblind-safe palette, used only if the dataset has no colors.
FALLBACK = ["#0072B2", "#E69F00", "#009E73", "#CC79A7",
            "#56B4E9", "#D55E00", "#F0E442", "#000000"]

# Step 1: load the processed PBMC3k dataset and check the PCA matrix.
sc.settings.datasetdir = Path(__file__).resolve().parent / ".cache"  # keep the 25 MB download out of data/
adata = sc.datasets.pbmc3k_processed()
X = np.asarray(adata.obsm["X_pca"])
assert X.shape == (2638, 50), f"unexpected shape {X.shape}"
assert not np.isnan(X).any(), "X_pca contains NaNs"
n, d = X.shape

# Step 2: write pca50.bin as raw little-endian float32, row-major, no header.
bin_path = DATA / "pca50.bin"
np.ascontiguousarray(X).astype("<f4").tofile(bin_path)
assert bin_path.stat().st_size == n * d * 4

# Step 3: write meta.json (integer label per cell, names, colors per code).
cats = adata.obs["louvain"].cat
names = [str(c) for c in cats.categories]
labels = cats.codes.astype(int).tolist()
colors = list(adata.uns.get("louvain_colors", FALLBACK[: len(names)]))
colors = [c[:7].upper() for c in colors]  # keep #rrggbb, drop any alpha
assert len(labels) == n and min(labels) >= 0 and max(labels) < len(names)
assert len(colors) == len(names)
meta = {"n": n, "d": d, "labels": labels, "labelNames": names, "colors": colors}
(DATA / "meta.json").write_text(json.dumps(meta, separators=(",", ":")) + "\n")

# Step 4: run exact sklearn t-SNE on a fixed 600-cell subset as the test answer key.
indices = np.sort(np.random.default_rng(0).choice(n, size=600, replace=False))
Xs = X[indices].astype(np.float64)
tsne = TSNE(n_components=2, perplexity=30, init="pca", method="exact",
            random_state=0, learning_rate="auto")
emb = tsne.fit_transform(Xs)
tw = trustworthiness(Xs, emb, n_neighbors=10)
ref = {"indices": indices.tolist(), "perplexity": 30, "k": 10,
       "sklearn_embedding": emb.round(6).tolist(),
       "sklearn_kl": round(float(tsne.kl_divergence_), 6),
       "sklearn_trustworthiness": round(float(tw), 6)}
(DATA / "test_reference.json").write_text(json.dumps(ref) + "\n")

# Step 5: print a summary to check against data/README.md.
print(f"n={n} d={d}  first floats {X[0, :3].astype('<f4').tolist()}")
for code, name in enumerate(names):
    print(f"  {code} {name:<18} {labels.count(code):>5}")
for f in ("pca50.bin", "meta.json", "test_reference.json"):
    print(f"{f:<20} {(DATA / f).stat().st_size / 1024:8.1f} KB")
print(f"sklearn_kl={ref['sklearn_kl']}  sklearn_trustworthiness={ref['sklearn_trustworthiness']}")
