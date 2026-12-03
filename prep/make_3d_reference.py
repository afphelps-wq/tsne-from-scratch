"""Write data/reference_3d.json: answer keys for the 3D pictures.

Run once from the repo root (after prep/prepare_pbmc3k.py has written
data/pca50.bin and data/test_reference.json):

    python prep/make_3d_reference.py

What it computes, on the same 600 cells as data/test_reference.json (their
50 principal components, read from data/pca50.bin exactly as the page and the
Node tests read them):

  t-SNE:  scikit-learn's TSNE(n_components=3, method='exact', perplexity=30,
          init='pca', random_state=0), its final KL divergence, and the
          trustworthiness of its picture at k = 10.
  UMAP:   umap-learn's UMAP(n_components=3, n_neighbors=15, min_dist=0.1,
          random_state=0), and the trustworthiness of its picture at k = 10.

The Node tests (test/tsneND.test.js, test/umap3d.test.js) check that the
page's code lands within 0.02 trustworthiness of each. Different seeds and optimizers give different
pictures, so the pictures themselves are not compared; their quality is.
The file format is described in data/README.md.
"""
import json
from pathlib import Path

import numpy as np
import sklearn
import umap
from sklearn.manifold import TSNE, trustworthiness

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = DATA / "reference_3d.json"

X = np.fromfile(DATA / "pca50.bin", dtype="<f4").reshape(-1, 50)
indices = json.loads((DATA / "test_reference.json").read_text())["indices"]
subset = X[indices].astype(np.float64)
assert subset.shape == (600, 50), subset.shape

reference = json.loads(OUT.read_text()) if OUT.exists() else {}
reference["indices_from"] = "data/test_reference.json"
reference["k"] = 10

# t-SNE in 3D, as test_reference.json's 2D run but with a third component.
tsne = TSNE(n_components=3, perplexity=30, init="pca", method="exact", random_state=0, learning_rate="auto")
embedding = tsne.fit_transform(subset)
reference["tsne"] = {
    "settings": {"n_components": 3, "perplexity": 30, "init": "pca", "method": "exact", "random_state": 0,
                 "learning_rate": "auto", "sklearn": sklearn.__version__},
    "kl": float(tsne.kl_divergence_),
    "trustworthiness": float(trustworthiness(subset, embedding, n_neighbors=10)),
}

# UMAP in 3D, umap-learn's defaults otherwise (as the page's UMAP tab).
reducer = umap.UMAP(n_components=3, n_neighbors=15, min_dist=0.1, random_state=0)
layout = reducer.fit_transform(subset)
reference["umap"] = {
    "settings": {"n_components": 3, "n_neighbors": 15, "min_dist": 0.1, "random_state": 0,
                 "umap": umap.__version__},
    "trustworthiness": float(trustworthiness(subset, layout, n_neighbors=10)),
}

OUT.write_text(json.dumps(reference, indent=1) + "\n")
print(f"t-SNE 3D: KL {reference['tsne']['kl']:.4f}, trustworthiness {reference['tsne']['trustworthiness']:.4f}")
print(f"UMAP 3D: trustworthiness {reference['umap']['trustworthiness']:.4f}")
