"""Write the raw-count files for methods that model counts (ZIFA now, others
later) and the reference answers the UMAP and ZIFA tests compare against.

Run from the repo root:    python prep/prepare_counts.py
                           python prep/prepare_counts.py --skip-zifa   (minutes faster)
The file formats are defined in data/README.md.

This script only ADDS files. It never rewrites pca50.bin, meta.json or
test_reference.json (prep/prepare_pbmc3k.py owns those); it reads pca50.bin and
test_reference.json so that its references are computed on the exact numbers
and the exact 600 test cells the page and the Node tests use.
"""
import argparse
import gzip
import hashlib
import json
import random
import struct
import time
import warnings
from pathlib import Path

import numpy as np
import scanpy as sc
import scipy.sparse as sp
from sklearn.manifold import trustworthiness

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
N_CELLS = 2638          # cells in pbmc3k_processed, the rows of pca50.bin
N_RAW_GENES = 32738     # genes in the raw 10x matrix
N_HVG = 2000            # columns of counts2000.bin
ZIFA_GENES = 500        # the ZIFA tab uses the first 500 columns (a prefix)
KNN_K = 15              # UMAP's default n_neighbors
TRUST_K = 10            # neighborhood size of every trustworthiness score in this repo
MAGIC = b"CSR1"         # first four bytes of counts2000.bin

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--skip-zifa", action="store_true",
                    help="do not fit the ZIFA reference (it takes a few minutes); writes \"zifa\": null")
args = parser.parse_args()

# scanpy's default download folder is ./data, which here is the committed data
# folder, so send the raw downloads to prep/cache/ (git-ignored) instead.
sc.settings.datasetdir = ROOT / "prep" / "cache"


# ---------------------------------------------------------------------------
# Step 1: raw counts for the 2,638 processed cells, in the processed order.
# ---------------------------------------------------------------------------
def load_counts():
    """Return (adata, library_size).

    adata: the raw 10x counts (integers, sparse) for exactly the cells of
    pbmc3k_processed, in the order of pbmc3k_processed().obs_names. That is the
    row order of pca50.bin and of meta.json's labels, so row i is the same cell
    in every file.
    library_size: int64[N_CELLS], each cell's total count over ALL genes.
    """
    raw = sc.datasets.pbmc3k()                      # 2,700 cells x 32,738 genes, raw UMI counts
    processed = sc.datasets.pbmc3k_processed()      # 2,638 cells: the ones that passed QC
    assert raw.shape == (2700, N_RAW_GENES), f"unexpected raw shape {raw.shape}"
    assert processed.n_obs == N_CELLS, f"expected {N_CELLS} processed cells, got {processed.n_obs}"
    assert raw.obs_names.is_unique and processed.obs_names.is_unique, "duplicate barcodes"
    assert raw.var_names.is_unique, "duplicate gene symbols"

    # Every processed barcode must exist in the raw matrix: a one-to-one match.
    missing = processed.obs_names.difference(raw.obs_names)
    assert len(missing) == 0, f"{len(missing)} processed barcodes are not in the raw matrix"

    adata = raw[processed.obs_names].copy()         # subset AND reorder in one indexing step
    assert list(adata.obs_names) == list(processed.obs_names), "barcode order differs from pbmc3k_processed"

    adata.X = sp.csr_matrix(adata.X)                # cells are rows: CSR
    assert np.array_equal(adata.X.data, np.round(adata.X.data)), "raw counts are not integers"
    assert adata.X.data.min() > 0, "stored entries must be positive counts"
    library_size = np.asarray(adata.X.sum(axis=1)).ravel().astype(np.int64)   # over all 32,738 genes
    assert library_size.min() > 0
    return adata, library_size


# ---------------------------------------------------------------------------
# Step 2: the 2,000 most variable genes, most variable first.
# ---------------------------------------------------------------------------
def select_hvgs(adata):
    """Return the names of the N_HVG highly variable genes, most variable first.

    flavor='seurat_v3' (Stuart et al. 2019) works on raw counts: it fits a
    loess curve of log-variance against log-mean (this is what scikit-misc is
    for), standardizes each gene with the fitted variance, and ranks genes by
    the variance of the standardized values. Rank 0 is the most variable.
    Sorting the columns by that rank means "the top G genes" is always the
    first G columns of the file.
    """
    work = adata.copy()                             # highly_variable_genes writes into .var
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sc.pp.highly_variable_genes(work, flavor="seurat_v3", n_top_genes=N_HVG)
    hvg = work.var[work.var["highly_variable"]]
    assert len(hvg) == N_HVG, f"expected {N_HVG} highly variable genes, got {len(hvg)}"
    # kind='stable': ties (none are expected) keep the matrix's gene order.
    hvg = hvg.sort_values("highly_variable_rank", kind="stable")
    ranks = hvg["highly_variable_rank"].to_numpy()
    assert np.array_equal(ranks, np.arange(N_HVG)), "ranks are not exactly 0..1999"
    return list(hvg.index)


# ---------------------------------------------------------------------------
# Step 3: the CSR1 byte layout (data/README.md).
# ---------------------------------------------------------------------------
def pack_csr(matrix):
    """Serialize a sparse matrix of counts into the CSR1 layout, as bytes.

    header   16 bytes: "CSR1", uint32 nRows, uint32 nCols, uint32 nnz
    indptr   uint32[nRows + 1]: row i's entries are indices/data[indptr[i] : indptr[i + 1]]
    indices  uint16[nnz]: the gene column of each entry, ascending within a row
    data     uint16[nnz]: the count of each entry
    All little-endian, no padding.
    """
    csr = sp.csr_matrix(matrix)
    csr.sum_duplicates()
    csr.eliminate_zeros()                           # only real counts are stored
    csr.sort_indices()                              # one canonical order, so the bytes are reproducible
    n_rows, n_cols = csr.shape
    assert n_cols <= 65536, "column indices must fit in uint16"
    assert csr.nnz < 2 ** 32, "nnz must fit in uint32"
    assert csr.data.max() < 65536, f"largest count {csr.data.max()} does not fit in uint16"
    assert csr.indptr[0] == 0 and csr.indptr[-1] == csr.nnz
    return b"".join([
        MAGIC,
        struct.pack("<III", n_rows, n_cols, csr.nnz),
        csr.indptr.astype("<u4").tobytes(),
        csr.indices.astype("<u2").tobytes(),
        csr.data.astype("<u2").tobytes(),
    ])


def unpack_csr(blob):
    """Read the CSR1 layout back into a scipy matrix (used to check the file)."""
    assert blob[:4] == MAGIC
    n_rows, n_cols, nnz = struct.unpack_from("<III", blob, 4)
    at = 16
    indptr = np.frombuffer(blob, "<u4", n_rows + 1, at); at += 4 * (n_rows + 1)
    indices = np.frombuffer(blob, "<u2", nnz, at); at += 2 * nnz
    data = np.frombuffer(blob, "<u2", nnz, at); at += 2 * nnz
    assert at == len(blob), "trailing or missing bytes"
    return sp.csr_matrix((data, indices, indptr), shape=(n_rows, n_cols))


def build_counts():
    """Steps 1-3 from scratch: (bytes of counts2000.bin, gene names, library sizes, matrix)."""
    adata, library_size = load_counts()
    genes = select_hvgs(adata)
    counts = adata[:, genes].X                      # 2,638 x 2,000, columns in rank order
    assert counts.shape == (N_CELLS, N_HVG)
    return pack_csr(counts), genes, library_size, sp.csr_matrix(counts)


blob, genes, library_size, counts = build_counts()

# Determinism: do all of it again and demand the same bytes and the same genes.
blob_again, genes_again, library_again, _ = build_counts()
assert blob == blob_again, "counts2000.bin is not reproducible: two builds differ"
assert genes == genes_again and np.array_equal(library_size, library_again)

n_rows, n_cols, nnz = struct.unpack_from("<III", blob, 4)
assert (n_rows, n_cols) == (N_CELLS, N_HVG)
assert len(blob) == 16 + 4 * (n_rows + 1) + 4 * nnz, "file size does not match the header"
assert (unpack_csr(blob) != counts).nnz == 0, "the file does not read back to the same matrix"
row_sums = np.asarray(counts.sum(axis=1)).ravel()
assert (row_sums <= library_size).all(), "a cell has more counts in 2,000 genes than in all genes"

DATA.mkdir(exist_ok=True)
(DATA / "counts2000.bin").write_bytes(blob)

# ---------------------------------------------------------------------------
# Step 4: genes2000.json = what the columns are, and each cell's library size.
# ---------------------------------------------------------------------------
genes_json = {
    "genes": genes,                                  # symbols, column order of counts2000.bin
    "librarySize": [int(v) for v in library_size],   # row order; total over ALL genes
    "hvgRank": list(range(N_HVG)),                   # column j is the (j + 1)-th most variable gene
}
assert len(set(genes)) == N_HVG and len(genes_json["librarySize"]) == N_CELLS
(DATA / "genes2000.json").write_text(json.dumps(genes_json) + "\n")


# ---------------------------------------------------------------------------
# Step 5: reference answers for the tests -> data/reference_v2.json
# ---------------------------------------------------------------------------
# The same numbers the page loads (float32 on disk), and the same 600 cells as
# test_reference.json. Reading both files, instead of recomputing them, is what
# guarantees "the same".
pca = np.fromfile(DATA / "pca50.bin", dtype="<f4").reshape(N_CELLS, 50)
indices = np.array(json.loads((DATA / "test_reference.json").read_text())["indices"])
assert np.array_equal(indices, np.sort(np.random.default_rng(0).choice(N_CELLS, size=600, replace=False)))
pca64 = pca.astype(np.float64)                       # what the JS code computes with
as_pairs = lambda array: [[float(x), float(y)] for x, y in array]

# 5a. umap-learn. Two fits, both with the settings the UMAP tab defaults to:
#   subset: on the 600 test cells alone. This is what the Node test reruns in
#           JS (600 cells keeps the test fast), like test_reference.json does
#           for t-SNE.
#   full:   on all 2,638 cells: the number the UMAP tab itself should land near.
import umap                                          # imported here: slow to import (numba)
from umap.umap_ import find_ab_params, smooth_knn_dist

UMAP_SETTINGS = dict(n_neighbors=KNN_K, min_dist=0.1, random_state=0, init="spectral")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")                  # "n_jobs overridden by random_state", harmless
    subset_embedding = umap.UMAP(**UMAP_SETTINGS).fit_transform(pca[indices])
    full_embedding = umap.UMAP(**UMAP_SETTINGS).fit_transform(pca)
umap_reference = {
    "settings": {**UMAP_SETTINGS, "n_epochs": 500, "spread": 1.0, "negative_sample_rate": 5, "learning_rate": 1.0},
    "version": umap.__version__,
    "subset_embedding": as_pairs(subset_embedding),
    "subset_trustworthiness": float(trustworthiness(pca64[indices], subset_embedding, n_neighbors=TRUST_K)),
    "full_embedding_at_indices": as_pairs(full_embedding[indices]),
    "full_trustworthiness": float(trustworthiness(pca64, full_embedding, n_neighbors=TRUST_K)),
}

# 5b. smooth-kNN rho and sigma for the first 5 cells, on the full data.
# Exact neighbors by brute force, written out as "sum of squared differences"
# (the same arithmetic as squaredDistances in src/tsne.js) so the JS distances
# agree to the last few bits. As in umap-learn, each cell's neighbor list
# starts with the cell itself at distance 0, so n_neighbors = 15 means the cell
# plus its 14 nearest others.
knn_indices = np.empty((N_CELLS, KNN_K), dtype=np.int64)
knn_dists = np.empty((N_CELLS, KNN_K), dtype=np.float64)
for i in range(N_CELLS):
    squared = ((pca64 - pca64[i]) ** 2).sum(axis=1)
    order = np.lexsort((np.arange(N_CELLS), squared))[:KNN_K]   # by distance, ties by index
    knn_indices[i] = order
    knn_dists[i] = np.sqrt(squared[order])
assert np.array_equal(knn_indices[:, 0], np.arange(N_CELLS)), "a cell is not its own nearest neighbor"
assert (knn_dists[:, 1] > 0).all(), "two cells are identical: rho would be ambiguous"
sigmas, rhos = smooth_knn_dist(knn_dists, float(KNN_K), local_connectivity=1.0)
smooth_reference = {
    "k": KNN_K,
    "n_iter": 64,
    "local_connectivity": 1.0,
    "bandwidth": 1.0,
    "mean_distance": float(knn_dists.mean()),        # the MIN_K_DIST_SCALE rule uses this
    "knn_indices": knn_indices[:5].tolist(),
    "knn_dists": knn_dists[:5].tolist(),
    "rho": [float(v) for v in rhos[:5]],
    "sigma": [float(v) for v in sigmas[:5]],
}

# 5c. The a, b of UMAP's low-dimensional curve 1 / (1 + a d^(2b)) for
# spread = 1, min_dist = 0.1.
a, b = find_ab_params(1.0, 0.1)
ab_reference = {"spread": 1.0, "min_dist": 0.1, "a": float(a), "b": float(b)}

# 5d. ZIFA (Pierson & Yau 2015), the authors' own code, if it runs here.
#   pip install git+https://github.com/epierson9/ZIFA
# Input: the first 500 columns, Y = log2(1 + counts per 10,000), so a count of
# 0 stays exactly 0 (ZIFA treats exact zeros as dropouts).
zifa_reference, zifa_error = None, None
dense500 = counts[:, :ZIFA_GENES].toarray().astype(np.float64)
Y = np.log2(1.0 + dense500 / library_size[:, None] * 1e4)
assert (Y[dense500 == 0] == 0).all() and (Y[dense500 > 0] > 0).all(), "zeros must stay exactly 0"
if args.skip_zifa:
    zifa_error = "skipped with --skip-zifa"
else:
    try:
        from ZIFA import block_ZIFA
        random.seed(0)                               # block_ZIFA shuffles genes with Python's random module
        started = time.time()
        # p0_thresh=1.0: keep every gene. The default (0.95) would drop the
        # genes that are zero in more than 95% of cells, and the JS version
        # is given all 500.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            Z, params = block_ZIFA.fitModel(Y, 2, p0_thresh=1.0)
        assert Z.shape == (N_CELLS, 2) and np.isfinite(Z).all()
        zifa_reference = {
            "genes": ZIFA_GENES,
            "genes_used": int(params["A"].shape[0]),  # fewer than 500 if block_ZIFA had to drop genes
            "k": 2,
            "transform": "log2(1 + counts / librarySize * 10000)",
            "p0_thresh": 1.0,
            "decay_coef": float(params["decay_coef"]),
            "latent": as_pairs(Z[indices]),
            "trustworthiness": float(trustworthiness(pca64, Z, n_neighbors=TRUST_K)),
        }
        zifa_seconds = time.time() - started          # printed, not stored: the file should not change run to run
    except Exception as error:                       # not installed, or it does not run on this Python
        zifa_error = f"{type(error).__name__}: {error}"

reference = {
    "indices": [int(i) for i in indices],
    "k": TRUST_K,
    "umap": umap_reference,
    "smooth_knn": smooth_reference,
    "ab": ab_reference,
    "zifa": zifa_reference,
}
if zifa_error:
    reference["zifa_error"] = zifa_error
(DATA / "reference_v2.json").write_text(json.dumps(reference) + "\n")


# ---------------------------------------------------------------------------
# Step 7: printed summary, to check against the tables in data/README.md.
# ---------------------------------------------------------------------------
kb = lambda size: f"{size / 1024:>9.1f} KB"
print(f"cells = {n_rows}, genes = {n_cols}, nnz = {nnz}, density = {nnz / (n_rows * n_cols):.4f}")
prefix_nnz = counts[:, :ZIFA_GENES].nnz
print(f"first {ZIFA_GENES} genes: nnz = {prefix_nnz}, density = {prefix_nnz / (n_rows * ZIFA_GENES):.4f}")
print(f"largest count = {int(counts.data.max())}, library size {int(library_size.min())}..{int(library_size.max())}")
print(f"first genes: {genes[:8]}")
print(f"counts2000.bin        {kb(len(blob))}  ({len(blob)} bytes)")
print(f"counts2000.bin gzip -9{kb(len(gzip.compress(blob, 9)))}")
print(f"counts2000.bin sha256  {hashlib.sha256(blob).hexdigest()}")
for filename in ("genes2000.json", "reference_v2.json"):
    print(f"{filename:<22}{kb((DATA / filename).stat().st_size)}")
print(f"umap subset trustworthiness = {umap_reference['subset_trustworthiness']:.4f}")
print(f"umap full trustworthiness   = {umap_reference['full_trustworthiness']:.4f}")
print(f"rho[:5]   = {smooth_reference['rho']}")
print(f"sigma[:5] = {smooth_reference['sigma']}")
print(f"a = {ab_reference['a']:.6f}, b = {ab_reference['b']:.6f}")
if zifa_reference:
    print(f"zifa: {zifa_reference['genes_used']} genes, lambda = {zifa_reference['decay_coef']:.4f}, "
          f"trustworthiness = {zifa_reference['trustworthiness']:.4f}, fitted in {zifa_seconds:.0f} s")
else:
    print(f"zifa: null ({zifa_error})")
