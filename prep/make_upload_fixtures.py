"""Build the small files in test/fixtures/ that the upload code is tested with.

The page lets a visitor bring their own data: a 10x Genomics folder, a counts
CSV or a numeric CSV. This script makes one small example of each from 300 of
the PBMC3k cells, plus the answers scanpy gives for the 10x example, so the
JavaScript in src/preprocess.js and src/parsers/ can be checked against a
well-known implementation.

    test/fixtures/tiny_10x/matrix.mtx.gz     counts, Matrix Market, genes as rows
    test/fixtures/tiny_10x/features.tsv.gz   one line per row of the matrix: id, symbol, type
    test/fixtures/tiny_10x/barcodes.tsv.gz   one line per column of the matrix
    test/fixtures/tiny_10x/metadata.csv      barcode, cell_type, n_counts (rows shuffled)
    test/fixtures/tiny_counts.csv            the same cells x the 500 most-expressed genes, dense
    test/fixtures/tiny_numeric.csv           the same cells x 20 principal components
    test/fixtures/reference.json             scanpy's results on tiny_10x

Run from the repo root:  .venv/bin/python prep/make_upload_fixtures.py
It is deterministic: running it twice writes byte-identical files (the gzip
headers carry no timestamp, and every random choice comes from SEED).

What is NOT plain PBMC3k in these files, and why:
  - Only N_GENES of the 32,738 genes are kept, so that everything stays under
    1 MB. Most are genes with at least one count in the 300 cells, picked at
    random; N_EMPTY have no count at all (the min_cells filter needs something
    to remove).
  - Three "Antibody Capture" rows are added at the end of the matrix, with
    made-up counts. Real 10x v3 folders can hold them, and the parser has to
    leave them out; scanpy's results below are for the gene rows only.
  - Every count comes straight from sc.datasets.pbmc3k(); no cell is altered.
    Because only part of the genes is kept, some cells have fewer than 200
    genes left and are removed by the quality filter, as intended.
"""

import gzip
import importlib.metadata
import io
import json
from pathlib import Path

import numpy as np
import scanpy as sc
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "test" / "fixtures"
SEED = 42
N_CELLS = 300
N_GENES = 5200          # gene rows in tiny_10x (antibody rows not counted)
N_EMPTY = 150           # how many of them have no count in the 300 cells
N_DENSE_GENES = 500     # columns of tiny_counts.csv
N_PCS = 20              # columns of tiny_numeric.csv
MAX_TOTAL_BYTES = 1_000_000

# The same choices the page makes (src/ingest.js) and scanpy's tutorial makes.
MIN_GENES_PER_CELL = 200
MIN_CELLS_PER_GENE = 3
TARGET_SUM = 1e4
N_TOP_GENES = 2000
N_COMPONENTS = 50
MAX_VALUE = 10

# Made-up antibody rows: (id, name, mean count per cell).
ANTIBODIES = [("CD3_TotalSeqB", "CD3", 40.0), ("CD19_TotalSeqB", "CD19", 12.0), ("CD14_TotalSeqB", "CD14", 25.0)]

sc.settings.datasetdir = ROOT / "prep" / "cache"   # raw downloads go here (git-ignored), as in prepare_counts.py
sc.settings.verbosity = 0


def gz_bytes(text):
    """gzip `text` with no timestamp and no file name in the header, so the bytes never change."""
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0, compresslevel=9) as handle:
        handle.write(text.encode("ascii"))
    return buffer.getvalue()


def rounded(values, digits=6):
    """A (nested) list of floats rounded to `digits` significant digits: short JSON, same numbers."""
    return json.loads(json.dumps(np.asarray(values, dtype=float).tolist()), parse_float=lambda t: float(f"{float(t):.{digits}g}"))


def pick_cells_and_genes():
    """Choose the 300 cells and the genes, and return their counts.

    Returns (counts, barcodes, gene_ids, gene_symbols, cell_types, pcs):
      counts       scipy CSR, 300 x N_GENES, integer UMI counts, cells as rows
      barcodes     the 300 cell barcodes, in the order of sc.datasets.pbmc3k()
      gene_ids     Ensembl ids of the kept genes, in their original order
      gene_symbols their symbols (made unique by scanpy)
      cell_types   the louvain cluster name of each cell (pbmc3k_processed)
      pcs          300 x 50 principal components from pbmc3k_processed
    """
    raw = sc.datasets.pbmc3k()                       # 2,700 cells x 32,738 genes, raw UMI counts
    processed = sc.datasets.pbmc3k_processed()       # 2,638 cells with cell types and a PCA
    rng = np.random.default_rng(SEED)

    # Cells: 300 of the 2,638 that have a cell type, kept in the raw file's order.
    with_type = np.flatnonzero(raw.obs_names.isin(processed.obs_names))
    cells = np.sort(rng.choice(with_type, size=N_CELLS, replace=False))
    barcodes = list(raw.obs_names[cells])
    counts = sp.csr_matrix(raw.X[cells]).astype(np.int64)

    # Genes: mostly ones seen in these cells, plus a few that are not.
    per_gene = np.asarray(counts.sum(axis=0)).ravel()
    seen = np.flatnonzero(per_gene > 0)
    unseen = np.flatnonzero(per_gene == 0)
    genes = np.sort(np.concatenate([
        rng.choice(seen, size=N_GENES - N_EMPTY, replace=False),
        rng.choice(unseen, size=N_EMPTY, replace=False),
    ]))
    counts = counts[:, genes].tocsr()
    counts.sort_indices()

    in_processed = processed[barcodes]
    return (counts, barcodes, list(raw.var["gene_ids"].iloc[genes]), list(raw.var_names[genes]),
            list(in_processed.obs["louvain"].astype(str)), np.asarray(in_processed.obsm["X_pca"]))


def write_10x(counts, barcodes, gene_ids, gene_symbols, cell_types):
    """Write tiny_10x/ in the layout of Cell Ranger 3 and later ("v3").

    matrix.mtx.gz has one ROW per feature and one COLUMN per cell (the
    transpose of how scanpy and the page hold it), 1-based, sorted by column
    and then row, which is how Cell Ranger writes it.
    """
    folder = OUT / "tiny_10x"
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED + 1)
    antibody = np.stack([rng.poisson(mean, size=N_CELLS) for _, _, mean in ANTIBODIES], axis=1)   # 300 x 3
    full = sp.hstack([counts, sp.csr_matrix(antibody)]).tocsc()      # features as columns here; written as rows below
    by_cell = full.T.tocsc()                                         # features x cells, column (cell) after column
    by_cell.sort_indices()

    lines = ["%%MatrixMarket matrix coordinate integer general",
             '%metadata_json: {"software_version": "fixture", "format_version": 2}',
             f"{by_cell.shape[0]} {by_cell.shape[1]} {by_cell.nnz}"]
    for cell in range(by_cell.shape[1]):
        for at in range(by_cell.indptr[cell], by_cell.indptr[cell + 1]):
            lines.append(f"{by_cell.indices[at] + 1} {cell + 1} {by_cell.data[at]}")
    (folder / "matrix.mtx.gz").write_bytes(gz_bytes("\n".join(lines) + "\n"))

    features = [f"{gene_id}\t{symbol}\tGene Expression" for gene_id, symbol in zip(gene_ids, gene_symbols)]
    features += [f"{antibody_id}\t{name}\tAntibody Capture" for antibody_id, name, _ in ANTIBODIES]
    (folder / "features.tsv.gz").write_bytes(gz_bytes("\n".join(features) + "\n"))
    (folder / "barcodes.tsv.gz").write_bytes(gz_bytes("\n".join(barcodes) + "\n"))

    # metadata.csv: one row per cell, deliberately NOT in the order of
    # barcodes.tsv, so that joining by position instead of by barcode fails a test.
    totals = np.asarray(counts.sum(axis=1)).ravel()
    order = np.random.default_rng(SEED + 2).permutation(N_CELLS)
    rows = ["barcode,cell_type,n_counts"] + [f"{barcodes[i]},{cell_types[i]},{totals[i]}" for i in order]
    (folder / "metadata.csv").write_text("\n".join(rows) + "\n")


def write_csvs(counts, barcodes, gene_symbols, cell_types, pcs):
    """Write tiny_counts.csv (dense counts) and tiny_numeric.csv (principal components)."""
    per_gene = np.asarray(counts.sum(axis=0)).ravel()
    # The 500 genes with the most counts, in their original order (a stable
    # sort, so equal totals are settled by position and not by chance).
    top = np.sort(np.argsort(-per_gene, kind="stable")[:N_DENSE_GENES])
    dense = counts[:, top].toarray()
    rows = [",".join(["barcode"] + [gene_symbols[j] for j in top] + ["cell_type"])]
    for i in range(N_CELLS):
        rows.append(",".join([barcodes[i]] + [str(v) for v in dense[i]] + [cell_types[i]]))
    (OUT / "tiny_counts.csv").write_text("\n".join(rows) + "\n")

    rows = [",".join(["cell"] + [f"PC{k + 1}" for k in range(N_PCS)] + ["cell_type"])]
    for i in range(N_CELLS):
        rows.append(",".join([barcodes[i]] + [f"{v:.4f}" for v in pcs[i, :N_PCS]] + [cell_types[i]]))
    (OUT / "tiny_numeric.csv").write_text("\n".join(rows) + "\n")
    return top


def scanpy_reference(counts, barcodes, gene_symbols, dense_genes):
    """Run the standard scanpy workflow on the gene rows of tiny_10x and record the results.

    One step differs from the scanpy tutorial, on purpose, because the page
    does it this way (src/preprocess.js, qcFilter): each cell's library size is
    its total count over ALL genes, taken BEFORE genes are filtered. The
    tutorial calls normalize_total after filter_genes, which leaves the counts
    of the removed genes out of the total. The difference is small (genes seen
    in fewer than 3 cells hold few counts) and is recorded below.
    """
    adata = sc.AnnData(counts.astype(np.float32))
    adata.obs_names = barcodes
    adata.var_names = gene_symbols

    # --- quality filter: sc.pp.filter_cells, then sc.pp.filter_genes
    library_all = np.asarray(adata.X.sum(axis=1)).ravel()            # over all genes, before any filter
    genes_per_cell = np.asarray((adata.X > 0).sum(axis=1)).ravel()
    keep_cells, _ = sc.pp.filter_cells(adata, min_genes=MIN_GENES_PER_CELL, inplace=False)
    adata = adata[keep_cells].copy()
    keep_genes, cells_per_gene = sc.pp.filter_genes(adata, min_cells=MIN_CELLS_PER_GENE, inplace=False)
    adata = adata[:, keep_genes].copy()
    library = library_all[keep_cells]
    library_tutorial = np.asarray(adata.X.sum(axis=1)).ravel()       # what normalize_total would have used

    # --- normalize to 10,000 counts per cell and take log(1 + x)
    adata.X = sp.diags(TARGET_SUM / library) @ adata.X
    sc.pp.log1p(adata)
    log_matrix = adata.X.copy()

    # --- highly variable genes, Seurat flavor
    n_top = min(N_TOP_GENES, adata.n_vars)
    sc.pp.highly_variable_genes(adata, flavor="seurat", n_top_genes=n_top)
    stats = adata.var[["means", "dispersions", "dispersions_norm", "highly_variable"]]
    norm = np.nan_to_num(stats["dispersions_norm"].to_numpy(), nan=-np.inf)
    ranked = np.argsort(-norm, kind="stable")                         # most variable first
    hvg_local = [int(j) for j in ranked if stats["highly_variable"].iloc[j]]
    kept_gene_index = np.flatnonzero(keep_genes)                       # into the gene rows of tiny_10x
    hvg = [int(kept_gene_index[j]) for j in hvg_local]

    # --- scale and PCA on the highly variable genes, in rank order
    selected = adata[:, hvg_local].copy()
    sc.pp.scale(selected, max_value=MAX_VALUE)
    scaled = np.asarray(selected.X)
    sc.tl.pca(selected, n_comps=N_COMPONENTS, svd_solver="arpack")

    # --- the quality filter on the 500 genes of tiny_counts.csv. With so few
    # genes the page lowers min_genes to a tenth of the number of genes
    # (defaultMinGenes in src/preprocess.js): 50 instead of 200.
    dense = counts[:, dense_genes]
    dense_genes_per_cell = np.asarray((dense > 0).sum(axis=1)).ravel()
    dense_min_genes = min(MIN_GENES_PER_CELL, len(dense_genes) // 10)

    return {
        "about": "scanpy results on test/fixtures/tiny_10x (gene rows only). Written by prep/make_upload_fixtures.py.",
        "versions": {"scanpy": importlib.metadata.version("scanpy"), "numpy": np.__version__},
        "parameters": {"min_genes": MIN_GENES_PER_CELL, "min_cells": MIN_CELLS_PER_GENE, "target_sum": TARGET_SUM,
                       "flavor": "seurat", "n_top_genes": n_top, "max_value": MAX_VALUE, "n_comps": N_COMPONENTS,
                       "library_size": "total counts over all genes, before gene filtering"},
        "n_cells": N_CELLS,
        "n_genes": len(gene_symbols),
        "n_antibody_rows": len(ANTIBODIES),
        "nnz_genes": int(counts.nnz),
        "qc": {
            "genes_per_cell": genes_per_cell.astype(int).tolist(),
            "kept_cells": np.flatnonzero(keep_cells).astype(int).tolist(),      # indices into barcodes.tsv
            "kept_genes": kept_gene_index.astype(int).tolist(),                 # indices into the gene rows
            "library_size": library.astype(int).tolist(),                       # one per kept cell
            "library_size_after_gene_filter_max_difference": int(np.max(library - library_tutorial)),
        },
        "log1p": {
            "sum": float(log_matrix.sum()),
            "nnz": int(log_matrix.nnz),
            "first_row_first_values": rounded(log_matrix[0].data[:5]),
        },
        "hvg": {
            "genes": hvg,                                                       # gene-row indices, most variable first
            # scanpy's intermediate numbers for the first 10 kept genes, to debug against.
            "first_kept_genes": {
                "means": rounded(stats["means"].to_numpy()[:10]),
                "dispersions": rounded(stats["dispersions"].to_numpy()[:10]),
                "dispersions_norm": rounded(np.nan_to_num(stats["dispersions_norm"].to_numpy()[:10], nan=0.0)),
            },
        },
        "scale": {
            "first_5x5": rounded(scaled[:5, :5]),
            "min": float(scaled.min()),
            "max": float(scaled.max()),
        },
        "pca": {
            "variance_ratio": rounded(selected.uns["pca"]["variance_ratio"][:10]),
            "scores_first_5_rows": rounded(selected.obsm["X_pca"][:5], digits=7),
            # Column k of the scores, summarized, for the cosine test: all rows of the first 5 components.
            "scores_first_5_components": rounded(selected.obsm["X_pca"][:, :5].T, digits=7),
        },
        "tiny_counts_csv": {
            "genes": int(len(dense_genes)),
            "min_genes": int(dense_min_genes),
            "kept_cells": int((dense_genes_per_cell >= dense_min_genes).sum()),
            "kept_cells_at_200": int((dense_genes_per_cell >= MIN_GENES_PER_CELL).sum()),
        },
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    counts, barcodes, gene_ids, gene_symbols, cell_types, pcs = pick_cells_and_genes()
    write_10x(counts, barcodes, gene_ids, gene_symbols, cell_types)
    dense_genes = write_csvs(counts, barcodes, gene_symbols, cell_types, pcs)
    reference = scanpy_reference(counts, barcodes, gene_symbols, dense_genes)
    (OUT / "reference.json").write_text(json.dumps(reference, separators=(",", ":")) + "\n")

    total = 0
    for path in sorted(OUT.rglob("*")):
        if path.is_file():
            total += path.stat().st_size
            print(f"{path.relative_to(ROOT)!s:44} {path.stat().st_size:>9,} bytes")
    print(f"{'total':44} {total:>9,} bytes")
    assert total < MAX_TOTAL_BYTES, f"the fixtures must stay under {MAX_TOTAL_BYTES:,} bytes"
    qc = reference["qc"]
    print(f"cells kept by QC: {len(qc['kept_cells'])} of {N_CELLS}; genes kept: {len(qc['kept_genes'])} of {N_GENES}; "
          f"HVGs: {len(reference['hvg']['genes'])}; tiny_counts.csv cells kept: {reference['tiny_counts_csv']['kept_cells']} "
          f"(min_genes {reference['tiny_counts_csv']['min_genes']}; {reference['tiny_counts_csv']['kept_cells_at_200']} at 200)")
    print(f"scaled matrix range: {reference['scale']['min']:.3f} to {reference['scale']['max']:.3f}; "
          f"variance ratio of PC1..3: {reference['pca']['variance_ratio'][:3]}")


if __name__ == "__main__":
    main()
