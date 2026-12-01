# Data contract

Two prep scripts write the files in this folder once, and they are committed to the repo. The page (`main.js`, workers, renderer) and the Node tests read them. If you change a format here, change the prep script and every reader in the same commit.

| Script | Writes |
| --- | --- |
| `prep/prepare_pbmc3k.py` | `pca50.bin`, `meta.json`, `test_reference.json` |
| `prep/prepare_counts.py` | `counts2000.bin`, `genes2000.json`, `reference_v2.json` |

Row `i` is the same cell in every file: the order of `pbmc3k_processed().obs_names`.

Source: `scanpy.datasets.pbmc3k_processed()`, the public 10x Genomics PBMC3k dataset, already QC'd, normalized and reduced to 50 principal components. It contains no lab or patient data.

## `pca50.bin`: the t-SNE input

| Property | Value |
| --- | --- |
| Contents | `adata.obsm['X_pca']`, one row per cell |
| Shape | N = 2,638 rows × D = 50 columns |
| Type | 32-bit float (`float32`), little-endian |
| Layout | Row-major: all 50 values for cell 0, then cell 1, and so on |
| Header | None. The file is exactly 2,638 × 50 × 4 = 527,600 bytes |

Reading it in the browser:

```js
const buf = await (await fetch('data/pca50.bin')).arrayBuffer();
const flat = new Float32Array(buf);                 // length N * D
const X = Array.from({ length: N }, (_, i) =>       // N rows of D, as tsne.js expects
  Float64Array.from(flat.subarray(i * D, (i + 1) * D)));
```

Row `i` here is the same cell as `labels[i]` in `meta.json`.

## `meta.json`: labels, names and colors

```json
{
  "n": 2638,
  "d": 50,
  "labels": [0, 2, 0, 1, ...],
  "labelNames": ["CD4 T cells", "CD14+ Monocytes", "B cells", "CD8 T cells",
                 "NK cells", "FCGR3A+ Monocytes", "Dendritic cells", "Megakaryocytes"],
  "colors": ["#rrggbb", "..."]
}
```

| Field | Type | Meaning |
| --- | --- | --- |
| `n` | integer | Number of cells. Must equal the row count of `pca50.bin` (2,638) |
| `d` | integer | Columns per cell (50) |
| `labels` | integer array, length `n` | Cell-type code for each row, in the same order as `pca50.bin` |
| `labelNames` | string array | Name for each code: `labelNames[labels[i]]` is cell i's type |
| `colors` | string array, same length as `labelNames` | `#rrggbb` color for each code. Taken from `adata.uns['louvain_colors']` when present, otherwise a fixed colorblind-safe palette |

Expected cell types and counts, from the Louvain clusters in `pbmc3k_processed`. The prep script prints the real counts; check them against this table and fix the table if they differ.

| Code | Cell type | Cells |
| --- | --- | --- |
| 0 | CD4 T cells | 1,144 |
| 1 | CD14+ Monocytes | 480 |
| 2 | B cells | 342 |
| 3 | CD8 T cells | 316 |
| 4 | NK cells | 154 |
| 5 | FCGR3A+ Monocytes | 150 |
| 6 | Dendritic cells | 37 |
| 7 | Megakaryocytes | 15 |
| | **Total** | **2,638** |

## `test_reference.json`: the answer key for test 5

Used only by the Node tests, never by the page.

```json
{
  "indices": [3, 17, 21, ...],
  "perplexity": 30,
  "k": 10,
  "sklearn_embedding": [[x, y], ...],
  "sklearn_kl": 0.0,
  "sklearn_trustworthiness": 0.0
}
```

| Field | Meaning |
| --- | --- |
| `indices` | 600 row numbers into `pca50.bin`, picked with `numpy.random.default_rng(0)` and sorted ascending. The test subset is `X[indices]` |
| `perplexity`, `k` | Settings used for the reference run and for the trustworthiness score |
| `sklearn_embedding` | scikit-learn's 2D result on the subset, one `[x, y]` per index, in the same order |
| `sklearn_kl` | scikit-learn's final KL divergence |
| `sklearn_trustworthiness` | `sklearn.manifold.trustworthiness(X[indices], embedding, n_neighbors=10)` |

The reference run is `TSNE(n_components=2, perplexity=30, init='pca', method='exact', random_state=0, learning_rate='auto')`. Use `method='exact'` because `tsne.js` is exact t-SNE; scikit-learn's default Barnes-Hut approximation would not be a fair comparison.

## Checks the prep script must pass

- `pca50.bin` is exactly 527,600 bytes, and its first three floats match `X[0, :3]` in Python.
- `len(labels) == n`, every label is between 0 and `len(labelNames) - 1`, and `len(colors) == len(labelNames)`.
- Running the script twice produces byte-identical `pca50.bin` and `meta.json`.

## `counts2000.bin`: raw counts for the 2,000 most variable genes

For methods that model counts directly (ZIFA now, others later). `pca50.bin` cannot be used for that: it is normalized, scaled and rotated, so it no longer has zeros or integers in it.

Source: `scanpy.datasets.pbmc3k()`, the raw 10x matrix (2,700 cells × 32,738 genes), cut down to the 2,638 cells of `pbmc3k_processed()` in the same order, and to the 2,000 highly variable genes picked by `sc.pp.highly_variable_genes(flavor='seurat_v3', n_top_genes=2000)` on those raw counts. The columns are sorted most variable first, so "the top G genes" is always the first G columns: the ZIFA tab uses G = 500.

The matrix is sparse (about 90% of it is zero), so it is stored in CSR ("compressed sparse row") form: only the nonzero counts, row after row. Cells are rows.

| Property | Value |
| --- | --- |
| Shape | nRows = 2,638 cells × nCols = 2,000 genes |
| Stored entries (nnz) | 502,846 (density 0.0953). The first 500 columns hold 178,045 of them |
| Values | Raw integer UMI counts, 1 to 419. A zero is never stored |
| Byte order | Little-endian throughout, no padding |
| Size | 2,021,956 bytes (692,239 bytes after `gzip -9`, which is roughly what GitHub Pages sends) |

Byte layout:

| Offset (bytes) | Length (bytes) | Type | Contents |
| --- | --- | --- | --- |
| 0 | 4 | 4 ASCII bytes | Magic: `CSR1` |
| 4 | 4 | `uint32` | nRows (2,638) |
| 8 | 4 | `uint32` | nCols (2,000) |
| 12 | 4 | `uint32` | nnz (502,846) |
| 16 | 4 × (nRows + 1) | `uint32[nRows + 1]` | `indptr`: row i's entries are positions `indptr[i]` up to, not including, `indptr[i + 1]`. `indptr[0]` is 0 and `indptr[nRows]` is nnz |
| 16 + 4 × (nRows + 1) | 2 × nnz | `uint16[nnz]` | `indices`: the gene column of each entry, ascending within a row |
| 16 + 4 × (nRows + 1) + 2 × nnz | 2 × nnz | `uint16[nnz]` | `data`: the count of each entry |

The file is exactly 16 + 4 × (nRows + 1) + 4 × nnz bytes.

Reading it in the browser:

```js
const buffer = await (await fetch('data/counts2000.bin')).arrayBuffer();

// The header mixes text and numbers, so read it with a DataView.
const header = new DataView(buffer, 0, 16);
const magic = String.fromCharCode(header.getUint8(0), header.getUint8(1), header.getUint8(2), header.getUint8(3));
if (magic !== 'CSR1') throw new Error(`counts2000.bin: expected magic "CSR1", got "${magic}"`);
const nRows = header.getUint32(4, true);     // true = little-endian
const nCols = header.getUint32(8, true);
const nnz = header.getUint32(12, true);

// Where each section starts.
const indptrAt = 16;
const indicesAt = indptrAt + 4 * (nRows + 1);
const dataAt = indicesAt + 2 * nnz;
if (buffer.byteLength !== dataAt + 2 * nnz) throw new Error('counts2000.bin: wrong length for its header');
// A typed-array view must start at a multiple of its element size (4 for
// Uint32Array, 2 for Uint16Array) or the constructor throws a RangeError.
// These offsets always are: 16 + 4 x (nRows + 1) is a multiple of 4, and
// adding 2 x nnz keeps it even. Check anyway, so that a future format change
// fails with a clear message. (The other way out is to copy: buffer.slice(at,
// at + length) starts a new buffer at offset 0, which is always aligned.)
if (indptrAt % 4 !== 0 || indicesAt % 2 !== 0 || dataAt % 2 !== 0) {
  throw new Error('counts2000.bin: a section does not start on an aligned offset');
}

// Views into the downloaded buffer: nothing is copied.
const indptr = new Uint32Array(buffer, indptrAt, nRows + 1);
const indices = new Uint16Array(buffer, indicesAt, nnz);
const data = new Uint16Array(buffer, dataAt, nnz);

// The counts of cell i:
for (let at = indptr[i]; at < indptr[i + 1]; at++) {
  const gene = indices[at];    // column, 0 .. nCols - 1
  const count = data[at];      // 1 or more
}
```

Typed arrays use the byte order of the machine, which is little-endian on every platform browsers run on today (x86, ARM), so the views above read the file as written. `test/countsFormat.test.js` runs this same loader in Node against the committed file.

## `genes2000.json`: what the columns are, and each cell's library size

```json
{
  "genes": ["PPBP", "LYZ", "S100A9", ...],
  "librarySize": [2421, 4903, 3149, ...],
  "hvgRank": [0, 1, 2, ...]
}
```

| Field | Type | Meaning |
| --- | --- | --- |
| `genes` | string array, length 2,000 | Gene symbol of each column of `counts2000.bin`, in column order |
| `librarySize` | integer array, length 2,638 | Each cell's total count over **all 32,738 genes**, not just these 2,000 (561 to 8,931). Row order. Use it to normalize: counts per 10,000 = `count / librarySize[i] * 10000` |
| `hvgRank` | integer array, length 2,000 | Variance rank of each column (`highly_variable_rank` from scanpy): 0 = most variable. The columns are already sorted by it, so `hvgRank[j] == j`; it is written out so a reader does not have to take that on trust |

## `reference_v2.json`: answer keys for the UMAP and ZIFA tests

Used only by the Node tests, never by the page. Everything in it was computed from `pca50.bin` and `counts2000.bin` as committed, on the same 600 test cells as `test_reference.json`.

```json
{
  "indices": [3, 17, 21, ...],
  "k": 10,
  "umap": {
    "settings": {"n_neighbors": 15, "min_dist": 0.1, "random_state": 0, "init": "spectral", "n_epochs": 500, "spread": 1.0, "negative_sample_rate": 5, "learning_rate": 1.0},
    "version": "0.6.0",
    "subset_embedding": [[x, y], ...],
    "subset_trustworthiness": 0.0,
    "full_embedding_at_indices": [[x, y], ...],
    "full_trustworthiness": 0.0
  },
  "smooth_knn": {
    "k": 15, "n_iter": 64, "local_connectivity": 1.0, "bandwidth": 1.0,
    "mean_distance": 0.0,
    "knn_indices": [[0, ...], ...],
    "knn_dists": [[0.0, ...], ...],
    "rho": [0.0, ...],
    "sigma": [0.0, ...]
  },
  "ab": {"spread": 1.0, "min_dist": 0.1, "a": 0.0, "b": 0.0},
  "zifa": {"genes": 500, "genes_used": 500, "k": 2, "transform": "...", "p0_thresh": 1.0, "decay_coef": 0.0, "latent": [[z1, z2], ...], "trustworthiness": 0.0}
}
```

| Field | Meaning |
| --- | --- |
| `indices` | The same 600 row numbers as `test_reference.json` (copied from it) |
| `k` | Neighborhood size of every trustworthiness score in this file (10) |
| `umap.settings`, `umap.version` | The umap-learn call: `umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=0, init='spectral')`, with the other defaults written out, and the library version |
| `umap.subset_embedding` | umap-learn fitted on the 600 test cells alone (`pca50[indices]`): one `[x, y]` per index, same order. This is the run the Node test repeats in JS |
| `umap.subset_trustworthiness` | `sklearn.manifold.trustworthiness(pca50[indices], subset_embedding, n_neighbors=10)` |
| `umap.full_embedding_at_indices` | umap-learn fitted on all 2,638 cells; the rows of that embedding for the 600 test cells |
| `umap.full_trustworthiness` | Trustworthiness of that full embedding against all of `pca50`. The UMAP tab should land near this number |
| `smooth_knn.k`, `n_iter`, `local_connectivity`, `bandwidth` | The arguments of `umap.umap_.smooth_knn_dist` |
| `smooth_knn.knn_indices`, `knn_dists` | For cells 0 to 4: the 15 nearest cells in the full `pca50` data and their Euclidean distances (not squared), nearest first. As in umap-learn, the list starts with the cell itself at distance 0, so k = 15 means the cell plus its 14 nearest others. Exact brute-force neighbors, float64 |
| `smooth_knn.mean_distance` | Mean of all 2,638 × 15 kNN distances: the number umap-learn's minimum-sigma rule (`MIN_K_DIST_SCALE`) multiplies by 0.001 |
| `smooth_knn.rho`, `sigma` | `smooth_knn_dist(knn_dists, 15)` for cells 0 to 4, computed on all cells. `rho[i]` is the distance to cell i's nearest other cell; `sigma[i]` is the width found by the binary search. umap-learn stores both as float32, so a float64 port agrees to about 1e-7, not to the last bit |
| `ab.a`, `ab.b` | `umap.umap_.find_ab_params(1.0, 0.1)`: the curve `1 / (1 + a d^(2b))` fitted for spread 1 and min_dist 0.1 |
| `zifa` | `null` if the reference ZIFA code could not be installed or run (then `zifa_error` says why). Otherwise the fit of `ZIFA.block_ZIFA.fitModel(Y, 2, p0_thresh=1.0)` from github.com/epierson9/ZIFA on all 2,638 cells |
| `zifa.genes`, `genes_used` | Columns given to ZIFA (the first 500 of `counts2000.bin`) and how many it kept. `p0_thresh=1.0` asks it to keep all of them; its default would drop genes that are zero in more than 95% of cells |
| `zifa.transform` | `Y = log2(1 + count / librarySize * 10000)`. A count of 0 stays exactly 0, which is what ZIFA treats as a possible dropout |
| `zifa.decay_coef` | The fitted lambda of the dropout model `P(zero) = exp(-lambda x^2)` |
| `zifa.latent` | The 2D latent position `E[z]` of the 600 test cells, same order as `indices`. A latent space is only defined up to rotation and reflection, so compare with a Procrustes fit, not coordinate by coordinate |
| `zifa.trustworthiness` | Trustworthiness of the full 2,638-cell latent against `pca50` at k = 10 |

## Checks the counts prep script must pass

`prep/prepare_counts.py` asserts all of these, and prints a summary to compare with the tables above.

- The 2,638 processed barcodes all exist in the raw matrix, and the rows are in `pbmc3k_processed().obs_names` order.
- Raw counts are integers, the largest fits in `uint16`, and exactly 2,000 genes are selected with ranks 0 to 1,999.
- `counts2000.bin` is exactly 16 + 4 × (nRows + 1) + 4 × nnz bytes and reads back to the same matrix.
- No cell has more counts in the 2,000 genes than its `librarySize`.
- Determinism: the script builds the bytes of `counts2000.bin` twice from scratch and requires them to be identical. Running the script twice also produces a byte-identical `counts2000.bin` and `genes2000.json` (compare the printed sha256).
