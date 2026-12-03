# Data contract

Two prep scripts write the files in this folder once, and they are committed to the repo. The page (`main.js`, workers, renderer) and the Node tests read them. If you change a format here, change the prep script and every reader in the same commit.

| Script | Writes |
| --- | --- |
| `prep/prepare_pbmc3k.py` | `pca50.bin`, `meta.json`, `test_reference.json` |
| `prep/prepare_counts.py` | `counts2000.bin`, `genes2000.json`, `reference_v2.json` |

Row `i` is the same cell in every file: the order of `pbmc3k_processed().obs_names`.

Source: `scanpy.datasets.pbmc3k_processed()`, the public 10x Genomics PBMC3k dataset, already QC'd, normalized and reduced to 50 principal components. It contains no lab or patient data.

## Frames: what a worker sends the page while it runs

Not a file, but the one data format every tab shares. While a run goes, its worker posts

```js
{ type: 'frame', runId, iter, positions, dims, ...the algorithm's own numbers }
```

| Field | Meaning |
| --- | --- |
| `dims` | Coordinates per cell: 2, or 3 for a 3D picture |
| `positions` | `Float32Array(dims * N)`, interleaved `[x0, y0, (z0), x1, y1, (z1), ...]`, transferred (not copied) |

Every worker posts `dims: 2` for now. The page stores `dims` with each tab's last frame; the 2D renderer (`src/renderer.js`) refuses anything else with an error rather than draw it wrong, and scoring (`src/metrics.js`) takes `dims` so that trustworthiness and neighbors kept are measured on all of a picture's coordinates.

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

## `reference_3d.json`: answer keys for the 3D pictures

Written by `prep/make_3d_reference.py` from `pca50.bin` and the 600 cells listed in `test_reference.json`. Used only by the Node tests.

| Field | Meaning |
| --- | --- |
| `k` | Neighborhood size of the trustworthiness scores (10) |
| `tsne.settings` | `TSNE(n_components=3, perplexity=30, init='pca', method='exact', random_state=0, learning_rate='auto')`, and the scikit-learn version |
| `tsne.kl` | scikit-learn's final KL divergence |
| `tsne.trustworthiness` | `trustworthiness(X[indices], embedding, n_neighbors=10)` |
| `umap.settings` | `umap.UMAP(n_components=3, n_neighbors=15, min_dist=0.1, random_state=0)`, and the umap-learn version |
| `umap.trustworthiness` | The same score for umap-learn's 3D layout |

`test/tsneND.test.js` checks that `src/tsneND.js` in 3D, started from PCA, reaches a trustworthiness within 0.02 of scikit-learn's; `test/umap3d.test.js` does the same for `src/umap.js` with `nComponents: 3` against umap-learn. The pictures themselves are not compared: different optimizers reach different, equally good layouts.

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

## Your own data

The files above are the built-in dataset. A visitor can replace it with their own ("Use your own data" on the page). This section says what the page accepts and exactly what it does to it. The code is `src/parsers/` (reading), `src/preprocess.js` (the numerical steps) and `src/ingest.js` (the pipeline); `test/fixtures/` holds small examples of each format, written by `prep/make_upload_fixtures.py`, with scanpy's results for comparison in `test/fixtures/reference.json`.

**Privacy.** Files are read in the browser tab, by a Web Worker of the page, straight from the visitor's disk. Nothing is uploaded: the page makes no request with their contents, and the site has no server to send them to. Closing the tab discards everything.

### Accepted formats

| What | Files | Notes |
| --- | --- | --- |
| A 10x Genomics folder | `matrix.mtx`, `barcodes.tsv`, and `features.tsv` (or `genes.tsv`, its name before Cell Ranger 3), each plain or `.gz`. An optional prefix such as `sample1_` is fine if all three share it | Chosen together, or dropped as a folder. The matrix must be Matrix Market "coordinate", "integer" or "real", "general". If `features.tsv` has a type column, only "Gene Expression" rows are used |
| ... plus metadata | Any one `.csv`, `.tsv` or `.txt` next to the three | Joined to the cells by barcode. The barcode column is found automatically (the column with the most matches; a missing or extra `-1` suffix is tolerated). Text columns, and whole-number columns with at most 50 different values, become label columns. Cells without a line get the label "(no metadata)" |
| A table of counts | One CSV or TSV (comma, tab or semicolon; plain or `.gz`) with at least 200 columns of whole numbers that are not negative | A line per cell, or a line per gene with the cells as columns (the layout can be switched in the preview) |
| A table of other numbers | One CSV or TSV of anything else numeric: principal components, protein levels | At least 2 numeric columns. No raw counts, so the ZIFA tab is disabled |

Text columns of a table can be label columns; one column can be the cell names. Quoted fields (RFC 4180), `\n` and `\r\n` line ends and a byte order mark are handled. Missing values (empty, `NA`, `NaN`, `null`) in a number column stop the load by default; the preview offers "drop that line" and "read it as 0".

### Limits

| Limit | Value | What happens beyond it |
| --- | --- | --- |
| Total size of the files | 2 GB | Refused before reading. Above 500 MB the page warns that it will take a while |
| Size declared by a matrix or table | 40,000 genes, 200,000 cells | Refused from the header, before the body is read |
| Cells kept | 5,000 (1,000 to 5,000, chosen in the dialog; the dialog starts at 3,000 on a device that reports 4 GB of memory or less) | The rest are left out by seeded subsampling, decided before the large file is parsed, so their entries are never held in memory |
| Cells needed | 30 after the quality filter | The load stops with a message |
| Memory of one run | 600 MB (300 MB on a device that reports 4 GB or less) | The tab refuses to start and says how many cells would fit |

### What is done to counts

The steps follow scanpy's standard workflow. Every step is checked against scanpy 1.13 on `test/fixtures/tiny_10x`.

| Step | scanpy equivalent | Here (`src/preprocess.js`) |
| --- | --- | --- |
| Subsample to the cap | (none) | `subsample`: seeded, uniform, or in proportion to a label column (`stratifiedSubsample`) |
| Remove cells with few genes | `sc.pp.filter_cells(min_genes=200)` | `qcFilter` |
| Remove genes in few cells | `sc.pp.filter_genes(min_cells=3)` | `qcFilter`, counted among the kept cells, as scanpy does |
| Normalize | `sc.pp.normalize_total(target_sum=1e4)`, `sc.pp.log1p` | `normalizeLog1p`: `ln(1 + count / librarySize * 10000)` |
| Select genes | `sc.pp.highly_variable_genes(flavor='seurat', n_top_genes=2000)` | `highlyVariableGenes` |
| Scale | `sc.pp.scale(max_value=10)` | `scaleDense`: mean 0, variance 1 (n - 1), clipped to ±10 |
| Reduce | `sc.tl.pca(n_comps=50)` | `randomizedPCA` |
| Labels, if there are none | (none) | `kmeans` on the 50 components, k = 8 by default |

Deviations from scanpy, all on purpose:

1. **Library size.** Each cell's total is taken over all genes, before genes are filtered. scanpy's tutorial normalizes after `filter_genes`, which leaves the removed genes' counts out of the total. The difference is a handful of counts per cell; `reference.json` records the largest.
2. **The gene threshold for narrow tables.** `min_genes` is 200, lowered to a tenth of the number of genes when the data has fewer than 2,000 genes (`defaultMinGenes`). A 500-gene table would otherwise lose most of its cells.
3. **PCA** is randomized subspace iteration (Halko, Martinsson & Tropp 2011, Algorithms 4.4 and 5.1), not ARPACK. The number of power iterations is 10 for small data and 4 at 5,000 cells x 2,000 genes (`choosePowerIters`). On the fixture, the first five components match scanpy's with a cosine above 0.9999 and the variance ratios within 1e-3.
4. **Sign of the components.** Each is flipped so that its largest loading is positive, which is also what scanpy (through scikit-learn) does.
5. **Highly variable genes.** Exactly 2,000 are returned; scanpy returns more when values tie at the cutoff. The logarithm is undone in 64-bit arithmetic where scanpy uses 32. On the fixture the result is scanpy's 2,000 genes, each at the same rank.
6. **Subsampling and k-means** have no counterpart in the scanpy workflow. In proportion to a label column means: each category keeps its share of the cells, rounded by the largest-remainder method, and at least one cell. If the column has more categories than cells are kept, one of each is impossible; the sample is then uniform, and the notes say so.

The Dataset keeps the **raw counts of the selected genes only**, most variable first, with each cell's library size: the same layout and meaning as `counts2000.bin` and `genes2000.json` above, so the ZIFA tab reads uploaded counts exactly as it reads PBMC3k's (it takes the first 500 columns, or all of them if there are fewer).

### What is done to other numbers

Nothing is normalized. With at most 50 columns, each column has its mean subtracted and the table is used as it is. With more, each column is scaled to mean 0 and variance 1 and reduced to 50 components by the same PCA.

### What the page records

Everything above that actually happened to a dataset is written, in sentences, in "About this dataset" under the legend: what was read, what the metadata join matched, how many cells were subsampled and how, what the quality filter removed, how genes were selected, what the PCA kept, and an estimate of peak memory.

### Functions first left for the author, and their stand-ins

Two functions of `src/preprocess.js`, `highlyVariableGenes` and `stratifiedSubsample`, were marked (YOU WRITE) and began as stubs. Both are written now, by Claude at the author's request; the header of each says so. The stand-ins they had are still in the code: if either body is ever `throw new Error('TODO: implement')` again, the page uses its stand-in and says so in the notes:

| Function | Stand-in | Note shown |
| --- | --- | --- |
| `highlyVariableGenes` | `varianceRanking`: genes ranked by the variance of their log-normalized values | "Gene selection: simple variance ranking (highlyVariableGenes not written yet)." |
| `stratifiedSubsample` | uniform sampling | "Subsampled ... (seed 42, uniform: stratifiedSubsample not written yet)." |

The variance ranking is a different selection, not an approximation of the Seurat one: on the fixture it shares 932 of 2,000 genes with scanpy, where `highlyVariableGenes` returns all 2,000.
