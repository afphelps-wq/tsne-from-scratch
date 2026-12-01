# Data contract

The prep script (`prep/prepare_pbmc3k.py`) writes the files in this folder once, and they are committed to the repo. The page (`main.js`, worker, renderer) and the Node tests read them. If you change a format here, change the prep script and every reader in the same commit.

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
