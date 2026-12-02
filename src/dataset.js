// The Dataset: the one shape of data every tab reads from, whether it is the
// built-in PBMC3k cells or a file the visitor brought.
//
//   { id, name,                               // 'pbmc3k', 'PBMC3k'
//     source: 'builtin' | 'upload',
//     n, d,                                   // cells, and numbers per cell
//     pca: Float32Array(n * d),               // row after row: what t-SNE, UMAP, scvis and the scoring use
//     labelColumns: [{ name,                  // 'Cell types'
//                      codes: Int32Array(n),  // one category number per cell
//                      categories: string[],  // the name of each category number
//                      colors: string[] }],   // '#rrggbb' for each category
//     activeLabel,                            // which labelColumns entry colors the cells; -1 = no labels
//     cellIds: string[] | null,               // barcodes or row names, for the tooltip
//     counts: { nRows, nCols, nnz, indptr, indices, data } | null,
//                                             // raw counts, sparse, one row per cell (CSR, as parseCsr
//                                             // in data.js returns it; see there for how to read it)
//     genes: { genes, librarySize, hvgRank } | null,
//                                             // what the columns of `counts` are: the same three fields
//                                             // as data/genes2000.json
//     notes: string[],                        // what was done to the data, in sentences for the page:
//                                             // "Subsampled 12,000 -> 5,000 cells (seed 42)"
//     loadCounts: null | () => Promise<{ counts, genes }> }
//
// One field is not in the list the page's other code needs to know about:
// `loadCounts`. The built-in dataset's counts are a 2 MB download that most
// visitors never need (only the ZIFA tab reads them), so its Dataset starts
// with counts = null and genes = null and carries a function that fetches
// them. ensureCounts(ds) calls it, once, the first time a tab asks. For an
// uploaded dataset loadCounts is null: its counts are there from the start,
// or it has none.
//
// Because of that, "does this dataset have counts?" is hasCounts(ds), which
// is true if they are in memory OR can be fetched, and not just
// `ds.counts !== null`.
//
// Nothing here touches the DOM, so everything is tested in Node
// (test/dataset.test.js).

import { load } from './data.js';
import { NO_LABEL_COLOR } from './palette.js';

const HEX_COLOR = /^#[0-9a-f]{6}$/i;

/**********************************************
 *                 Checking                   *
 **********************************************/

// checkDataset(ds)
// What it is for: makes sure a Dataset keeps every promise in the list at the
//   top of this file before the page hands it to the tabs. A wrong length or
//   an out-of-range code would otherwise show up much later, as a wrong
//   color, a blank plot or a crash inside a worker.
// Input:  ds = a Dataset.
// Output: the same object, unchanged. Throws an Error that says which field
//   is wrong and what was expected.
// Cost:   O(n x d + nnz + n x columns) time: one pass over every array.
//   O(genes) extra memory, for the check that hvgRank is a permutation.
export function checkDataset(ds) {
  const fail = (text) => { throw new Error(`Dataset${ds && ds.name ? ` "${ds.name}"` : ''}: ${text}`); };
  if (!ds || typeof ds !== 'object') fail('expected an object.');

  const isText = (value) => typeof value === 'string' && value.length > 0;
  const whole = (value) => Number.isInteger(value) && value > 0;
  if (!isText(ds.id)) fail('id must be a non-empty string.');
  if (!isText(ds.name)) fail('name must be a non-empty string.');
  if (ds.source !== 'builtin' && ds.source !== 'upload') fail(`source must be 'builtin' or 'upload', got ${JSON.stringify(ds.source)}.`);
  if (!whole(ds.n) || !whole(ds.d)) fail(`n and d must be positive whole numbers, got ${ds.n} and ${ds.d}.`);
  const { n, d } = ds;

  // --- pca: n rows of d finite numbers
  if (!(ds.pca instanceof Float32Array)) fail('pca must be a Float32Array.');
  if (ds.pca.length !== n * d) fail(`pca holds ${ds.pca.length} numbers, but n x d = ${n} x ${d} = ${n * d}.`);
  for (let at = 0; at < ds.pca.length; at++) {
    if (!Number.isFinite(ds.pca[at])) fail(`pca has a value that is not a finite number (cell ${Math.floor(at / d)}, column ${at % d}).`);
  }

  // --- labelColumns: each one a code per cell into its own categories
  if (!Array.isArray(ds.labelColumns)) fail('labelColumns must be a list.');
  ds.labelColumns.forEach((column, at) => {
    const where = `label column ${at}${column && isText(column.name) ? ` ("${column.name}")` : ''}`;
    if (!column || !isText(column.name)) fail(`${where}: name must be a non-empty string.`);
    if (!(column.codes instanceof Int32Array) || column.codes.length !== n) fail(`${where}: codes must be an Int32Array with one entry per cell (${n}).`);
    if (!Array.isArray(column.categories) || column.categories.length === 0 || !column.categories.every((name) => typeof name === 'string')) {
      fail(`${where}: categories must be a non-empty list of strings.`);
    }
    if (!Array.isArray(column.colors) || column.colors.length !== column.categories.length) {
      fail(`${where}: colors must have one entry per category (${column.categories.length}).`);
    }
    if (!column.colors.every((color) => HEX_COLOR.test(color))) fail(`${where}: every color must look like #rrggbb.`);
    const c = column.categories.length;
    for (let i = 0; i < n; i++) {
      const code = column.codes[i];
      if (code < 0 || code >= c) fail(`${where}: cell ${i} has code ${code}, but the categories are numbered 0 to ${c - 1}.`);
    }
  });
  if (!Number.isInteger(ds.activeLabel) || ds.activeLabel < -1 || ds.activeLabel >= ds.labelColumns.length) {
    fail(`activeLabel must be -1 (no labels) or the index of a label column (0 to ${ds.labelColumns.length - 1}), got ${ds.activeLabel}.`);
  }

  // --- cellIds: null, or one name per cell
  if (ds.cellIds !== null) {
    if (!Array.isArray(ds.cellIds) || ds.cellIds.length !== n) fail(`cellIds must be null or a list with one entry per cell (${n}).`);
    if (!ds.cellIds.every((id) => typeof id === 'string')) fail('every cell id must be a string.');
  }

  // --- counts and genes: both or neither
  if ((ds.counts === null) !== (ds.genes === null)) fail('counts and genes must both be present or both be null.');
  if (ds.counts !== null) {
    checkCsr(ds.counts, n, fail);
    checkGeneInfo(ds.genes, n, ds.counts.nCols, fail);
  }

  if (!Array.isArray(ds.notes) || !ds.notes.every((note) => typeof note === 'string')) fail('notes must be a list of strings.');
  if (ds.loadCounts !== null && typeof ds.loadCounts !== 'function') fail('loadCounts must be null or a function.');
  return ds;
}

// checkCsr(counts, n, fail)
// What it is for: the part of checkDataset that reads the sparse count
//   matrix. CSR ("compressed sparse row") is three arrays; see parseCsr in
//   data.js for how to read them. The rules checked here are the ones every
//   reader of the matrix relies on:
//     - one row per cell;
//     - indptr starts at 0, ends at nnz and never goes down (row i owns the
//       entries from indptr[i] up to indptr[i + 1]);
//     - every column number is below nCols, and within a row the columns go
//       strictly up (so there are no duplicates, and "the first G columns" of
//       a row are a prefix of it, which is how zifa.js takes the top G genes);
//     - every stored count is a positive number: a zero is never stored.
// Input:  counts = { nRows, nCols, nnz, indptr, indices, data };
//         n = the dataset's number of cells; fail(text) throws.
// Cost:   O(n + nnz) time, O(1) memory.
function checkCsr(counts, n, fail) {
  const { nRows, nCols, nnz, indptr, indices, data } = counts;
  if (nRows !== n) fail(`counts has ${nRows} rows, but the dataset has ${n} cells.`);
  if (!(Number.isInteger(nCols) && nCols > 0)) fail(`counts.nCols must be a positive whole number, got ${nCols}.`);
  if (!(Number.isInteger(nnz) && nnz >= 0)) fail(`counts.nnz must be a whole number, got ${nnz}.`);
  const isIntArray = (array) => ArrayBuffer.isView(array) && !(array instanceof DataView);
  if (!isIntArray(indptr) || indptr.length !== nRows + 1) fail(`counts.indptr must be a typed array of ${nRows + 1} entries.`);
  if (!isIntArray(indices) || indices.length !== nnz) fail(`counts.indices must be a typed array of nnz = ${nnz} entries.`);
  if (!isIntArray(data) || data.length !== nnz) fail(`counts.data must be a typed array of nnz = ${nnz} entries.`);
  if (indptr[0] !== 0 || indptr[nRows] !== nnz) fail(`counts.indptr must start at 0 and end at nnz (${nnz}).`);
  for (let i = 0; i < nRows; i++) {
    if (indptr[i + 1] < indptr[i]) fail(`counts.indptr goes down at row ${i}.`);
    for (let at = indptr[i]; at < indptr[i + 1]; at++) {
      if (indices[at] >= nCols) fail(`counts: row ${i} names column ${indices[at]}, but there are only ${nCols} columns.`);
      if (at > indptr[i] && indices[at] <= indices[at - 1]) fail(`counts: the columns of row ${i} are not in strictly rising order.`);
      if (!(data[at] > 0)) fail(`counts: row ${i} stores the value ${data[at]}; only positive counts are stored.`);
    }
  }
}

// checkGeneInfo(genes, n, nCols, fail)
// What it is for: the part of checkDataset for `genes`: one symbol per column
//   of the counts, one library size per cell, and hvgRank a permutation of
//   0 .. nCols - 1 (every rank used exactly once).
// Cost:   O(n + nCols) time, O(nCols) memory (one byte per column).
function checkGeneInfo(genes, n, nCols, fail) {
  if (!genes || !Array.isArray(genes.genes) || genes.genes.length !== nCols) fail(`genes.genes must list one symbol per count column (${nCols}).`);
  if (!genes.genes.every((symbol) => typeof symbol === 'string' && symbol.length > 0)) fail('genes.genes: every gene needs a non-empty name.');
  const sizes = genes.librarySize;
  if (!sizes || sizes.length !== n) fail(`genes.librarySize must have one entry per cell (${n}).`);
  for (let i = 0; i < n; i++) {
    if (!(sizes[i] > 0)) fail(`genes.librarySize: cell ${i} has total ${sizes[i]}; every cell needs a positive total count.`);
  }
  const rank = genes.hvgRank;
  if (!rank || rank.length !== nCols) fail(`genes.hvgRank must have one entry per count column (${nCols}).`);
  const seen = new Uint8Array(nCols);
  for (let j = 0; j < nCols; j++) {
    const r = rank[j];
    if (!Number.isInteger(r) || r < 0 || r >= nCols || seen[r]) fail(`genes.hvgRank must use every rank from 0 to ${nCols - 1} exactly once (column ${j} has ${r}).`);
    seen[r] = 1;
  }
}


/**********************************************
 *          What a dataset can do             *
 **********************************************/

// hasCounts(ds)
// What it is for: can a tab that works on raw counts (ZIFA) run on this
//   dataset? True if the counts are in memory, or if they can be fetched (the
//   built-in dataset before its ZIFA tab was first opened).
// Cost:   O(1).
export function hasCounts(ds) {
  return ds.counts !== null || typeof ds.loadCounts === 'function';
}

// capabilities(ds)
// What it is for: everything a tab may list in `requires` (src/algorithms.js),
//   as one object of true and false, so the registry can be asked about a
//   dataset without importing this file.
// Output: { counts: boolean }.
// Cost:   O(1).
export function capabilities(ds) {
  return { counts: hasCounts(ds) };
}

const pendingCounts = new WeakMap();   // Dataset -> the promise of its counts, while and after they load

// ensureCounts(ds)
// What it is for: makes ds.counts and ds.genes be there. For a dataset that
//   already has them it does nothing; for the built-in one it runs its
//   loadCounts() the first time and fills the two fields in.
// Input:  ds = a Dataset for which hasCounts(ds) is true.
// Output: a promise of ds itself. It rejects if the dataset has no counts and
//   no way to get them, if the download fails (a later call tries again), or
//   if what arrived does not fit the dataset.
// Cost:   the first call is the download (2 MB for PBMC3k) plus O(n + nnz)
//   for the checks; later calls are a WeakMap lookup.
export function ensureCounts(ds) {
  if (ds.counts !== null) return Promise.resolve(ds);
  if (typeof ds.loadCounts !== 'function') return Promise.reject(new Error(`Dataset "${ds.name}" has no raw counts.`));
  let pending = pendingCounts.get(ds);
  if (!pending) {
    pending = ds.loadCounts().then(({ counts, genes }) => {
      const fail = (text) => { throw new Error(`Dataset "${ds.name}": ${text}`); };
      checkCsr(counts, ds.n, fail);                  // before they are stored: a bad file must not half-fill the dataset
      checkGeneInfo(genes, ds.n, counts.nCols, fail);
      ds.counts = counts;
      ds.genes = genes;
      return ds;
    });
    pendingCounts.set(ds, pending);
    // A failed download is not remembered: the next call tries again.
    pending.catch(() => { if (pendingCounts.get(ds) === pending) pendingCounts.delete(ds); });
  }
  return pending;
}


/**********************************************
 *           The built-in dataset             *
 **********************************************/

// builtinDataset(options)
// What it is for: PBMC3k, the 2,638 blood cells in data/, as a Dataset. It is
//   built from the loaders in src/data.js and from nothing else, so what the
//   tabs receive is exactly what they received before there were Datasets.
// Input:  options.withCounts = true to fetch the counts in the same round as
//           the rest (for a visitor who lands on the ZIFA tab: four downloads
//           side by side instead of two and then two). Default false: the
//           counts wait until ensureCounts(ds) is called.
//         options.load = the loader to use (the tests pass their own).
//           Default: load from src/data.js.
// Output: a promise of the Dataset. Its one label column is the cell types of
//   data/meta.json, with the same names, order and colors.
// Cost:   two downloads (data/pca50.bin and data/meta.json, 0.5 MB together)
//   and O(n) time; with withCounts, two more (2 MB).
export async function builtinDataset({ withCounts = false, load: loader = load } = {}) {
  const fetchCounts = async () => {
    const [counts, genes] = await Promise.all([loader('counts2000'), loader('genes2000')]);
    return { counts, genes };
  };
  let early = withCounts ? fetchCounts() : null;        // started now, side by side with the two below
  if (early) early.catch(() => {});                     // if pca50 fails first, this must not become an unhandled rejection
  const [meta, pca] = await Promise.all([loader('meta'), loader('pca50')]);
  if (pca.length !== meta.n * meta.d) {
    throw new Error(`data/pca50.bin holds ${pca.length} numbers, but meta.json says ${meta.n} x ${meta.d}.`);
  }
  const ds = {
    id: 'pbmc3k',
    name: 'PBMC3k',
    source: 'builtin',
    n: meta.n,
    d: meta.d,
    pca,
    labelColumns: [{
      name: 'Cell types',
      codes: Int32Array.from(meta.labels),
      categories: meta.labelNames,
      colors: meta.colors,
    }],
    activeLabel: 0,
    cellIds: null,                                      // data/ has no barcodes: the tooltip shows the cell type only
    counts: null,
    genes: null,
    notes: [],
    // The first call hands back the download that is already under way, if
    // there is one; any later call (after a failure) starts a new one.
    loadCounts: () => {
      const started = early || fetchCounts();
      early = null;
      return started;
    },
  };
  if (withCounts) {
    // If the counts fail, the dataset is still good for every other tab. The
    // tab that needs them calls ensureCounts again and reports the problem.
    try { await ensureCounts(ds); } catch { /* see above */ }
  }
  return ds;
}


/**********************************************
 *        Labels: colors and tooltips         *
 **********************************************/

// labelColors(ds, index)
// What it is for: the color of every cell, as the buffer renderer.setColors
//   takes, when the cells are colored by one label column.
// Input:  ds = a Dataset; index = which label column (default: the active
//   one). -1 means no labels: every cell gets the same color.
// Output: Float32Array(3n) = r, g, b (each 0..1) for cell 0, then cell 1, ...
// Cost:   O(n) time and memory.
export function labelColors(ds, index = ds.activeLabel) {
  const rgb = new Float32Array(3 * ds.n);
  if (index === -1) {
    const [r, g, b] = hexToRgb(NO_LABEL_COLOR);
    for (let i = 0; i < ds.n; i++) { rgb[3 * i] = r; rgb[3 * i + 1] = g; rgb[3 * i + 2] = b; }
    return rgb;
  }
  const column = ds.labelColumns[index];
  if (!column) throw new RangeError(`Dataset "${ds.name}" has no label column ${index}.`);
  const palette = column.colors.map(hexToRgb);          // one [r, g, b] per category, parsed once
  for (let i = 0; i < ds.n; i++) rgb.set(palette[column.codes[i]], 3 * i);
  return rgb;
}

// setActiveLabel(ds, index)
// What it is for: switches which label column colors the cells. It changes
//   nothing else about the dataset, which is why the page can recolor a
//   finished picture without running anything again.
// Input:  ds = a Dataset; index = a label column's index, or -1 for none.
// Output: the new color buffer (see labelColors). ds.activeLabel is updated.
//   Throws a RangeError, and changes nothing, if there is no such column.
// Cost:   O(n).
export function setActiveLabel(ds, index) {
  if (!Number.isInteger(index) || index < -1 || index >= ds.labelColumns.length) {
    throw new RangeError(`Dataset "${ds.name}" has no label column ${index} (it has ${ds.labelColumns.length}).`);
  }
  const rgb = labelColors(ds, index);
  ds.activeLabel = index;
  return rgb;
}

// activeColumn(ds)
// What it is for: the label column the cells are colored by, or null.
export function activeColumn(ds) {
  return ds.activeLabel === -1 ? null : ds.labelColumns[ds.activeLabel];
}

// cellText(ds, index)
// What it is for: what the tooltip says about one cell: its category in the
//   active label column and, for data that has cell names, the name.
// Output: 'B cells' (built-in data, which has no cell names),
//         'AAACATACAACCAC-1: B cells' (uploaded data with labels),
//         'AAACATACAACCAC-1' (no labels), or 'Cell 12' (neither).
// Cost:   O(1).
export function cellText(ds, index) {
  const column = activeColumn(ds);
  const label = column ? column.categories[column.codes[index]] : '';
  const id = ds.cellIds ? ds.cellIds[index] : '';
  if (id && label) return `${id}: ${label}`;
  return id || label || `Cell ${index + 1}`;
}

// describeDataset(ds)
// What it is for: the dataset bar's text.
// Output: { title: 'PBMC3k', detail: '(2,638 cells, built-in)' }
//         { title: 'tiny_counts', detail: '(300 cells, your data)' }
export function describeDataset(ds) {
  const cells = `${ds.n.toLocaleString('en-US')} cell${ds.n === 1 ? '' : 's'}`;
  return { title: ds.name, detail: `(${cells}, ${ds.source === 'builtin' ? 'built-in' : 'your data'})` };
}

// "#rrggbb" as [r, g, b], each from 0 to 1.
function hexToRgb(hex) {
  return [1, 3, 5].map((at) => parseInt(hex.slice(at, at + 2), 16) / 255);
}


/**********************************************
 *        What a worker is sent               *
 **********************************************/

// dataMessage(ds, needs)
// What it is for: the 'data' message for a tab's worker, built from the
//   dataset. The layout is the one the workers have always taken, so no
//   worker had to change when Datasets were introduced.
// Input:  ds    = a Dataset. If `needs` names the counts they must be in
//                 memory already (ensureCounts).
//         needs = the tab's `needs` list from src/algorithms.js. The names
//                 are the built-in files' names in src/data.js, and each one
//                 stands for a part of the dataset:
//                   'pca50'      -> ds.pca, sent as { n, d, values }
//                   'counts2000' -> ds.counts, sent as message.counts2000
//                   'genes2000'  -> ds.genes,  sent as message.genes2000
//                 (The names say 50 and 2000 because that is what PBMC3k has;
//                 an uploaded dataset may have fewer columns of either.)
// Output: { type: 'data', n, d, values?, counts2000?, genes2000? }. The
//   arrays are the dataset's own: postMessage clones them for the worker.
// Cost:   O(1).
export function dataMessage(ds, needs) {
  const message = { type: 'data', n: ds.n, d: ds.d };
  for (const name of needs) {
    if (name === 'pca50') {
      message.values = ds.pca;
    } else if (name === 'counts2000' || name === 'genes2000') {
      const part = name === 'counts2000' ? ds.counts : ds.genes;
      if (part === null) throw new Error(`Dataset "${ds.name}" has no raw counts in memory.`);
      message[name] = part;
    } else {
      throw new Error(`A Dataset has nothing called "${name}".`);
    }
  }
  return message;
}
