// Loads the static files in data/ for the page. The formats are defined in
// data/README.md.
//
//   const values = await load('pca50');       // Float32Array(N * D), row after row
//   const meta = await load('meta');          // contents of data/meta.json, checked
//   const counts = await load('counts2000');  // { nRows, nCols, nnz, indptr, indices, data }
//   const genes = await load('genes2000');    // { genes, librarySize, hvgRank }, checked
//
// Every loader is
//   lazy:   nothing is downloaded until someone calls load(name). A tab asks
//           only for the names in its `needs` list (src/algorithms.js), the
//           first time it is opened, so a visitor who never opens the ZIFA tab
//           never downloads the 2 MB counts file.
//   cached: the first load(name) starts the download and every later call gets
//           that same promise back. Two tabs that need pca50 share one request
//           and one copy in memory.
//
// Nothing here touches the DOM, so the parsers are tested in Node
// (test/data.test.js) with a stand-in for fetch.

// One entry per file: where it is, and how to turn the HTTP response into the
// value load() resolves to. Paths are relative to index.html, so the page
// works from any folder, including https://<user>.github.io/<repo>/.
// To add a data set: add a line here and name it in a tab's `needs`.
const SOURCES = {
  pca50: {
    url: 'data/pca50.bin',
    read: async (response) => new Float32Array(await response.arrayBuffer()),   // N x D numbers, row after row
  },
  meta: {
    url: 'data/meta.json',
    read: async (response) => checkMeta(await response.json()),
  },
  counts2000: {
    url: 'data/counts2000.bin',
    read: async (response) => parseCsr(await response.arrayBuffer(), 'data/counts2000.bin'),
  },
  genes2000: {
    url: 'data/genes2000.json',
    read: async (response) => checkGenes(await response.json()),
  },
};

// Every name load() accepts. test/algorithms.test.js checks each tab's `needs` against it.
export const DATA_NAMES = Object.keys(SOURCES);

const cache = new Map();   // name -> the promise of its loaded value

// load(name)
// What it is for: the one way the page gets a data file. Ask by name, get a
//   promise of the parsed contents. Asking twice does not download twice.
// Input:  name = one of DATA_NAMES.
// Output: a promise of the parsed value (see the top of this file). It
//   rejects with a readable Error if the name is unknown, the download fails
//   or the file does not match the data contract.
// Cost:   the first call is one HTTP request plus one pass over the file;
//   every later call is a Map lookup, O(1), no new memory.
export function load(name) {
  const source = SOURCES[name];
  if (!source) return Promise.reject(new Error(`Unknown data set "${name}".`));

  let pending = cache.get(name);
  if (!pending) {
    pending = fetchAndRead(source);
    cache.set(name, pending);
    // A failed download must not be remembered forever: forget it, so the
    // next load(name) tries again. (Only if the cache still holds this very
    // promise: a newer attempt may already have replaced it.)
    pending.catch(() => { if (cache.get(name) === pending) cache.delete(name); });
  }
  return pending;
}

// forget(name)
// What it is for: drops a cached data set so the browser can free its memory;
//   the next load(name) downloads it again. With no name, drops everything.
//   The page does not need it today (all four files together are under 3 MB);
//   the tests use it to start from an empty cache.
// Cost:   O(1).
export function forget(name) {
  if (name === undefined) cache.clear();
  else cache.delete(name);
}

async function fetchAndRead({ url, read }) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Could not load ${url} (HTTP ${response.status}).`);
  return read(response);
}


/**********************************************
 *     Parsers and checks (tested in Node)    *
 **********************************************/

// checkMeta(m)
// What it is for: makes sure data/meta.json says what the data contract
//   promises before the page relies on it (a label that is not a valid code
//   would otherwise show up much later as a wrong color or a crash).
// Input:  m = the parsed JSON: { n, d, labels, labelNames, colors }.
// Output: the same object, unchanged. Throws an Error naming the first
//   problem found.
// Cost:   O(n) time, no extra memory.
export function checkMeta(m) {
  const whole = (v) => Number.isInteger(v) && v > 0;
  if (!whole(m.n) || !whole(m.d)) throw new Error('meta.json: n and d must be positive integers.');
  if (!Array.isArray(m.labels) || m.labels.length !== m.n) throw new Error(`meta.json: expected ${m.n} labels.`);
  if (!Array.isArray(m.labelNames) || !Array.isArray(m.colors) || m.colors.length !== m.labelNames.length) {
    throw new Error('meta.json: labelNames and colors must be lists of the same length.');
  }
  if (!m.labels.every((code) => Number.isInteger(code) && code >= 0 && code < m.labelNames.length)) {
    throw new Error('meta.json: every label must be a code into labelNames.');
  }
  if (!m.colors.every((color) => /^#[0-9a-f]{6}$/i.test(color))) {
    throw new Error('meta.json: every color must look like #rrggbb.');
  }
  return m;
}

// checkGenes(g)
// What it is for: the same kind of check for data/genes2000.json, which says
//   what the columns of counts2000.bin are and how many molecules each cell
//   had in total (its "library size", used to normalize the counts).
// Input:  g = the parsed JSON: { genes, librarySize, hvgRank }.
// Output: the same object, unchanged. Throws an Error naming the first problem.
// Cost:   O(genes + cells) time, no extra memory.
export function checkGenes(g) {
  if (!Array.isArray(g.genes) || !g.genes.every((symbol) => typeof symbol === 'string' && symbol.length > 0)) {
    throw new Error('genes2000.json: genes must be a list of gene symbols.');
  }
  if (!Array.isArray(g.librarySize) || !g.librarySize.every((total) => Number.isInteger(total) && total > 0)) {
    throw new Error('genes2000.json: librarySize must be a list of positive integers.');
  }
  if (!Array.isArray(g.hvgRank) || g.hvgRank.length !== g.genes.length) {
    throw new Error('genes2000.json: hvgRank must have one entry per gene.');
  }
  return g;
}

// parseCsr(buffer, name)
// What it is for: reads the "CSR1" sparse-matrix file (data/counts2000.bin).
//   The matrix has one row per cell and one column per gene, and is mostly
//   zeros, so the file stores only the nonzero counts, row after row ("CSR" =
//   compressed sparse row). Row i owns the entries from indptr[i] up to, not
//   including, indptr[i + 1]; for each of them, indices[] says which gene
//   column and data[] says how many molecules were counted:
//
//     for (let at = indptr[i]; at < indptr[i + 1]; at++) {
//       const gene = indices[at], count = data[at];
//     }
//
// Input:  buffer = ArrayBuffer holding the whole file.
//         name   = what to call the file in error messages.
// Output: { nRows, nCols, nnz,
//           indptr:  Uint32Array(nRows + 1),
//           indices: Uint16Array(nnz),
//           data:    Uint16Array(nnz) }
//   The three arrays are views into `buffer`: nothing is copied.
// Cost:   O(nRows) time for the checks on indptr, O(1) extra memory. (The
//   per-entry checks, such as every column index being below nCols, are left
//   to test/countsFormat.test.js, which runs once per commit and not once per
//   page load.)
export function parseCsr(buffer, name = 'CSR file') {
  const HEADER_BYTES = 16;
  if (buffer.byteLength < HEADER_BYTES) throw new Error(`${name}: too short to hold a header.`);

  // The header mixes text and numbers, so read it with a DataView.
  const header = new DataView(buffer, 0, HEADER_BYTES);
  const magic = String.fromCharCode(header.getUint8(0), header.getUint8(1), header.getUint8(2), header.getUint8(3));
  if (magic !== 'CSR1') throw new Error(`${name}: expected magic "CSR1", got "${magic}".`);
  const nRows = header.getUint32(4, true);     // true = little-endian
  const nCols = header.getUint32(8, true);
  const nnz = header.getUint32(12, true);

  // Where each section starts.
  const indptrAt = HEADER_BYTES;
  const indicesAt = indptrAt + 4 * (nRows + 1);
  const dataAt = indicesAt + 2 * nnz;
  if (buffer.byteLength !== dataAt + 2 * nnz) {
    throw new Error(`${name}: ${buffer.byteLength} bytes, but its header describes ${dataAt + 2 * nnz}.`);
  }
  // A typed-array view must start at a multiple of its element size (4 for
  // Uint32Array, 2 for Uint16Array) or its constructor throws a RangeError.
  // These offsets always are: 16 + 4 x (nRows + 1) is a multiple of 4, and
  // adding 2 x nnz keeps it even. Checked anyway, so that a change to the
  // format fails here with a clear message.
  if (indptrAt % 4 !== 0 || indicesAt % 2 !== 0 || dataAt % 2 !== 0) {
    throw new Error(`${name}: a section does not start on an aligned offset.`);
  }

  const indptr = new Uint32Array(buffer, indptrAt, nRows + 1);
  if (indptr[0] !== 0 || indptr[nRows] !== nnz) {
    throw new Error(`${name}: indptr must start at 0 and end at nnz (${nnz}).`);
  }
  for (let i = 0; i < nRows; i++) {
    if (indptr[i + 1] < indptr[i]) throw new Error(`${name}: indptr decreases at row ${i}.`);
  }

  return {
    nRows, nCols, nnz, indptr,
    indices: new Uint16Array(buffer, indicesAt, nnz),
    data: new Uint16Array(buffer, dataAt, nnz),
  };
}
