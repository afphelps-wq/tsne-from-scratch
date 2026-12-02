// src/preprocess.js: every function against small examples worked out by
// hand, and the counts path against scanpy's results on test/fixtures/tiny_10x
// (test/fixtures/reference.json, written by prep/make_upload_fixtures.py).

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { mulberry32, randn } from '../src/tsne.js';
import {
  csrFromTriplets, csrFromDense, csrTranspose, csrSelectRows, csrSelectColumns, librarySizes,
  qcFilter, defaultMinGenes, normalizeLog1p,
  geneMoments, highlyVariableGenes, varianceRanking, selectGenes,
  scaleDense, createRandomizedPCA, randomizedPCA, choosePowerIters,
  centerColumns, numericToPca, looksLikeCounts, MAX_COLUMNS, MIN_COUNT_COLUMNS,
  subsample, stratifiedSubsample, countCategories, describeSubsample, kmeans,
} from '../src/preprocess.js';

const fixture = (path) => new URL(`./fixtures/${path}`, import.meta.url);
const reference = JSON.parse(readFileSync(fixture('reference.json'), 'utf8'));

// Is a (YOU WRITE) function still the stub? Used to mark its tests todo, and
// to choose which of two behaviors a caller's test expects.
function isStub(fn, ...args) {
  try { fn(...args); return false; } catch (error) { return error.message === 'TODO: implement'; }
}
const HVG_STUBBED = isStub(highlyVariableGenes, csrOf([[1, 0], [0, 1]], Float32Array), 1);
const STRATIFIED_STUBBED = isStub(stratifiedSubsample, Int32Array.from([0, 0, 1, 1]), 2, 1);
const TODO_HVG = { todo: HVG_STUBBED ? 'highlyVariableGenes is still a stub in src/preprocess.js' : false };
const TODO_STRATIFIED = { todo: STRATIFIED_STUBBED ? 'stratifiedSubsample is still a stub in src/preprocess.js' : false };

// --- helpers -----------------------------------------------------------------

// A CSR matrix from a list of rows (a dense table written out in the test).
function csrOf(table, Data = Uint32Array) {
  const rows = [], cols = [], vals = [];
  table.forEach((row, i) => row.forEach((value, j) => { if (value !== 0) { rows.push(i); cols.push(j); vals.push(value); } }));
  return csrFromTriplets(table.length, table[0].length, Int32Array.from(rows), Int32Array.from(cols), Data.from(vals));
}

// The dense table of a CSR matrix, as a list of rows.
function tableOf({ nRows, nCols, indptr, indices, data }) {
  const table = Array.from({ length: nRows }, () => new Array(nCols).fill(0));
  for (let i = 0; i < nRows; i++) for (let at = indptr[i]; at < indptr[i + 1]; at++) table[i][indices[at]] = data[at];
  return table;
}

const close = (actual, expected, tolerance, what) => {
  assert.ok(Math.abs(actual - expected) <= tolerance, `${what}: expected ${expected}, got ${actual} (tolerance ${tolerance})`);
};

// The gene rows of test/fixtures/tiny_10x as a CSR matrix, cells as rows.
// (A few lines of test-only parsing: the real parsers are src/parsers/.)
let tiny = null;
function tiny10x() {
  if (tiny) return tiny;
  const read = (name) => gunzipSync(readFileSync(fixture(`tiny_10x/${name}`))).toString('utf8').trim().split('\n');
  const features = read('features.tsv.gz').map((line) => line.split('\t'));
  const nGenes = features.filter((feature) => feature[2] === 'Gene Expression').length;   // the gene rows come first
  const barcodes = read('barcodes.tsv.gz');
  const lines = read('matrix.mtx.gz').filter((line) => !line.startsWith('%'));
  const rows = [], cols = [], vals = [];
  for (const line of lines.slice(1)) {                 // lines[0] is the size line
    const [feature, cell, count] = line.split(' ').map(Number);
    if (feature > nGenes) continue;                    // an antibody row
    rows.push(cell - 1); cols.push(feature - 1); vals.push(count);   // the file counts from 1, and has genes as rows
  }
  const counts = csrFromTriplets(barcodes.length, nGenes, Int32Array.from(rows), Int32Array.from(cols), Uint32Array.from(vals));
  tiny = { counts, barcodes, symbols: features.slice(0, nGenes).map((feature) => feature[1]) };
  return tiny;
}

// The fixture taken through the pipeline up to the log-normalized matrix.
let prepared = null;
function preparedTiny() {
  if (prepared) return prepared;
  const qc = qcFilter(tiny10x().counts);
  prepared = { qc, log: normalizeLog1p(qc.counts, qc.librarySize) };
  return prepared;
}

// reference.hvg.genes are numbered among ALL gene rows; the log matrix only
// has the genes that passed the filter. This is scanpy's selection as
// columns of the log matrix, most variable first.
function referenceHvgColumns() {
  const { qc } = preparedTiny();
  const columnOf = new Map(Array.from(qc.keptGenes, (gene, column) => [gene, column]));
  return Int32Array.from(reference.hvg.genes.map((gene) => columnOf.get(gene)));
}


/**********************************************
 *           Sparse matrix building           *
 **********************************************/

test('csrFromTriplets sorts by row and column, adds up duplicates and drops zeros', () => {
  // A 3 x 4 matrix, given out of order:
  //     . 5 . 2
  //     . . . .
  //     7 . 3 .
  // with (0, 1) split over two triplets (4 + 1), an explicit zero at (1, 2),
  // and two triplets at (2, 3) that cancel (6 - 6).
  const rows = Int32Array.from([2, 0, 0, 2, 1, 0, 2, 2]);
  const cols = Int32Array.from([2, 3, 1, 0, 2, 1, 3, 3]);
  const vals = Float32Array.from([3, 2, 4, 7, 0, 1, 6, -6]);
  const csr = csrFromTriplets(3, 4, rows, cols, vals);
  assert.equal(csr.nRows, 3);
  assert.equal(csr.nCols, 4);
  assert.equal(csr.nnz, 4);
  assert.deepEqual(Array.from(csr.indptr), [0, 2, 2, 4]);
  assert.deepEqual(Array.from(csr.indices), [1, 3, 0, 2]);
  assert.deepEqual(Array.from(csr.data), [5, 2, 7, 3]);
  assert.deepEqual(tableOf(csr), [[0, 5, 0, 2], [0, 0, 0, 0], [7, 0, 3, 0]]);
});

test('csrFromTriplets picks the smallest index type that fits, and keeps the value type', () => {
  const one = (nCols, Vals) => csrFromTriplets(2, nCols, Int32Array.from([0, 1]), Int32Array.from([0, nCols - 1]), Vals.from([1, 2]));
  assert.ok(one(65536, Uint32Array).indices instanceof Uint16Array, '65,536 columns: numbers 0..65535 fit in 16 bits');
  assert.ok(one(65537, Uint32Array).indices instanceof Uint32Array);
  assert.ok(one(10, Uint32Array).data instanceof Uint32Array);
  assert.ok(one(10, Float32Array).data instanceof Float32Array);
  assert.ok(one(10, Uint32Array).indptr instanceof Uint32Array);
  assert.equal(one(65537, Uint32Array).indices[1], 65536);
});

test('csrFromTriplets refuses a triplet outside the matrix, and arrays of different lengths', () => {
  const at = (r, c) => () => csrFromTriplets(2, 3, Int32Array.from([0, r]), Int32Array.from([0, c]), Uint32Array.from([1, 1]));
  assert.throws(at(2, 0), /entry 1 is at row 2, column 0, outside a 2 x 3 matrix/);
  assert.throws(at(0, 3), /entry 1 is at row 0, column 3/);
  assert.throws(at(-1, 0), /entry 1 is at row -1/);
  assert.throws(() => csrFromTriplets(2, 2, new Int32Array(2), new Int32Array(3), new Uint32Array(3)), /same length/);
});

test('csrFromTriplets agrees with a dense table on a random matrix, whatever the order of the triplets', () => {
  const rng = mulberry32(5);
  const nRows = 40, nCols = 23;
  const table = Array.from({ length: nRows }, () => Array.from({ length: nCols }, () => (rng() < 0.2 ? 1 + Math.floor(rng() * 9) : 0)));
  const triplets = [];
  table.forEach((row, i) => row.forEach((value, j) => { if (value) triplets.push([i, j, value]); }));
  for (let i = triplets.length - 1; i > 0; i--) {     // shuffle
    const j = Math.floor(rng() * (i + 1));
    [triplets[i], triplets[j]] = [triplets[j], triplets[i]];
  }
  const csr = csrFromTriplets(nRows, nCols, Int32Array.from(triplets.map((t) => t[0])), Int32Array.from(triplets.map((t) => t[1])), Uint32Array.from(triplets.map((t) => t[2])));
  assert.deepEqual(tableOf(csr), table);
  for (let i = 0; i < nRows; i++) {
    for (let p = csr.indptr[i] + 1; p < csr.indptr[i + 1]; p++) assert.ok(csr.indices[p] > csr.indices[p - 1], `row ${i}: columns rising`);
  }
});

test('csrTranspose swaps rows and columns, and twice gives the matrix back', () => {
  const csr = csrOf([[0, 5, 0, 2], [0, 0, 0, 0], [7, 0, 3, 0]]);
  const flipped = csrTranspose(csr);
  assert.equal(flipped.nRows, 4);
  assert.equal(flipped.nCols, 3);
  assert.deepEqual(tableOf(flipped), [[0, 0, 7], [5, 0, 0], [0, 0, 3], [2, 0, 0]]);
  const back = csrTranspose(flipped);
  assert.deepEqual(Array.from(back.indptr), Array.from(csr.indptr));
  assert.deepEqual(Array.from(back.indices), Array.from(csr.indices));
  assert.deepEqual(Array.from(back.data), Array.from(csr.data));
  assert.ok(flipped.data instanceof Uint32Array, 'the value type is kept');
});

test('csrSelectRows keeps the rows asked for, in the order asked for', () => {
  const csr = csrOf([[1, 0, 2], [0, 3, 0], [0, 0, 0], [4, 5, 6]]);
  assert.deepEqual(tableOf(csrSelectRows(csr, Int32Array.from([3, 0]))), [[4, 5, 6], [1, 0, 2]]);
  const none = csrSelectRows(csr, new Int32Array(0));
  assert.equal(none.nRows, 0);
  assert.equal(none.nnz, 0);
  assert.equal(none.nCols, 3);
});

test('csrSelectColumns keeps and reorders columns, with rising columns in every row', () => {
  const csr = csrOf([[1, 0, 2, 9], [0, 3, 0, 8], [0, 0, 0, 0], [4, 5, 6, 7]]);
  // New column 0 = old 3, new 1 = old 0, new 2 = old 2. Old column 1 is dropped.
  const picked = csrSelectColumns(csr, Int32Array.from([3, 0, 2]));
  assert.equal(picked.nCols, 3);
  assert.deepEqual(tableOf(picked), [[9, 1, 2], [8, 0, 0], [0, 0, 0], [7, 4, 6]]);
  for (let i = 0; i < picked.nRows; i++) {
    for (let p = picked.indptr[i] + 1; p < picked.indptr[i + 1]; p++) assert.ok(picked.indices[p] > picked.indices[p - 1]);
  }
  assert.throws(() => csrSelectColumns(csr, Int32Array.from([1, 1])), /distinct column numbers below 4; entry 1 is 1/);
  assert.throws(() => csrSelectColumns(csr, Int32Array.from([4])), /entry 0 is 4/);
});

test('csrFromDense stores the non-zero counts of a dense table', () => {
  const table = [[0, 5, 0, 2], [0, 0, 0, 0], [7, 0, 3, 0]];
  const csr = csrFromDense(Float32Array.from(table.flat()), 3, 4);
  assert.deepEqual(tableOf(csr), table);
  assert.equal(csr.nnz, 4);
  assert.ok(csr.data instanceof Uint32Array);
  assert.deepEqual(Array.from(csr.indptr), [0, 2, 2, 4]);
  // The same matrix as the one built from triplets.
  assert.deepEqual(Array.from(csr.indices), Array.from(csrOf(table).indices));
  assert.throws(() => csrFromDense(new Float32Array(5), 2, 3), /expected n x d = 2 x 3 values, got 5/);
});

test('librarySizes adds up each row', () => {
  assert.deepEqual(Array.from(librarySizes(csrOf([[1, 0, 2], [0, 0, 0], [4, 5, 6]]))), [3, 0, 15]);
});


/**********************************************
 *               Quality filter               *
 **********************************************/

test('qcFilter: cells first, then genes among the kept cells; library size over all genes', () => {
  //            g0 g1 g2 g3
  const table = [[3, 1, 0, 2],     // cell 0: 3 genes
                 [0, 4, 0, 0],     // cell 1: 1 gene   -> removed (fewer than 2)
                 [5, 0, 0, 1],     // cell 2: 2 genes
                 [1, 1, 9, 0],     // cell 3: 3 genes
                 [0, 0, 0, 0]];    // cell 4: 0 genes  -> removed
  const result = qcFilter(csrOf(table), { minGenesPerCell: 2, minCellsPerGene: 2 });
  assert.deepEqual(Array.from(result.keptCells), [0, 2, 3]);
  // Among cells 0, 2, 3: g0 is in 3 cells, g1 in 2 (cell 1 no longer counts),
  // g2 in 1 -> removed, g3 in 2.
  assert.deepEqual(Array.from(result.keptGenes), [0, 1, 3]);
  assert.deepEqual(tableOf(result.counts), [[3, 1, 2], [5, 0, 1], [1, 1, 0]]);
  // Cell 3's total still includes the 9 counts of the removed gene g2.
  assert.deepEqual(Array.from(result.librarySize), [6, 6, 11]);
  assert.ok(result.keptCells instanceof Int32Array && result.keptGenes instanceof Int32Array);
  assert.ok(result.librarySize instanceof Float64Array);
});

test('qcFilter: a gene kept only because of a removed cell is removed too', () => {
  // g1 is in cells 0 and 1, but cell 1 goes (1 gene), which leaves g1 in one cell.
  const result = qcFilter(csrOf([[2, 1, 0], [0, 1, 0], [3, 0, 4], [1, 0, 2]]), { minGenesPerCell: 2, minCellsPerGene: 2 });
  assert.deepEqual(Array.from(result.keptCells), [0, 2, 3]);
  assert.deepEqual(Array.from(result.keptGenes), [0, 2]);
});

test('qcFilter with the defaults is scanpy: 200 genes per cell, 3 cells per gene', () => {
  const { counts } = tiny10x();
  assert.equal(counts.nRows, reference.n_cells);
  assert.equal(counts.nCols, reference.n_genes);
  assert.equal(counts.nnz, reference.nnz_genes);
  // Genes per cell, before any filter, is the number of stored entries of each row.
  assert.deepEqual(Array.from({ length: counts.nRows }, (_, i) => counts.indptr[i + 1] - counts.indptr[i]), reference.qc.genes_per_cell);

  const { qc } = preparedTiny();
  assert.deepEqual(Array.from(qc.keptCells), reference.qc.kept_cells);
  assert.deepEqual(Array.from(qc.keptGenes), reference.qc.kept_genes);
  assert.deepEqual(Array.from(qc.librarySize), reference.qc.library_size);
  assert.ok(qc.keptCells.length < counts.nRows, 'the fixture has cells for the filter to remove');
  assert.ok(qc.keptGenes.length < counts.nCols);
});

test('qcFilter returns an empty matrix, not an error, when nothing passes', () => {
  const result = qcFilter(csrOf([[1, 0], [0, 1]]), { minGenesPerCell: 5 });
  assert.equal(result.counts.nRows, 0);
  assert.equal(result.counts.nCols, 0);
  assert.equal(result.keptCells.length, 0);
});

test('defaultMinGenes is 200 for a whole transcriptome and a tenth of the genes for a narrow table', () => {
  assert.equal(defaultMinGenes(32738), 200);
  assert.equal(defaultMinGenes(2000), 200);
  assert.equal(defaultMinGenes(1999), 199);
  assert.equal(defaultMinGenes(500), 50);
  assert.equal(defaultMinGenes(reference.tiny_counts_csv.genes), reference.tiny_counts_csv.min_genes);
});


/**********************************************
 *               Normalization                *
 **********************************************/

test('normalizeLog1p: ln(1 + count / library size x 10,000), zeros left unstored', () => {
  const counts = csrOf([[1, 0, 3], [0, 2, 0]]);
  const log = normalizeLog1p(counts, [4, 8]);
  assert.ok(log.data instanceof Float32Array);
  close(log.data[0], Math.log(1 + 2500), 1e-5, 'count 1 of 4');
  close(log.data[1], Math.log(1 + 7500), 1e-5, 'count 3 of 4');
  close(log.data[2], Math.log(1 + 2500), 1e-5, 'count 2 of 8');
  assert.equal(log.indptr, counts.indptr, 'the pattern of non-zeros is shared, not copied');
  assert.equal(log.indices, counts.indices);
  assert.equal(log.nnz, 3);
  // Another target.
  close(normalizeLog1p(counts, [4, 8], 100).data[0], Math.log(1 + 25), 1e-6, 'target 100');
  assert.throws(() => normalizeLog1p(counts, [4]), /expected 2 library sizes, got 1/);
  assert.throws(() => normalizeLog1p(counts, [4, 0]), /cell 1 has library size 0/);
});

test("normalizeLog1p matches scanpy's normalize_total + log1p on the fixture", () => {
  const { log } = preparedTiny();
  assert.equal(log.nnz, reference.log1p.nnz);
  let sum = 0;
  for (let at = 0; at < log.nnz; at++) sum += log.data[at];
  close(sum, reference.log1p.sum, 1e-5 * reference.log1p.sum, 'the sum of every value');
  reference.log1p.first_row_first_values.forEach((value, at) => close(log.data[at], value, 1e-5, `value ${at} of the first cell`));
});


/**********************************************
 *               Gene selection               *
 **********************************************/

test('geneMoments: mean and variance (n - 1) of every gene, zeros included', () => {
  //             g0 g1  g2
  const table = [[0, 1, 0],
                 [2, 1, 0],
                 [4, 1, 0],
                 [0, 1, 0]];
  const { mean, variance } = geneMoments(csrOf(table, Float32Array));
  assert.deepEqual(Array.from(mean), [1.5, 1, 0]);
  close(variance[0], 11 / 3, 1e-12, 'g0: ((-1.5)^2 + 0.5^2 + 2.5^2 + (-1.5)^2) / 3');
  assert.equal(variance[1], 0, 'a gene that is the same in every cell');
  assert.equal(variance[2], 0, 'a gene with no counts');
  assert.ok(mean instanceof Float64Array && variance instanceof Float64Array);

  // undoLog: the moments of expm1(value).
  const log = csrOf([[Math.log1p(3)], [Math.log1p(1)], [0]], Float32Array);
  const undone = geneMoments(log, true);
  close(undone.mean[0], 4 / 3, 1e-6, 'mean of 3, 1, 0');
  close(undone.variance[0], 7 / 3, 1e-5, 'variance of 3, 1, 0');
});

test('highlyVariableGenes returns nTop distinct genes of the matrix, most variable first', TODO_HVG, () => {
  const { log } = preparedTiny();
  const genes = highlyVariableGenes(log, 2000);
  assert.ok(genes instanceof Int32Array);
  assert.equal(genes.length, 2000);
  assert.equal(new Set(genes).size, 2000, 'no gene twice');
  for (const gene of genes) assert.ok(gene >= 0 && gene < log.nCols);
  assert.deepEqual(Array.from(highlyVariableGenes(log, 2000)), Array.from(genes), 'the same answer every time');
  // Asking for fewer gives the front of the same ranking.
  assert.deepEqual(Array.from(highlyVariableGenes(log, 100)), Array.from(genes.subarray(0, 100)));
});

test("highlyVariableGenes agrees with scanpy's Seurat-flavor selection: at least 95% of the top 2,000", TODO_HVG, () => {
  const { log } = preparedTiny();
  const expected = new Set(referenceHvgColumns());
  assert.equal(expected.size, 2000);
  const genes = highlyVariableGenes(log, 2000);
  const shared = Array.from(genes).filter((gene) => expected.has(gene)).length;
  assert.ok(shared >= 0.95 * 2000, `only ${shared} of 2,000 genes are in scanpy's selection`);
  // The very top of the two rankings should be the same genes too.
  const top = new Set(referenceHvgColumns().subarray(0, 100));
  const sharedTop = Array.from(genes.subarray(0, 100)).filter((gene) => top.has(gene)).length;
  assert.ok(sharedTop >= 90, `only ${sharedTop} of the first 100 genes are among scanpy's first 100`);
});

test('highlyVariableGenes returns every usable gene when asked for more than there are', TODO_HVG, () => {
  const { log } = preparedTiny();
  const genes = highlyVariableGenes(log, 10 * log.nCols);
  assert.ok(genes.length <= log.nCols);
  assert.ok(genes.length >= 0.9 * log.nCols, 'nearly every gene has a normalized dispersion');
  assert.equal(new Set(genes).size, genes.length);
});

test('highlyVariableGenes: a gene alone in its bin scores 1 (so such genes tie, and go by column), and a gene no cell expresses is never returned', TODO_HVG, () => {
  // Column 0: counts 1, 0, 3 (a low level). Column 1: no cell has it.
  // Column 2: counts 100, 300, 200 (a high level). Column 3: 9, 0, 0.
  // The three expressed genes have levels ln(1 + mean) of about 0.85, 5.3
  // and 1.4, far enough apart that each is alone in one of the 20 bins.
  const log = csrOf([[1, 0, 100, 9], [0, 0, 300, 0], [3, 0, 200, 0]].map((row) => row.map(Math.log1p)), Float32Array);
  assert.deepEqual(Array.from(highlyVariableGenes(log, 10)), [0, 2, 3], 'all score exactly 1: column order');
  assert.deepEqual(Array.from(highlyVariableGenes(log, 2)), [0, 2]);
  assert.deepEqual(Array.from(highlyVariableGenes(log, 0)), []);
  // A matrix without genes, and a request that is not a whole number.
  const empty = { nRows: 3, nCols: 0, nnz: 0, indptr: new Uint32Array(4), indices: new Uint16Array(0), data: new Float32Array(0) };
  assert.deepEqual(Array.from(highlyVariableGenes(empty, 5)), []);
  assert.throws(() => highlyVariableGenes(log, 1.5), /nTop must be a whole number of genes, got 1.5/);
  assert.throws(() => highlyVariableGenes(log, -1), RangeError);
});

test("highlyVariableGenes scores a gene against the genes of its own bin: a z-score of the log dispersions", TODO_HVG, () => {
  // 6 cells. Columns 0 to 23: counts 10 - s, 10 + s, 10 - s, 10 + s, 10, 10
  // with s = (j + 1) / 8, so every gene has mean 10 and variance 4 s^2 / 5:
  // the same level, more spread the larger j is. Column 24 (counts 3 in one
  // cell) and column 25 (thousands) are far below and far above, so that
  // the 20 bins are wide and the 24 genes fall well inside one of them
  // (level ln 11 = 2.40, in the bin from 2.21 to 2.56).
  const table = Array.from({ length: 6 }, () => new Array(26).fill(0));
  const spreads = Array.from({ length: 24 }, (_, j) => (j + 1) / 8);
  spreads.forEach((s, j) => [10 - s, 10 + s, 10 - s, 10 + s, 10, 10].forEach((count, cell) => { table[cell][j] = count; }));
  table[0][24] = 3;
  [1000, 3000, 2000, 2500, 1500, 2000].forEach((count, cell) => { table[cell][25] = count; });
  const genes = Array.from(highlyVariableGenes(csrOf(table.map((row) => row.map(Math.log1p)), Float32Array), 26));
  assert.equal(genes.length, 26);

  // Within the bin, a larger variance is a larger score: 23 first, 0 last.
  assert.deepEqual(genes.filter((gene) => gene < 24), Array.from({ length: 24 }, (_, at) => 23 - at));

  // The score, worked out here: dispersion = ln(variance / mean) = ln(0.08 s^2),
  // minus the average of the 24, over their standard deviation (n - 1).
  const dispersions = spreads.map((s) => Math.log(0.08 * s * s));
  const average = dispersions.reduce((a, b) => a + b) / 24;
  const deviation = Math.sqrt(dispersions.reduce((a, d) => a + (d - average) ** 2, 0) / 23);
  const scores = dispersions.map((d) => (d - average) / deviation);
  assert.ok(scores.every((score) => Math.abs(score - 1) > 0.01), 'no gene of the example scores close enough to 1 for rounding to decide');
  // Columns 24 and 25 are each alone in a bin and score exactly 1: they come
  // after every gene that scores above 1, in column order.
  const above = scores.filter((score) => score > 1).length;
  assert.equal(above, 2, 'the two most spread genes score above 1');
  assert.deepEqual(genes.slice(above, above + 2), [24, 25]);
});

test('varianceRanking: largest variance of the log values first, ties by column, constant genes left out', () => {
  //             g0 g1 g2 g3 g4
  const table = [[0, 5, 1, 2, 0],
                 [0, 5, 2, 0, 3],
                 [0, 5, 3, 2, 0],
                 [0, 5, 4, 0, 3]];
  // variances: g0 0, g1 0, g2 5/3, g3 4/3, g4 3.
  const log = csrOf(table, Float32Array);
  assert.deepEqual(Array.from(varianceRanking(log, 10)), [4, 2, 3]);
  assert.deepEqual(Array.from(varianceRanking(log, 2)), [4, 2]);
  // Equal variances: the lower column first.
  assert.deepEqual(Array.from(varianceRanking(csrOf([[1, 0, 1], [0, 0, 0], [0, 2, 0], [1, 0, 1]], Float32Array), 3)), [1, 0, 2]);
});

test('selectGenes uses highlyVariableGenes when it is written, and says so when it is not', () => {
  const { log } = preparedTiny();
  const selection = selectGenes(log, 2000);
  assert.ok(selection.genes instanceof Int32Array);
  assert.equal(selection.genes.length, 2000);
  assert.equal(selection.fallback, HVG_STUBBED);
  if (HVG_STUBBED) {
    assert.equal(selection.note, 'Gene selection: simple variance ranking (highlyVariableGenes not written yet).');
    assert.deepEqual(Array.from(selection.genes), Array.from(varianceRanking(log, 2000)));
  } else {
    assert.match(selection.note, /^Gene selection: the 2,000 most variable of 3,728 genes \(Seurat flavor, as in scanpy\)\.$/);
    assert.deepEqual(Array.from(selection.genes), Array.from(highlyVariableGenes(log, 2000)));
  }
});

test('the variance fallback is a different selection, not an approximation of the Seurat one', () => {
  // Not a requirement on anything: this records how far the stand-in is from
  // scanpy's selection, so that the comment on varianceRanking and the note
  // the page shows stay honest. A random pick of 2,000 of the 3,728 genes
  // would share 2,000 x 2,000 / 3,728 = 1,073 with scanpy's on average.
  const { log } = preparedTiny();
  const expected = new Set(referenceHvgColumns());
  const picked = varianceRanking(log, 2000);
  const shared = Array.from(picked).filter((gene) => expected.has(gene)).length;
  console.log(`variance ranking shares ${shared} of 2,000 genes with scanpy's Seurat-flavor selection (a random pick: about 1,073)`);
  assert.equal(picked.length, 2000);
  assert.equal(new Set(picked).size, 2000);
  assert.ok(shared < 0.95 * 2000, 'if this fails, the fallback has become as good as the real thing: update the comments');
});


/**********************************************
 *                  Scaling                   *
 **********************************************/

test('scaleDense: mean 0 and variance 1 per gene, in the order asked for', () => {
  //             g0  g1 g2
  const table = [[1, 10, 7],
                 [2, 10, 0],
                 [3, 10, 0],
                 [6, 10, 5]];
  const log = csrOf(table, Float32Array);
  const scaled = scaleDense(log, Int32Array.from([2, 0]));      // g2 first, then g0; g1 left out
  assert.ok(scaled instanceof Float32Array);
  assert.equal(scaled.length, 4 * 2);
  for (const [column, values] of [[0, [7, 0, 0, 5]], [1, [1, 2, 3, 6]]]) {
    const mean = values.reduce((a, b) => a + b) / 4;
    const sd = Math.sqrt(values.reduce((a, b) => a + (b - mean) ** 2, 0) / 3);
    values.forEach((value, i) => close(scaled[i * 2 + column], (value - mean) / sd, 1e-6, `cell ${i}, column ${column}`));
  }
});

test('scaleDense: a gene with no variation becomes 0, and values are clipped at +-maxValue', () => {
  const constant = scaleDense(csrOf([[4, 1], [4, 2], [4, 3]], Float32Array), Int32Array.from([0]));
  assert.deepEqual(Array.from(constant), [0, 0, 0]);

  // 101 cells, one of them far out: its z-score is 10 standard deviations
  // (the value 1 against 100 zeros: mean 1/101, sd = sqrt(1/101), z = 9.95),
  // so clipping at 3 must cut it.
  const rows = Array.from({ length: 101 }, (_, i) => [i === 0 ? 1 : 0]);
  const unclipped = scaleDense(csrOf(rows, Float32Array), Int32Array.from([0]));
  close(unclipped[0], 100 / Math.sqrt(101), 1e-4, 'the outlier, unclipped');
  const clipped = scaleDense(csrOf(rows, Float32Array), Int32Array.from([0]), { maxValue: 3 });
  assert.equal(clipped[0], 3);
  close(clipped[1], -1 / Math.sqrt(101), 1e-6, 'the others are not touched');
  // The lower end is clipped as well (scanpy 1.10 and later, for centered data).
  const low = scaleDense(csrOf(rows.map(([v]) => [1 - v + 0]), Float32Array), Int32Array.from([0]), { maxValue: 3 });
  assert.equal(low[0], -3);

  assert.throws(() => scaleDense(csrOf([[1, 2]], Float32Array), Int32Array.from([0, 0])), /distinct column numbers/);
});

test("scaleDense matches scanpy's sc.pp.scale(max_value=10) on the fixture", () => {
  const { log } = preparedTiny();
  const genes = referenceHvgColumns();
  const scaled = scaleDense(log, genes);
  const g = genes.length;
  reference.scale.first_5x5.forEach((row, i) => row.forEach((value, j) => close(scaled[i * g + j], value, 2e-4, `cell ${i}, gene ${j}`)));
  let min = Infinity, max = -Infinity;
  for (const value of scaled) { if (value < min) min = value; if (value > max) max = value; }
  close(min, reference.scale.min, 2e-4, 'smallest value');
  close(max, reference.scale.max, 2e-4, 'largest value (the clip)');
});


/**********************************************
 *               Randomized PCA               *
 **********************************************/

// An n x g matrix with known singular values: X = U S V^T + column means,
// with U and V orthonormal (built by Gram-Schmidt from seeded noise).
function matrixWithSpectrum(n, g, singular, seed) {
  const rng = mulberry32(seed);
  const basis = (size, count, center) => {
    const vectors = [];
    while (vectors.length < count) {
      let v = Float64Array.from({ length: size }, () => randn(rng));
      if (center) { const mean = v.reduce((a, b) => a + b) / size; v = v.map((value) => value - mean); }   // so that centering X changes nothing
      for (const u of vectors) { const dot = u.reduce((a, b, i) => a + b * v[i], 0); v = v.map((value, i) => value - dot * u[i]); }
      const norm = Math.sqrt(v.reduce((a, b) => a + b * b, 0));
      vectors.push(v.map((value) => value / norm));
    }
    return vectors;
  };
  const U = basis(n, singular.length, true), V = basis(g, singular.length, false);
  const X = new Float32Array(n * g);
  for (let i = 0; i < n; i++) for (let j = 0; j < g; j++) {
    let value = 3 + j;                                // a different mean per column: PCA must remove it
    for (let c = 0; c < singular.length; c++) value += singular[c] * U[c][i] * V[c][j];
    X[i * g + j] = value;
  }
  return { X, U, V };
}

test('randomizedPCA recovers known singular values, variance shares and directions', () => {
  const singular = [9, 5, 2, 1];
  const n = 40, g = 12;
  const { X, U, V } = matrixWithSpectrum(n, g, singular, 3);
  const { scores, k, varianceRatio, singularValues } = randomizedPCA(X, n, g, 3, { seed: 1 });
  assert.equal(k, 3);
  assert.ok(scores instanceof Float32Array);
  assert.equal(scores.length, n * 3);
  const total = singular.reduce((a, s) => a + s * s, 0);
  for (let c = 0; c < 3; c++) {
    close(singularValues[c], singular[c], 1e-4, `singular value ${c}`);
    close(varianceRatio[c], singular[c] ** 2 / total, 1e-5, `variance share ${c}`);
    // Scores column c is +-sigma_c x U[c].
    let dot = 0;
    for (let i = 0; i < n; i++) dot += scores[i * 3 + c] * U[c][i];
    close(Math.abs(dot), singular[c], 1e-3, `scores column ${c} lies along the true direction`);
    // Sign: the loading with the largest absolute value is positive. The
    // loadings of component c are +-V[c]; the scores' sign tells which.
    let largest = 0;
    for (let j = 1; j < g; j++) if (Math.abs(V[c][j]) > Math.abs(V[c][largest])) largest = j;
    assert.equal(Math.sign(dot), Math.sign(V[c][largest]), `component ${c}: its largest loading is positive`);
  }
  // X was centered in place: every column now has mean 0.
  for (let j = 0; j < g; j++) {
    let sum = 0;
    for (let i = 0; i < n; i++) sum += X[i * g + j];
    close(sum / n, 0, 1e-5, `mean of column ${j} after the call`);
  }
});

test('randomizedPCA is the same for the same seed, and nearly the same for another', () => {
  const make = () => matrixWithSpectrum(60, 30, [20, 11, 7, 4, 2, 1, 0.5, 0.2], 9).X;
  const a = randomizedPCA(make(), 60, 30, 5, { seed: 7 });
  const b = randomizedPCA(make(), 60, 30, 5, { seed: 7 });
  assert.deepEqual(a.scores, b.scores);
  assert.deepEqual(a.varianceRatio, b.varianceRatio);
  const c = randomizedPCA(make(), 60, 30, 5, { seed: 8 });
  for (let at = 0; at < a.scores.length; at++) close(c.scores[at], a.scores[at], 1e-3, `score ${at} with another seed`);
});

test('randomizedPCA returns at most n - 1 components, and as many as there are columns', () => {
  const few = randomizedPCA(matrixWithSpectrum(6, 20, [5, 3, 1], 2).X, 6, 20, 50);
  assert.equal(few.k, 5, '6 centered cells span at most 5 dimensions');
  assert.equal(few.scores.length, 6 * 5);
  const narrow = randomizedPCA(matrixWithSpectrum(30, 4, [5, 3, 1], 2).X, 30, 4, 50);
  assert.equal(narrow.k, 4);
  close(narrow.varianceRatio.reduce((a, b) => a + b), 1, 1e-6, 'all four components together explain everything');
  assert.throws(() => randomizedPCA(new Float32Array(10), 5, 3), /n x g = 5 x 3/);
  assert.throws(() => randomizedPCA(new Float32Array(3), 1, 3), /at least 2 rows/);
});

test('createRandomizedPCA runs in 2q + 3 steps and has no result before the last', () => {
  const { X } = matrixWithSpectrum(30, 10, [5, 3, 1], 4);
  const whole = randomizedPCA(X.slice(), 30, 10, 3, { powerIters: 2, seed: 5 });
  const pca = createRandomizedPCA(X, 30, 10, 3, { powerIters: 2, seed: 5 });
  assert.equal(pca.steps, 7);
  let calls = 1;
  assert.throws(() => pca.result(), /7 of 7 steps are still to be run/);
  while (pca.step()) {
    calls += 1;
    if (calls <= pca.steps) assert.throws(() => pca.result(), /steps are still to be run/);
  }
  assert.equal(calls, 7);
  assert.equal(pca.step(), false, 'a further call does nothing');
  assert.deepEqual(pca.result().scores, whole.scores, 'stepping gives the same answer as one call');
});

// How well the scores of one run match scanpy's: the variance ratios, and
// the cosine between each of the first five score columns and scanpy's.
function comparePcaWithScanpy(options) {
  const { log } = preparedTiny();
  const genes = referenceHvgColumns();
  const n = log.nRows;
  const { scores, k, varianceRatio } = randomizedPCA(scaleDense(log, genes), n, genes.length, 50, options);
  const cosines = reference.pca.scores_first_5_components.map((expected, c) => {
    let dot = 0, ours = 0, theirs = 0;
    for (let i = 0; i < n; i++) {
      dot += scores[i * k + c] * expected[i];
      ours += scores[i * k + c] ** 2;
      theirs += expected[i] ** 2;
    }
    return dot / Math.sqrt(ours * theirs);
  });
  return { scores, k, varianceRatio, cosines };
}

test("randomizedPCA matches scanpy's PCA on the fixture: variance ratios within 1e-3, first five components within cosine 0.999", () => {
  const { log } = preparedTiny();
  // The number of power iterations the page uses for data of this size.
  const powerIters = choosePowerIters(log.nRows, 2000);
  assert.equal(powerIters, 10);
  const { scores, k, varianceRatio, cosines } = comparePcaWithScanpy({ seed: 42, powerIters });
  assert.equal(k, 50);
  reference.pca.variance_ratio.forEach((ratio, c) => close(varianceRatio[c], ratio, 1e-3, `variance ratio of component ${c + 1}`));
  cosines.forEach((cosine, c) => assert.ok(Math.abs(cosine) > 0.999, `component ${c + 1}: cosine ${cosine}`));
  console.log(`PCA vs scanpy with ${powerIters} power iterations: |cosine| of the first five components ${cosines.map((c) => Math.abs(c).toFixed(5)).join(', ')}; signs ${cosines.map((c) => (c > 0 ? 'same' : 'flipped')).join(', ')}`);
  // The first rows, component by component, once the sign is matched. The
  // tolerance is 3% of the column's typical size (its root mean square): a
  // cosine of 0.9999 still allows each entry to be off by about 1.4% of that.
  const n = log.nRows;
  reference.pca.scores_first_5_rows.forEach((row, i) => {
    for (let c = 0; c < 5; c++) {
      const typical = Math.sqrt(reference.pca.scores_first_5_components[c].reduce((a, b) => a + b * b, 0) / n);
      close(Math.sign(cosines[c]) * scores[i * k + c], row[c], 0.03 * typical, `cell ${i}, component ${c + 1}`);
    }
  });
});

test('with the default 4 power iterations the variance ratios still match, and the first two components', () => {
  // The fixture's spectrum is nearly flat from the fifth component on
  // (0.00757, 0.00751, 0.00740, ...), which is the hard case for a randomized
  // method. This records what the defaults give there, so that the comment
  // at the top of src/preprocess.js stays true.
  const { varianceRatio, cosines } = comparePcaWithScanpy({ seed: 42 });
  reference.pca.variance_ratio.forEach((ratio, c) => close(varianceRatio[c], ratio, 1e-3, `variance ratio of component ${c + 1}`));
  console.log(`PCA vs scanpy with the default 4 power iterations: |cosine| of the first five components ${cosines.map((c) => Math.abs(c).toFixed(5)).join(', ')}`);
  assert.ok(Math.abs(cosines[0]) > 0.999 && Math.abs(cosines[1]) > 0.999);
  assert.ok(cosines.every((cosine) => Math.abs(cosine) > 0.95));
});

test('choosePowerIters: 4 for the largest data the page takes, more where passes are cheap', () => {
  assert.equal(choosePowerIters(5000, 2000), 4);
  assert.equal(choosePowerIters(2638, 2000), 8);
  assert.equal(choosePowerIters(300, 2000), 10);
  assert.equal(choosePowerIters(30, 5), 10);
  assert.equal(choosePowerIters(200000, 40000), 4, 'never below the default');
});

test('timing: randomized PCA of 5,000 cells x 2,000 genes', { timeout: 300000 }, () => {
  const n = 5000, g = 2000, rank = 30;
  // Low-rank structure plus noise, generated cheaply: 30 hidden factors.
  const rng = mulberry32(11);
  const loadings = Float32Array.from({ length: rank * g }, () => randn(rng));
  const X = new Float32Array(n * g);
  const factors = new Float64Array(rank);
  for (let i = 0; i < n; i++) {
    for (let r = 0; r < rank; r++) factors[r] = randn(rng) * (rank - r);
    for (let j = 0; j < g; j++) {
      let value = rng() - 0.5;                        // noise
      for (let r = 0; r < rank; r++) value += factors[r] * loadings[r * g + j];
      X[i * g + j] = value;
    }
  }
  const pca = createRandomizedPCA(X, n, g, 50, { seed: 42 });
  const times = [];
  let more = true;
  while (more) {
    const started = performance.now();
    more = pca.step();
    times.push(performance.now() - started);
  }
  const total = times.reduce((a, b) => a + b);
  const { varianceRatio } = pca.result();
  console.log(`randomized PCA, 5,000 x 2,000 -> 50 components, 4 power iterations: ${(total / 1000).toFixed(2)} s in ${pca.steps} steps (longest step ${(Math.max(...times) / 1000).toFixed(2)} s); the first 30 components explain ${(100 * varianceRatio.slice(0, 30).reduce((a, b) => a + b)).toFixed(1)}% of the variance`);
  assert.ok(varianceRatio.slice(0, 30).reduce((a, b) => a + b) > 0.99, 'the 30 hidden factors are found');
});


/**********************************************
 *        Numeric tables, counts or not       *
 **********************************************/

test('centerColumns: mean 0, and variance 1 when asked; a constant column becomes 0', () => {
  const centered = centerColumns(Float32Array.from([1, 4, 3, 4, 5, 4]), 3, 2);
  assert.deepEqual(Array.from(centered), [-2, 0, 0, 0, 2, 0]);
  const scaled = centerColumns(Float32Array.from([1, 4, 3, 4, 5, 4]), 3, 2, true);
  assert.deepEqual(Array.from(scaled), [-1, 0, 0, 0, 1, 0], 'sd of 1, 3, 5 is 2');
  assert.throws(() => centerColumns(new Float32Array(5), 2, 3), /n x d = 2 x 3/);
});

test('numericToPca: up to 50 columns are only centered, in place', () => {
  const matrix = Float32Array.from([1, 10, 3, 20, 5, 60]);       // 3 rows x 2 columns
  const result = numericToPca(matrix, 3, 2);
  assert.equal(result.method, 'centered');
  assert.equal(result.k, 2);
  assert.equal(result.varianceRatio, null);
  assert.equal(result.scores, matrix, 'the same array, changed in place');
  assert.deepEqual(Array.from(matrix), [-2, -20, 0, -10, 2, 30]);
  assert.equal(MAX_COLUMNS, 50);
});

test('numericToPca: more than 50 columns are standardized and reduced to 50 by PCA', () => {
  const n = 80, d = 60;
  const { X } = matrixWithSpectrum(n, d, [30, 20, 10, 5], 6);
  for (let i = 0; i < n; i++) X[i * d + 7] = 4;                   // one column with no variation
  const result = numericToPca(X, n, d, { seed: 3 });
  assert.equal(result.method, 'pca');
  assert.equal(result.k, 50);
  assert.equal(result.scores.length, n * 50);
  const explained = result.varianceRatio.reduce((a, b) => a + b);
  assert.ok(explained > 0.99 && explained <= 1 + 1e-9, `the 50 components explain ${explained} of the variance`);
  assert.ok(result.scores.every(Number.isFinite), 'the constant column did not produce NaN');
  // The same matrix again gives the same scores.
  const again = matrixWithSpectrum(n, d, [30, 20, 10, 5], 6).X;
  for (let i = 0; i < n; i++) again[i * d + 7] = 4;
  assert.deepEqual(numericToPca(again, n, d, { seed: 3 }).scores, result.scores);
  assert.throws(() => numericToPca(new Float32Array(5), 2, 3), /n x d = 2 x 3/);
});

test('looksLikeCounts: whole numbers that are not negative, in at least 200 columns', () => {
  assert.equal(MIN_COUNT_COLUMNS, 200);
  const wide = (fill) => { const values = new Float32Array(2 * 200); values[5] = fill; return values; };
  assert.equal(looksLikeCounts(wide(7), 200), true);
  assert.equal(looksLikeCounts(wide(7), 199), false, 'too few columns to be genes');
  assert.equal(looksLikeCounts(wide(0.5), 200), false, 'a fraction');
  assert.equal(looksLikeCounts(wide(-1), 200), false, 'a negative number');
  assert.equal(looksLikeCounts(wide(NaN), 200), false);
  // A CSR matrix is asked the same way.
  assert.equal(looksLikeCounts(tiny10x().counts), true);
  assert.equal(looksLikeCounts(preparedTiny().log), false, 'log-normalized values are not counts');
  assert.equal(looksLikeCounts({ nCols: 20, data: Uint32Array.from([1, 2]) }), false);
});


/**********************************************
 *                Subsampling                 *
 **********************************************/

test('subsample keeps everything when there is nothing to remove', () => {
  assert.deepEqual(Array.from(subsample(4, 10)), [0, 1, 2, 3]);
  assert.deepEqual(Array.from(subsample(4, 4)), [0, 1, 2, 3]);
  assert.equal(subsample(0, 5).length, 0);
  assert.throws(() => subsample(10, 0), /cap a positive one/);
});

test('subsample: exactly cap cells, rising, no repeats, decided by the seed', () => {
  const kept = subsample(12000, 5000, { seed: 42 });
  assert.ok(kept instanceof Int32Array);
  assert.equal(kept.length, 5000);
  for (let i = 1; i < kept.length; i++) assert.ok(kept[i] > kept[i - 1], 'strictly rising, so no repeats');
  assert.ok(kept[0] >= 0 && kept[4999] < 12000);
  assert.deepEqual(subsample(12000, 5000, { seed: 42 }), kept, 'the same seed keeps the same cells');
  assert.notDeepEqual(subsample(12000, 5000, { seed: 43 }), kept);
  // Uniform: the kept cells are spread over the whole range.
  const mean = kept.reduce((a, b) => a + b) / kept.length;
  close(mean, 6000, 150, 'mean of the kept row numbers');
  assert.ok(kept.filter((i) => i < 6000).length > 2300 && kept.filter((i) => i < 6000).length < 2700);
});

test('subsample with strata uses stratifiedSubsample when it is written, and is uniform when it is not', () => {
  const strata = Int32Array.from({ length: 1000 }, (_, i) => (i < 900 ? 0 : 1));
  const kept = subsample(1000, 100, { seed: 5, strataCodes: strata });
  assert.equal(kept.length, 100);
  if (STRATIFIED_STUBBED) {
    assert.deepEqual(kept, subsample(1000, 100, { seed: 5 }), 'the fallback is the plain uniform sample');
  } else {
    assert.deepEqual(kept, stratifiedSubsample(strata, 100, 5));
    assert.equal(kept.filter((i) => i >= 900).length, 10, 'a tenth of the cells are in category 1, so a tenth of the sample is');
  }
  assert.throws(() => subsample(1000, 100, { strataCodes: new Int32Array(999) }), /expected 1000 strata codes, got 999/);
});

// Category sizes that do not divide evenly: 5,000 x size / 12,000 is a whole
// number for none of them, and the smallest category would round to 0.
const STRATA_SIZES = [7001, 3003, 1500, 301, 150, 44, 1];
function strataOf(sizes, seed = 21) {
  const codes = [];
  sizes.forEach((size, code) => { for (let i = 0; i < size; i++) codes.push(code); });
  const rng = mulberry32(seed);                         // shuffled, so categories are not blocks of rows
  for (let i = codes.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [codes[i], codes[j]] = [codes[j], codes[i]];
  }
  return Int32Array.from(codes);
}

test('stratifiedSubsample keeps exactly cap cells, rising and without repeats', TODO_STRATIFIED, () => {
  const strata = strataOf(STRATA_SIZES);
  const kept = stratifiedSubsample(strata, 5000, 42);
  assert.ok(kept instanceof Int32Array);
  assert.equal(kept.length, 5000);
  for (let i = 1; i < kept.length; i++) assert.ok(kept[i] > kept[i - 1]);
  assert.ok(kept[0] >= 0 && kept[kept.length - 1] < strata.length);
});

test('stratifiedSubsample keeps every category within 1 cell of its share, and at least 1 of each', TODO_STRATIFIED, () => {
  const strata = strataOf(STRATA_SIZES);
  const n = strata.length;
  for (const cap of [5000, 1000, 100, 7]) {
    const kept = stratifiedSubsample(strata, cap, 42);
    assert.equal(kept.length, cap, `cap ${cap}: exact total`);
    const perCategory = new Array(STRATA_SIZES.length).fill(0);
    for (const row of kept) perCategory[strata[row]] += 1;
    STRATA_SIZES.forEach((size, code) => {
      const share = cap * size / n;
      assert.ok(perCategory[code] >= 1, `cap ${cap}: category ${code} (${size} cells) was lost`);
      // The at-least-1 rule can push a category above its share; taking those
      // cells back from the others can push them a little below theirs.
      const slack = cap >= 100 ? 1 : STRATA_SIZES.length;
      assert.ok(Math.abs(perCategory[code] - share) <= slack || perCategory[code] === 1,
        `cap ${cap}: category ${code} kept ${perCategory[code]}, its share is ${share.toFixed(2)}`);
      assert.ok(perCategory[code] <= size);
    });
  }
});

test('stratifiedSubsample is decided by the seed: same seed same cells, another seed other cells but the same counts', TODO_STRATIFIED, () => {
  const strata = strataOf(STRATA_SIZES);
  const a = stratifiedSubsample(strata, 1000, 42);
  assert.deepEqual(stratifiedSubsample(strata, 1000, 42), a);
  const b = stratifiedSubsample(strata, 1000, 43);
  assert.notDeepEqual(b, a);
  const counts = (kept) => { const out = new Array(STRATA_SIZES.length).fill(0); for (const row of kept) out[strata[row]] += 1; return out; };
  assert.deepEqual(counts(b), counts(a), 'how many per category does not depend on the seed');
  // Category numbers that no cell has are skipped without trouble.
  const gappy = Int32Array.from({ length: 300 }, (_, i) => (i % 3 === 0 ? 5 : 2));
  const kept = stratifiedSubsample(gappy, 30, 1);
  assert.equal(kept.length, 30);
  assert.equal(kept.filter((row) => gappy[row] === 5).length, 10);
});

// Category k for sizes[k] cells, block after block; and how many cells of
// each category a sample kept.
const blocks = (sizes) => Int32Array.from(sizes.flatMap((size, code) => new Array(size).fill(code)));
const keptPerCategory = (strata, kept, c) => {
  const out = new Array(c).fill(0);
  for (const row of kept) out[strata[row]] += 1;
  return out;
};

test('stratifiedSubsample: how many cells each category keeps, on examples worked out by hand', TODO_STRATIFIED, () => {
  const allocation = (sizes, cap) => {
    const strata = blocks(sizes);
    return keptPerCategory(strata, stratifiedSubsample(strata, cap, 3), sizes.length);
  };
  assert.deepEqual(allocation([50, 30, 20], 10), [5, 3, 2], 'shares that are whole numbers');
  assert.deepEqual(allocation([5, 3, 2], 7), [4, 2, 1], 'shares 3.5, 2.1, 1.4: the cell left over goes to the largest fractional part');
  assert.deepEqual(allocation([3, 3], 3), [2, 1], 'a tie goes to the lower category number');
  assert.deepEqual(allocation([6, 3, 1], 5), [3, 1, 1], 'shares 3, 1.5, 0.5: the third is raised to 1, which uses up the half cell the second was owed');
  assert.deepEqual(allocation([8, 46, 46], 10), [1, 5, 4], 'shares 0.8, 4.6, 4.6: the category raised to 1 is not given a second cell');
  assert.deepEqual(allocation([1, 1, 1, 1, 48, 48], 10), [1, 1, 1, 1, 3, 3], 'four raised to 1 make two too many: one is taken back from each large category');
  assert.deepEqual(allocation([1, 1, 1, 1, 1, 1, 1, 1, 1, 991], 10), [1, 1, 1, 1, 1, 1, 1, 1, 1, 1], 'nine raised to 1: the large category gives back 8');
  assert.deepEqual(allocation([0, 40, 0, 60], 5), [0, 2, 0, 3], 'category numbers that no cell has');
});

test('stratifiedSubsample: what it refuses, and the case with nothing to choose', TODO_STRATIFIED, () => {
  assert.throws(() => stratifiedSubsample(blocks([2, 2, 2]), 2, 1), /cannot keep one cell of each of 3 categories in a sample of 2 cells/);
  assert.throws(() => stratifiedSubsample(Int32Array.from([0, -1, 0]), 2, 1), /cell 1 has category -1/);
  assert.throws(() => stratifiedSubsample(blocks([5, 5]), 0, 1), /cap must be a positive whole number, got 0/);
  assert.deepEqual(Array.from(stratifiedSubsample(blocks([2, 3]), 5, 1)), [0, 1, 2, 3, 4], 'cap = n: every cell');
  assert.deepEqual(Array.from(stratifiedSubsample(blocks([2, 3]), 9, 1)), [0, 1, 2, 3, 4], 'cap above n: every cell, not 9');
});

test('stratifiedSubsample picks the cells of a category uniformly: over many seeds each cell is kept about equally often', TODO_STRATIFIED, () => {
  // 20 cells of category 0 and 10 of category 1, interleaved. 6 are kept: 4
  // and 2, so every cell should be kept with probability 0.2.
  const strata = Int32Array.from({ length: 30 }, (_, i) => (i % 3 === 2 ? 1 : 0));
  const times = new Array(30).fill(0);
  const seeds = 4000;
  for (let seed = 0; seed < seeds; seed++) for (const row of stratifiedSubsample(strata, 6, seed)) times[row] += 1;
  // 4,000 samples at probability 0.2: 800 expected, standard deviation 25.3.
  times.forEach((count, row) => assert.ok(Math.abs(count - 800) < 5 * 25.3, `cell ${row} was kept ${count} times in ${seeds} samples`));
});

test('with more categories than cells to keep, subsample is uniform and describeSubsample says why', () => {
  const strata = Int32Array.from({ length: 500 }, (_, i) => i % 250);       // 250 categories of 2 cells each
  assert.equal(countCategories(strata), 250);
  assert.equal(countCategories(Int32Array.from([4, 4, 9])), 2, 'numbers that no cell has are not counted');
  assert.equal(countCategories(new Int32Array(0)), 0);
  assert.deepEqual(subsample(500, 100, { seed: 5, strataCodes: strata }), subsample(500, 100, { seed: 5 }),
    'one cell of each of 250 categories does not fit in 100: the plain uniform sample');
  const described = describeSubsample(500, 100, { seed: 5, stratifiedBy: 'clone', categories: 250 });
  assert.equal(described.fallback, STRATIFIED_STUBBED);
  assert.equal(described.note, STRATIFIED_STUBBED
    ? 'Subsampled 500 -> 100 cells (seed 5, uniform: stratifiedSubsample not written yet).'
    : 'Subsampled 500 -> 100 cells (seed 5, uniform: "clone" has 250 categories, too many to keep one cell of each).');
  if (!STRATIFIED_STUBBED) {
    // As many categories as cells kept still fits: exactly one of each.
    const kept = subsample(500, 250, { seed: 5, strataCodes: strata });
    assert.equal(new Set(Array.from(kept, (row) => strata[row])).size, 250);
    assert.equal(describeSubsample(500, 250, { seed: 5, stratifiedBy: 'clone', categories: 250 }).note,
      'Subsampled 500 -> 250 cells (seed 5, stratified by "clone").');
  }
});

test('describeSubsample says what was done, and whether stratifying was available', () => {
  assert.deepEqual(describeSubsample(4912, 4912), { note: null, fallback: false });
  assert.deepEqual(describeSubsample(12000, 5000, { seed: 42 }), { note: 'Subsampled 12,000 -> 5,000 cells (seed 42, uniform).', fallback: false });
  const stratified = describeSubsample(48300, 5000, { seed: 7, stratifiedBy: 'cell_type' });
  assert.equal(stratified.fallback, STRATIFIED_STUBBED);
  assert.equal(stratified.note, STRATIFIED_STUBBED
    ? 'Subsampled 48,300 -> 5,000 cells (seed 7, uniform: stratifiedSubsample not written yet).'
    : 'Subsampled 48,300 -> 5,000 cells (seed 7, stratified by "cell_type").');
});


/**********************************************
 *                  k-means                   *
 **********************************************/

// Three tight blobs in d dimensions, of sizes 50, 30 and 20, cells interleaved.
function blobs(d = 5, seed = 13) {
  const rng = mulberry32(seed);
  const truth = [];
  const sizes = [20, 50, 30];                           // blob 1 is the largest
  sizes.forEach((size, blob) => { for (let i = 0; i < size; i++) truth.push(blob); });
  for (let i = truth.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [truth[i], truth[j]] = [truth[j], truth[i]];
  }
  const X = new Float32Array(truth.length * d);
  truth.forEach((blob, i) => { for (let j = 0; j < d; j++) X[i * d + j] = (j === blob ? 10 : 0) + 0.3 * randn(rng); });
  return { X, truth, n: truth.length, d };
}

test('kmeans finds well-separated groups exactly, and numbers them largest first', () => {
  const { X, truth, n, d } = blobs();
  const codes = kmeans(X, n, d, 3, { seed: 42 });
  assert.ok(codes instanceof Int32Array);
  assert.equal(codes.length, n);
  // Blob 1 (50 cells) must be group 0, blob 2 (30) group 1, blob 0 (20) group 2.
  const expected = [2, 0, 1];
  truth.forEach((blob, i) => assert.equal(codes[i], expected[blob], `cell ${i} of blob ${blob}`));
});

test('kmeans is the same for the same seed, and gives one group for k = 1', () => {
  const { X, n, d } = blobs();
  assert.deepEqual(kmeans(X, n, d, 4, { seed: 3 }), kmeans(X, n, d, 4, { seed: 3 }));
  assert.deepEqual(Array.from(new Set(kmeans(X, n, d, 1))), [0]);
  // Sizes never go up from one group number to the next.
  const codes = kmeans(X, n, d, 6, { seed: 9 });
  const sizes = [];
  for (const code of codes) sizes[code] = (sizes[code] || 0) + 1;
  for (let c = 1; c < sizes.length; c++) assert.ok(sizes[c] <= sizes[c - 1], `group ${c} is larger than group ${c - 1}`);
  assert.equal(sizes.reduce((a, b) => a + b), n);
});

test('kmeans returns fewer groups when the data has fewer distinct points than k', () => {
  // 10 cells on only two different points.
  const X = Float32Array.from({ length: 10 * 2 }, (_, at) => (Math.floor(at / 2) < 7 ? 1 : 5));
  const codes = kmeans(X, 10, 2, 4);
  assert.deepEqual(Array.from(codes), [0, 0, 0, 0, 0, 0, 0, 1, 1, 1]);
  assert.throws(() => kmeans(X, 10, 2, 11), /k must be a whole number from 1 to n = 10/);
  assert.throws(() => kmeans(X, 9, 2, 2), /n x d = 9 x 2/);
});
