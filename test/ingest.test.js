// src/ingest.js, run directly (not through the worker): from the fixture
// files in test/fixtures/ to a Dataset, on each of the three paths (10x
// folder, counts table, numeric table), with subsampling, cancelling, and
// the look the upload panel takes before loading.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { mulberry32, randn } from '../src/tsne.js';
import { checkDataset, hasCounts, capabilities } from '../src/dataset.js';
import { LABEL_PALETTE } from '../src/palette.js';
import { highlyVariableGenes, stratifiedSubsample, defaultMinGenes } from '../src/preprocess.js';
import { ParseError } from '../src/parsers/bytes.js';
import { sniff } from '../src/parsers/csv.js';
import { ingest, inspect, labelsOfSniff, datasetTransferList, createMemoryMeter, PHASES, DEFAULT_OPTIONS, MIN_CELLS } from '../src/ingest.js';
import { normalizeCounts, DEFAULTS as ZIFA_DEFAULTS } from '../src/zifa.js';

const fixturePath = (path) => new URL(`./fixtures/${path}`, import.meta.url);
const fixtureText = (path) => readFileSync(fixturePath(path), 'utf8');
const fixture = (path, name = path.split('/').pop()) => new File([readFileSync(fixturePath(path))], name);
const reference = JSON.parse(fixtureText('reference.json'));
const tiny10x = (withMetadata = true) => [
  fixture('tiny_10x/matrix.mtx.gz'), fixture('tiny_10x/features.tsv.gz'), fixture('tiny_10x/barcodes.tsv.gz'),
  ...(withMetadata ? [fixture('tiny_10x/metadata.csv')] : []),
];
const barcodes = gunzipSync(readFileSync(fixturePath('tiny_10x/barcodes.tsv.gz'))).toString('utf8').trim().split('\n');
const cellTypeOf = new Map(fixtureText('tiny_10x/metadata.csv').trim().split('\n').slice(1).map((line) => { const [barcode, type] = line.split(','); return [barcode, type]; }));

// Is a (YOU WRITE) function still the stub? The pipeline runs either way;
// this only chooses which notes to expect, and marks the comparison with
// scanpy's PCA as todo while the gene selection is a stand-in.
const isStub = (fn, ...args) => { try { fn(...args); return false; } catch (error) { return error.message === 'TODO: implement'; } };
const HVG_STUBBED = isStub(highlyVariableGenes, { nRows: 2, nCols: 2, nnz: 2, indptr: Uint32Array.from([0, 1, 2]), indices: Uint16Array.from([0, 1]), data: Float32Array.from([1, 1]) }, 1);
const STRATIFIED_STUBBED = isStub(stratifiedSubsample, Int32Array.from([0, 0, 1, 1]), 2, 1);

// Run ingest and keep the phases it reported, in order, without repeats.
async function load(files, plan = null, options = {}, hooks = {}) {
  const phases = [];
  const progress = {};
  const dataset = await ingest(files, plan, options, {
    status: (phase, share) => {
      if (phases[phases.length - 1] !== phase) phases.push(phase);
      if (share !== null) (progress[phase] ||= []).push(share);
    },
    ...hooks,
  });
  return { dataset, phases, progress };
}

// The loads several tests look at, done once.
const cache = new Map();
const once = (key, make) => { if (!cache.has(key)) cache.set(key, make()); return cache.get(key); };
const loaded10x = () => once('10x', () => load(tiny10x()));
const loadedCounts = () => once('counts', () => load([fixture('tiny_counts.csv')]));
const loadedNumeric = () => once('numeric', () => load([fixture('tiny_numeric.csv')]));


/**********************************************
 *               The 10x path                 *
 **********************************************/

test('a 10x folder with metadata becomes a valid Dataset with counts and the cell_type labels', async () => {
  const { dataset: ds, phases } = await loaded10x();
  assert.equal(checkDataset(ds), ds);
  assert.equal(ds.source, 'upload');
  assert.equal(ds.id, 'upload');
  assert.equal(ds.loadCounts, null);
  assert.equal(hasCounts(ds), true);
  assert.deepEqual(capabilities(ds), { counts: true });

  // The cells that pass scanpy's quality filter, in file order.
  assert.equal(ds.n, reference.qc.kept_cells.length);
  assert.deepEqual(ds.cellIds, reference.qc.kept_cells.map((cell) => barcodes[cell]));
  assert.equal(ds.d, 50);
  assert.ok(ds.pca instanceof Float32Array);
  assert.equal(ds.pca.length, ds.n * 50);

  // The cell types, joined by barcode.
  assert.equal(ds.labelColumns.length, 1);
  const [column] = ds.labelColumns;
  assert.equal(column.name, 'cell_type');
  assert.equal(ds.activeLabel, 0);
  ds.cellIds.forEach((barcode, i) => assert.equal(column.categories[column.codes[i]], cellTypeOf.get(barcode), `cell ${i}`));
  // Largest category first, with the palette's colors in order.
  const sizes = column.categories.map((_, code) => column.codes.filter((c) => c === code).length);
  for (let c = 1; c < sizes.length; c++) assert.ok(sizes[c] <= sizes[c - 1]);
  assert.deepEqual(column.colors, LABEL_PALETTE.slice(0, column.categories.length));

  assert.deepEqual(phases, ['reading', 'parsing', 'subsampling', 'qc', 'normalizing', 'selecting genes', 'scaling', 'pca'], 'every phase, in order; no clustering when there are labels');
  for (const phase of phases) assert.ok(PHASES.includes(phase));
});

test('the counts a 10x Dataset keeps are the raw counts of the selected genes, as ZIFA reads them', async () => {
  const { dataset: ds } = await loaded10x();
  assert.equal(ds.counts.nRows, ds.n);
  assert.equal(ds.counts.nCols, 2000);
  assert.equal(ds.genes.genes.length, 2000);
  assert.deepEqual(Array.from(ds.genes.hvgRank), Array.from({ length: 2000 }, (_, j) => j), 'the columns are in rank order already');
  assert.deepEqual(Array.from(ds.genes.librarySize), reference.qc.library_size, "each cell's total over ALL genes, as scanpy's reference has it");
  assert.ok(ds.genes.genes.every((symbol) => typeof symbol === 'string' && symbol.length > 0));
  // Raw counts: whole numbers.
  assert.ok(ds.counts.data.every((value) => Number.isInteger(value) && value > 0));
  // No cell has more counts in the selected genes than in all genes.
  for (let i = 0; i < ds.n; i++) {
    let sum = 0;
    for (let at = ds.counts.indptr[i]; at < ds.counts.indptr[i + 1]; at++) sum += ds.counts.data[at];
    assert.ok(sum <= ds.genes.librarySize[i]);
  }
  // zifa.js takes it exactly as it takes data/counts2000.bin: the first G columns.
  const Y = normalizeCounts(ds.counts, ds.genes.librarySize, ZIFA_DEFAULTS.genes);
  assert.equal(Y.n, ds.n);
  assert.equal(Y.g, ZIFA_DEFAULTS.genes);
});

test('the notes of a 10x load say what was read, joined, removed, selected and reduced', async () => {
  const { dataset: ds } = await loaded10x();
  const notes = ds.notes.join('\n');
  assert.match(notes, /^Read a 10x folder: 300 cells x 5,200 genes, [\d,]+ counts above 0 \(matrix\.mtx\.gz\)\. 3 features that are not genes were left out \(3 Antibody Capture\)\./);
  assert.match(notes, /metadata\.csv: matched 300 of 300 cells on column "barcode"; label columns: cell_type; not used: n_counts/);
  assert.match(notes, /Removed 23 cells with fewer than 200 genes; 277 are left\./);
  assert.match(notes, /Removed 1,472 genes found in fewer than 3 cells; 3,728 are left\./);
  assert.match(notes, /Normalized each cell to 10,000 counts/);
  assert.match(notes, HVG_STUBBED
    ? /Gene selection: simple variance ranking \(highlyVariableGenes not written yet\)\./
    : /Gene selection: the 2,000 most variable of 3,728 genes \(Seurat flavor, as in scanpy\)\./);
  assert.match(notes, /Scaled each selected gene to mean 0 and variance 1, clipped at 10 standard deviations\./);
  assert.match(notes, /PCA: 50 components of the 2,000 scaled genes, holding \d+% of their variance \(randomized, 10 power iterations, seed 42\)\./);
  assert.match(notes, /Peak memory while loading: about \d+ MB \(estimated from the sizes of the arrays\)\.$/);
  assert.equal(/Stand-ins were used for functions that are not written yet: highlyVariableGenes \(variance ranking instead\)\./.test(notes), HVG_STUBBED);
  assert.ok(!notes.includes('Subsampled'), '300 cells are under the cap');
});

test("the PCA of a 10x Dataset is close to scanpy's", { todo: HVG_STUBBED ? 'highlyVariableGenes is still a stub in src/preprocess.js: the stand-in selects other genes than scanpy, so the components differ' : false }, async () => {
  const { dataset: ds } = await loaded10x();
  const n = ds.n;
  reference.pca.scores_first_5_components.forEach((expected, c) => {
    let dot = 0, ours = 0, theirs = 0;
    for (let i = 0; i < n; i++) { dot += ds.pca[i * 50 + c] * expected[i]; ours += ds.pca[i * 50 + c] ** 2; theirs += expected[i] ** 2; }
    // 95% of the genes are shared with scanpy's selection, not all: the
    // components agree closely, not to the last digit.
    assert.ok(Math.abs(dot) / Math.sqrt(ours * theirs) > 0.98, `component ${c + 1}: cosine ${dot / Math.sqrt(ours * theirs)}`);
  });
});

test('a 10x folder without metadata is grouped by k-means', async () => {
  const { dataset: ds, phases } = await load(tiny10x(false), null, { kmeansK: 5 });
  assert.equal(checkDataset(ds), ds);
  assert.equal(phases[phases.length - 1], 'clustering');
  assert.equal(ds.labelColumns.length, 1);
  assert.equal(ds.labelColumns[0].name, 'k-means (k = 5)');
  assert.deepEqual(ds.labelColumns[0].categories, ['Cluster 1', 'Cluster 2', 'Cluster 3', 'Cluster 4', 'Cluster 5']);
  assert.equal(new Set(ds.labelColumns[0].codes).size, 5);
  assert.match(ds.notes.join('\n'), /came with no labels, so the cells were grouped by k-means \(k = 5, seed 42\) on the 50 components\. The groups are a first guess, not cell types\./);
});

test('with cluster set, k-means is added next to the labels the data came with, and colors the cells', async () => {
  const { dataset: ds, phases } = await load(tiny10x(), null, { cluster: true, kmeansK: 4 });
  assert.equal(checkDataset(ds), ds);
  assert.deepEqual(ds.labelColumns.map((column) => column.name), ['cell_type', 'k-means (k = 4)']);
  assert.equal(ds.activeLabel, 1, 'colored by the clusters; the cell types are one "Color by" away');
  assert.equal(phases[phases.length - 1], 'clustering');
  assert.match(ds.notes.join('\n'), /As asked, the cells were grouped by k-means \(k = 4, seed 42\)/);
});

test('a 10x folder larger than the cap is subsampled before its matrix is read', async () => {
  const { dataset: ds } = await load(tiny10x(), null, { cap: 120, minGenesPerCell: 0 });
  assert.equal(ds.n, 120, 'exactly the cap (with the gene threshold at 0 the quality filter removes no cell)');
  assert.match(ds.notes.join('\n'), STRATIFIED_STUBBED
    ? /Subsampled 300 -> 120 cells \(seed 42, uniform: stratifiedSubsample not written yet\)\./
    : /Subsampled 300 -> 120 cells \(seed 42, stratified by "cell_type"\)\./);
  // The same cells every time, and other cells with another seed.
  const again = await load(tiny10x(), null, { cap: 120, minGenesPerCell: 0 });
  assert.deepEqual(again.dataset.cellIds, ds.cellIds);
  assert.deepEqual(again.dataset.pca, ds.pca);
  const other = await load(tiny10x(), null, { cap: 120, minGenesPerCell: 0, seed: 7 });
  assert.notDeepEqual(other.dataset.cellIds, ds.cellIds);
  // Asked not to stratify: plain uniform, whatever is written.
  const uniform = await load(tiny10x(), null, { cap: 120, minGenesPerCell: 0, stratify: false });
  assert.match(uniform.dataset.notes.join('\n'), /Subsampled 300 -> 120 cells \(seed 42, uniform\)\./);
});


/**********************************************
 *              The table paths               *
 **********************************************/

test('a table of whole numbers takes the counts path, and ZIFA can use it', async () => {
  const { dataset: ds, phases } = await loadedCounts();
  assert.equal(checkDataset(ds), ds);
  assert.equal(hasCounts(ds), true);
  assert.equal(ds.name, 'tiny_counts');
  assert.deepEqual(phases, ['reading', 'parsing', 'subsampling', 'qc', 'normalizing', 'selecting genes', 'scaling', 'pca']);
  // 500 genes: the gene threshold is a tenth of that, and every cell passes.
  assert.equal(defaultMinGenes(500), reference.tiny_counts_csv.min_genes);
  assert.equal(ds.n, reference.tiny_counts_csv.kept_cells);
  assert.equal(ds.n, 300);
  assert.equal(ds.d, 50);
  assert.ok(ds.counts.nCols <= 500 && ds.counts.nCols > 400, `${ds.counts.nCols} genes left`);
  assert.equal(ds.labelColumns[0].name, 'cell_type');
  ds.cellIds.forEach((barcode, i) => assert.equal(ds.labelColumns[0].categories[ds.labelColumns[0].codes[i]], cellTypeOf.get(barcode)));
  const notes = ds.notes.join('\n');
  assert.match(notes, /^Read a table: 300 cells x 500 columns of numbers \(tiny_counts\.csv, a line per cell\)\./);
  assert.match(notes, /Every cell has at least 50 genes \(the usual 200, lowered because the data has only 500 genes\): none removed\./);
});

test('with the usual threshold of 200 genes most cells of the 500-gene table are removed, as scanpy would', async () => {
  const { dataset: ds } = await load([fixture('tiny_counts.csv')], null, { minGenesPerCell: 200 });
  assert.equal(ds.n, reference.tiny_counts_csv.kept_cells_at_200);
  assert.match(ds.notes.join('\n'), /Removed 189 cells with fewer than 200 genes; 111 are left\./);
});

test('a table of decimals takes the numeric path: its 20 columns, centered, and no counts', async () => {
  const { dataset: ds, phases } = await loadedNumeric();
  assert.equal(checkDataset(ds), ds);
  assert.equal(hasCounts(ds), false);
  assert.deepEqual(capabilities(ds), { counts: false }, 'so the ZIFA tab is disabled, with its reason');
  assert.equal(ds.counts, null);
  assert.equal(ds.genes, null);
  assert.deepEqual(phases, ['reading', 'parsing', 'subsampling', 'pca'], 'nothing to filter, normalize or select');
  assert.equal(ds.n, 300);
  assert.equal(ds.d, 20, 'no PCA: 20 columns is under 50');

  // The file's numbers, minus each column's mean.
  const lines = fixtureText('tiny_numeric.csv').trim().split('\n').slice(1).map((line) => line.split(','));
  for (let j = 0; j < 20; j++) {
    const mean = lines.reduce((sum, line) => sum + Number(line[j + 1]), 0) / 300;
    for (const i of [0, 1, 150, 299]) assert.ok(Math.abs(ds.pca[i * 20 + j] - (Number(lines[i][j + 1]) - mean)) < 1e-4, `cell ${i}, column ${j}`);
  }
  assert.deepEqual(ds.cellIds, lines.map((line) => line[0]));
  assert.equal(ds.labelColumns[0].name, 'cell_type');
  assert.match(ds.notes.join('\n'), /The values are not counts, so nothing was normalized: the 20 columns are used as they are, each centered on 0\./);
});

// A numeric table of n cells in three groups, with a label column, as CSV text.
function numericTable(n, d, seed = 3) {
  const rng = mulberry32(seed);
  const lines = [`cell,${Array.from({ length: d }, (_, j) => `f${j}`).join(',')},group`];
  for (let i = 0; i < n; i++) {
    const group = i % 10 === 0 ? 2 : i % 2;             // 45%, 45% and 10% of the cells
    lines.push(`cell${i},${Array.from({ length: d }, (_, j) => ((j === group ? 6 : 0) + randn(rng)).toFixed(3)).join(',')},g${group}`);
  }
  return new File([`${lines.join('\n')}\n`], 'groups.csv');
}

test('a label column with more categories than cells to keep cannot be stratified by: uniform, and the notes say why', async () => {
  // 400 cells; the text column "clone" has 200 values, two cells each. With
  // 100 cells kept, one cell of each clone is impossible.
  const rng = mulberry32(11);
  const lines = ['cell,f0,f1,f2,f3,f4,clone'];
  for (let i = 0; i < 400; i++) lines.push(`cell${i},${Array.from({ length: 5 }, () => randn(rng).toFixed(3)).join(',')},clone${i % 200}`);
  const { dataset: ds } = await load([new File([`${lines.join('\n')}\n`], 'clones.csv')], null, { cap: 100 });
  assert.equal(checkDataset(ds), ds);
  assert.equal(ds.n, 100);
  assert.equal(ds.labelColumns[0].name, 'clone');
  assert.match(ds.notes.join('\n'), STRATIFIED_STUBBED
    ? /Subsampled 400 -> 100 cells \(seed 42, uniform: stratifiedSubsample not written yet\)\./
    : /Subsampled 400 -> 100 cells \(seed 42, uniform: "clone" has 200 categories, too many to keep one cell of each\)\./);
});

test('a 12,000-cell table is subsampled to exactly 5,000, the same 5,000 every time', async () => {
  const file = numericTable(12000, 5);
  const { dataset: ds } = await load([file]);
  assert.equal(checkDataset(ds), ds);
  assert.equal(ds.n, 5000);
  assert.equal(ds.cellIds.length, 5000);
  assert.equal(new Set(ds.cellIds).size, 5000, 'no cell twice');
  // In file order.
  const numbers = ds.cellIds.map((id) => Number(id.slice(4)));
  for (let i = 1; i < numbers.length; i++) assert.ok(numbers[i] > numbers[i - 1]);
  assert.match(ds.notes.join('\n'), STRATIFIED_STUBBED
    ? /Read a table: 12,000 cells x 5 columns[^\n]*\n(?:[^\n]*\n)*?Subsampled 12,000 -> 5,000 cells \(seed 42, uniform: stratifiedSubsample not written yet\)\./
    : /Subsampled 12,000 -> 5,000 cells \(seed 42, stratified by "group"\)\./);
  assert.equal(/Stand-ins were used[^\n]*stratifiedSubsample \(uniform sampling instead\)/.test(ds.notes.join('\n')), STRATIFIED_STUBBED);
  // Every group is still there, in about its share.
  const column = ds.labelColumns[0];
  const share = (name) => column.codes.filter((code) => column.categories[code] === name).length / 5000;
  assert.ok(Math.abs(share('g2') - 0.1) < 0.02, `g2 is ${share('g2')} of the sample`);

  const again = await load([numericTable(12000, 5)]);
  assert.deepEqual(again.dataset.cellIds, ds.cellIds, 'deterministic');
  assert.deepEqual(again.dataset.pca, ds.pca);
  const lower = await load([numericTable(12000, 5)], null, { cap: 1000 });
  assert.equal(lower.dataset.n, 1000);
});

test('a numeric table with more than 50 columns is reduced to 50 by PCA', async () => {
  const { dataset: ds, phases, progress } = await load([numericTable(200, 80)]);
  assert.equal(ds.n, 200);
  assert.equal(ds.d, 50);
  assert.deepEqual(phases, ['reading', 'parsing', 'subsampling', 'pca']);
  assert.ok(progress.pca.length > 3, 'the PCA reports its steps');
  assert.equal(progress.pca[progress.pca.length - 1], 1);
  assert.match(ds.notes.join('\n'), /each of the 80 columns was scaled to mean 0 and variance 1, and PCA reduced them to 50 components holding \d+% of the variance/);
});

test('a plan chosen by the visitor is followed, and the label column they picked colors the cells', async () => {
  const file = new File(['cell,x,y,z,batch,kind\n' + Array.from({ length: 40 }, (_, i) => `c${i},${i},${i * 2},${(i * 7) % 5},b${i % 2},k${i % 3}`).join('\n') + '\n'], 'mine.csv');
  const sniffed = await sniff(file);
  assert.deepEqual(sniffed.plan.labelColumns, [4, 5]);
  // Ignore column z, color by "kind".
  const { dataset: ds } = await load([file], { ...sniffed.plan, featureColumns: [1, 2] }, { labelColumn: 'kind', name: 'My cells' });
  assert.equal(ds.name, 'My cells');
  assert.equal(ds.d, 2);
  assert.deepEqual(ds.labelColumns.map((column) => column.name), ['batch', 'kind']);
  assert.equal(ds.activeLabel, 1);
  // A name that is not a column falls back to the first.
  const fallback = await load([file], sniffed.plan, { labelColumn: 'nothing' });
  assert.equal(fallback.dataset.activeLabel, 0);
});


/**********************************************
 *           Problems and cancelling          *
 **********************************************/

test('problems are reported in words: a missing file, too few cells, a matrix that is not counts', async () => {
  await assert.rejects(ingest([fixture('tiny_10x/matrix.mtx.gz'), fixture('tiny_10x/features.tsv.gz')]), /Missing: barcodes\.tsv or barcodes\.tsv\.gz \(one line per cell\)\./);
  await assert.rejects(ingest([]), /No file selected\./);
  await assert.rejects(ingest([numericTable(MIN_CELLS - 1, 4)]), /The table has 29 cells, and this page needs at least 30\. If its columns are the cells, switch the orientation/);
  await assert.rejects(ingest(tiny10x(), null, { minGenesPerCell: 5000 }), /Only 0 of 300 cells have at least 5,000 genes with a count above 0, and this page needs at least 30 cells/);
  const oneColumn = new File(['cell,x\n' + Array.from({ length: 40 }, (_, i) => `c${i},${i}.5`).join('\n') + '\n'], 'one.csv');
  await assert.rejects(ingest([oneColumn]), /has 1 column of numbers, and a picture needs at least 2/);

  // A "real" matrix of normalized values is not raw counts.
  const real = new File(['%%MatrixMarket matrix coordinate real general\n2 2 2\n1 1 0.5\n2 2 1.5\n'], 'matrix.mtx');
  const two = (name, text) => new File([text], name);
  await assert.rejects(ingest([real, two('barcodes.tsv', 'A-1\nC-1\n'), two('genes.tsv', 'g1\tG1\ng2\tG2\n')]),
    (error) => error instanceof ParseError && /matrix\.mtx: the matrix holds values that are not counts/.test(error.message) && /principal components/.test(error.fix));
});

test('cancelling at any checkpoint returns nothing, and leaves nothing behind', async () => {
  const { dataset: complete } = await loaded10x();
  // How many checkpoints a whole load passes.
  let total = 0;
  await ingest(tiny10x(), null, {}, { checkpoint: async () => { total += 1; return true; } });
  assert.ok(total >= 8, `a load passes ${total} checkpoints`);

  // Cancel at the first, a middle and the last checkpoint.
  for (const stopAt of [1, 2, Math.ceil(total / 2), total]) {
    let calls = 0;
    const phases = [];
    const result = await ingest(tiny10x(), null, {}, {
      checkpoint: async () => { calls += 1; return calls < stopAt; },
      status: (phase) => { if (phases[phases.length - 1] !== phase) phases.push(phase); },
    });
    assert.equal(result, null, `cancelled at checkpoint ${stopAt}: no Dataset`);
    assert.equal(calls, stopAt, 'no work after the cancelling checkpoint');
    assert.ok(!phases.includes('done'));
  }
  // The next load is not affected by the cancelled ones.
  const { dataset: after } = await load(tiny10x());
  assert.deepEqual(after.pca, complete.pca);
  assert.deepEqual(after.cellIds, complete.cellIds);
  assert.deepEqual(after.notes, complete.notes);
});

test('an aborted signal cancels a load, also before it starts', async () => {
  const before = new AbortController();
  before.abort();
  assert.equal(await ingest(tiny10x(), null, {}, { signal: before.signal }), null);
  const during = new AbortController();
  const result = await ingest([fixture('tiny_counts.csv')], null, {}, { signal: during.signal, status: (phase) => { if (phase === 'qc') during.abort(); } });
  assert.equal(result, null);
});


/**********************************************
 *        inspect, transfer, and timing       *
 **********************************************/

test('inspect: a 10x folder, without reading its matrix', async () => {
  const look = await inspect(tiny10x());
  assert.equal(look.kind, '10x');
  assert.deepEqual(look.problems, []);
  assert.equal(look.cells, 300);
  assert.equal(look.cellsExact, true);
  assert.deepEqual(look.files, [
    { name: 'matrix.mtx.gz', text: '10x counts' },
    { name: 'barcodes.tsv.gz', text: '300 cells' },
    { name: 'features.tsv.gz', text: '5,200 genes (and 3 other features, left out)' },
    { name: 'metadata.csv', text: 'will be joined on "barcode" (300 of 300 cells matched)' },
  ]);
  assert.deepEqual(look.metadata.barcodeColumn, 'barcode');
  assert.equal(look.metadata.skipped[0].name, 'n_counts');

  assert.equal(look.labels.length, 1);
  const [label] = look.labels;
  assert.equal(label.name, 'cell_type');
  assert.equal(label.sampled, false, 'counted over every cell');
  assert.equal(label.categories, new Set(cellTypeOf.values()).size);
  assert.equal(label.largest.length, 5);
  for (let i = 1; i < 5; i++) assert.ok(label.largest[i].count <= label.largest[i - 1].count);
  const expected = [...cellTypeOf.values()].filter((type) => type === label.largest[0].name).length;
  assert.equal(label.largest[0].count, expected);
});

test('inspect: an incomplete folder, a table, and files it cannot use', async () => {
  const partial = await inspect([fixture('tiny_10x/matrix.mtx.gz'), fixture('tiny_10x/barcodes.tsv.gz')]);
  assert.equal(partial.kind, '10x');
  assert.deepEqual(partial.problems, ['Missing: features.tsv, features.tsv.gz or genes.tsv (one line per gene).']);
  assert.equal(partial.cells, 300, 'what can be read is still reported');

  const table = await inspect([fixture('tiny_counts.csv'), new File(['x'], 'notes.docx')]);
  assert.equal(table.kind, 'table');
  assert.deepEqual(table.problems, []);
  assert.equal(table.sniffed.nColumns, 502);
  assert.ok(Math.abs(table.cells - 300) <= 30);
  assert.equal(table.cellsExact, false, 'an estimate from the first lines');
  assert.deepEqual(table.files, [{ name: 'tiny_counts.csv', text: 'a table with 502 columns' }, { name: 'notes.docx', text: 'not used' }]);
  assert.equal(table.labels.length, 1);
  assert.equal(table.labels[0].name, 'cell_type');
  assert.equal(table.labels[0].sampled, true);
  assert.ok(table.labels[0].largest.length >= 1 && table.labels[0].largest.length <= 5);
  // The same summary for a column the visitor turns into a label by hand.
  assert.equal(labelsOfSniff(table.sniffed, [0])[0].name, 'barcode');

  const bad = await inspect([new File([''], 'empty.csv')]);
  assert.equal(bad.kind, 'table');
  assert.match(bad.problems[0], /^empty\.csv: the file is empty\./);
  assert.deepEqual((await inspect([new File(['x'], 'figure.png')])).problems.length, 1);
});

test('a Dataset can be handed to the page: its buffers transfer, each listed once', async () => {
  const { dataset } = await load(tiny10x(), null, { cap: 60, minGenesPerCell: 0 });
  const buffers = datasetTransferList(dataset);
  assert.equal(new Set(buffers).size, buffers.length);
  assert.ok(buffers.includes(dataset.pca.buffer));
  assert.ok(buffers.includes(dataset.counts.data.buffer));
  assert.ok(buffers.every((buffer) => buffer instanceof ArrayBuffer));
  const bytes = buffers.reduce((sum, buffer) => sum + buffer.byteLength, 0);

  // What postMessage does: a structured clone that moves the listed buffers.
  const arrived = structuredClone(dataset, { transfer: buffers });
  assert.equal(checkDataset(arrived), arrived, 'still a valid Dataset on the other side');
  assert.equal(arrived.n, 60);
  assert.equal(dataset.pca.length, 0, 'the sender no longer holds the numbers: they were moved, not copied');
  assert.equal(datasetTransferList(arrived).reduce((sum, buffer) => sum + buffer.byteLength, 0), bytes);
  // A Dataset without counts has less to hand over.
  const numeric = await load([fixture('tiny_numeric.csv')]);
  assert.equal(datasetTransferList(numeric.dataset).length, 2, 'the components and one label column');
});

test('the memory meter reports the largest total held at once', () => {
  const meter = createMemoryMeter();
  meter.hold('a', 100);
  meter.hold('b', 50);
  meter.release('a');
  meter.hold('c', 20);
  assert.equal(meter.peak(), 150);
  meter.hold('b', 500);                      // holding a name again replaces its size
  assert.equal(meter.peak(), 520);
  meter.release('nothing');                   // releasing what is not held changes nothing
  assert.equal(meter.peak(), 520);
  assert.equal(DEFAULT_OPTIONS.cap, 5000);
  assert.equal(DEFAULT_OPTIONS.seed, 42);
  assert.equal(DEFAULT_OPTIONS.kmeansK, 8);
});

test('timing: a 10x folder of 6,000 cells x 4,000 genes, capped at 5,000', { timeout: 600000 }, async () => {
  // Three kinds of cell, each with its own set of active genes, so that there
  // is structure for the PCA to find. Written as Matrix Market bytes.
  const nCells = 6000, nGenes = 4000, perCell = 600;
  const rng = mulberry32(29);
  const body = new Uint8Array(nCells * perCell * 16);
  let at = 0;
  const digits = (value) => {
    let length = 1;
    for (let rest = value; rest >= 10; rest = Math.floor(rest / 10)) length += 1;
    for (let i = length - 1, v = value; i >= 0; i--) { body[at + i] = 48 + (v % 10); v = Math.floor(v / 10); }
    at += length;
  };
  const kinds = [];
  for (let cell = 1; cell <= nCells; cell++) {
    const kind = cell % 3;
    kinds.push(kind);
    // One gene out of every block of 6 or 7; a third of the blocks prefer a
    // gene that depends on the kind of cell.
    for (let block = 0; block < perCell; block++) {
      const width = Math.floor(nGenes / perCell);
      const offset = block % 3 === 0 && rng() < 0.8 ? kind : Math.floor(rng() * width);
      digits(block * width + 1 + Math.min(offset, width - 1)); body[at++] = 32;
      digits(cell); body[at++] = 32;
      digits(1 + Math.floor(rng() * rng() * 20)); body[at++] = 10;
    }
  }
  const header = `%%MatrixMarket matrix coordinate integer general\n${nGenes} ${nCells} ${nCells * perCell}\n`;
  const files = [
    new File([header, body.subarray(0, at)], 'matrix.mtx'),
    new File([Array.from({ length: nCells }, (_, c) => `CELL${c}-1`).join('\n')], 'barcodes.tsv'),
    new File([Array.from({ length: nGenes }, (_, g) => `ENSG${g}\tGene${g}\tGene Expression`).join('\n')], 'features.tsv'),
    new File([`barcode,kind\n${kinds.map((kind, c) => `CELL${c}-1,kind${kind}`).join('\n')}\n`], 'metadata.csv'),
  ];

  const started = performance.now();
  const marks = [];                            // [phase, time it began]
  const dataset = await ingest(files, null, {}, { status: (phase) => { if (!marks.length || marks[marks.length - 1][0] !== phase) marks.push([phase, performance.now()]); } });
  const ended = performance.now();
  assert.equal(checkDataset(dataset), dataset);
  assert.equal(dataset.n, 5000);
  assert.equal(dataset.d, 50);
  assert.equal(dataset.counts.nCols, 2000);
  const seconds = marks.map(([phase, time], i) => `${phase} ${(((i + 1 < marks.length ? marks[i + 1][1] : ended) - time) / 1000).toFixed(2)} s`);
  console.log(`ingest, 10x folder of 6,000 cells x 4,000 genes (${(files[0].size / 1048576).toFixed(0)} MB of text) -> 5,000 cells x 50 components: ${((ended - started) / 1000).toFixed(2)} s in total; ${seconds.join(', ')}`);
  console.log(`  ${dataset.notes[dataset.notes.length - 1]}`);
});
