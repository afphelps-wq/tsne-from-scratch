// src/dataset.js in Node: the Dataset shape, its checks, the built-in dataset
// (fetch is replaced by a stand-in that serves the real files in data/ from
// disk, as in test/data.test.js), label colors, and the 'data' message.

import { test, beforeEach, after } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { load, forget } from '../src/data.js';
import {
  checkDataset, hasCounts, capabilities, ensureCounts, builtinDataset,
  labelColors, setActiveLabel, activeColumn, cellText, dataMessage,
} from '../src/dataset.js';
import { ALGORITHMS, REQUIREMENTS, unmetRequirement, findAlgorithm } from '../src/algorithms.js';
import { NO_LABEL_COLOR } from '../src/palette.js';

const repoFile = (path) => new URL(`../${path}`, import.meta.url);

// --- the stand-in for fetch --------------------------------------------------

const requests = [];          // every URL asked for, in order
let failing = null;           // a URL to answer with HTTP 500, or null

function response(bytes, status = 200) {
  return {
    ok: status >= 200 && status < 300,
    status,
    arrayBuffer: async () => bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength),
    json: async () => JSON.parse(Buffer.from(bytes).toString('utf8')),
  };
}

const realFetch = globalThis.fetch;
globalThis.fetch = async (url) => {
  requests.push(url);
  return url === failing ? response(new Uint8Array(0), 500) : response(readFileSync(repoFile(url)));
};
after(() => { globalThis.fetch = realFetch; });

beforeEach(() => {
  forget();                   // every test starts with nothing downloaded
  requests.length = 0;
  failing = null;
});

// A small Dataset that keeps every promise: 4 cells, 2 numbers each, two
// label columns, cell names, and a 4 x 3 count matrix:
//     cell 0:  1 . 3
//     cell 1:  . . .
//     cell 2:  . 2 .
//     cell 3:  5 1 2
function tiny() {
  return {
    id: 'tiny', name: 'Tiny', source: 'upload', n: 4, d: 2,
    pca: Float32Array.from([0, 0, 1, 0, 0, 1, 1, 1]),
    labelColumns: [
      { name: 'kind', codes: Int32Array.from([0, 1, 1, 0]), categories: ['a', 'b'], colors: ['#ff0000', '#0000ff'] },
      { name: 'batch', codes: Int32Array.from([0, 0, 0, 1]), categories: ['x', 'y'], colors: ['#00ff00', '#808080'] },
    ],
    activeLabel: 0,
    cellIds: ['c1', 'c2', 'c3', 'c4'],
    counts: {
      nRows: 4, nCols: 3, nnz: 6,
      indptr: Uint32Array.from([0, 2, 2, 3, 6]),
      indices: Uint16Array.from([0, 2, 1, 0, 1, 2]),
      data: Uint32Array.from([1, 3, 2, 5, 1, 2]),
    },
    genes: { genes: ['g1', 'g2', 'g3'], librarySize: [10, 5, 7, 20], hvgRank: [0, 1, 2] },
    notes: ['Made by hand for the tests.'],
    loadCounts: null,
  };
}


/**********************************************
 *               checkDataset                 *
 **********************************************/

test('checkDataset accepts a dataset that keeps every promise, and returns it', () => {
  const ds = tiny();
  assert.equal(checkDataset(ds), ds);
  // Without counts, without cell names and without labels is fine too.
  const bare = { ...tiny(), counts: null, genes: null, cellIds: null, labelColumns: [], activeLabel: -1 };
  assert.equal(checkDataset(bare), bare);
});

test('checkDataset rejects each broken invariant, naming the field', () => {
  // [what is broken, how to break it, what the message must mention]
  const cases = [
    ['no id', (ds) => { ds.id = ''; }, /id must be/],
    ['no name', (ds) => { ds.name = 42; }, /name must be/],
    ['unknown source', (ds) => { ds.source = 'cloud'; }, /source must be 'builtin' or 'upload'/],
    ['n = 0', (ds) => { ds.n = 0; }, /n and d must be positive/],
    ['d not whole', (ds) => { ds.d = 2.5; }, /n and d must be positive/],
    ['pca not a Float32Array', (ds) => { ds.pca = Array.from(ds.pca); }, /pca must be a Float32Array/],
    ['pca of the wrong length', (ds) => { ds.pca = new Float32Array(7); }, /pca holds 7 numbers, but n x d = 4 x 2 = 8/],
    ['NaN in pca', (ds) => { ds.pca[5] = NaN; }, /not a finite number \(cell 2, column 1\)/],
    ['labelColumns not a list', (ds) => { ds.labelColumns = null; }, /labelColumns must be a list/],
    ['a label column without a name', (ds) => { ds.labelColumns[1].name = ''; }, /label column 1: name/],
    ['codes not an Int32Array', (ds) => { ds.labelColumns[0].codes = [0, 1, 1, 0]; }, /"kind"\): codes must be an Int32Array/],
    ['codes of the wrong length', (ds) => { ds.labelColumns[0].codes = new Int32Array(3); }, /one entry per cell \(4\)/],
    ['no categories', (ds) => { ds.labelColumns[0].categories = []; }, /categories must be a non-empty list/],
    ['colors and categories differ in length', (ds) => { ds.labelColumns[0].colors = ['#ff0000']; }, /colors must have one entry per category \(2\)/],
    ['a color that is not #rrggbb', (ds) => { ds.labelColumns[0].colors[1] = 'blue'; }, /#rrggbb/],
    ['a code past the last category', (ds) => { ds.labelColumns[0].codes[2] = 2; }, /cell 2 has code 2, but the categories are numbered 0 to 1/],
    ['a negative code', (ds) => { ds.labelColumns[1].codes[0] = -1; }, /"batch"\): cell 0 has code -1/],
    ['activeLabel past the last column', (ds) => { ds.activeLabel = 2; }, /activeLabel must be -1/],
    ['activeLabel below -1', (ds) => { ds.activeLabel = -2; }, /activeLabel must be -1/],
    ['cellIds of the wrong length', (ds) => { ds.cellIds = ['c1']; }, /cellIds must be null or a list with one entry per cell/],
    ['a cell id that is not text', (ds) => { ds.cellIds[1] = 7; }, /every cell id must be a string/],
    ['counts without genes', (ds) => { ds.genes = null; }, /counts and genes must both be present or both be null/],
    ['genes without counts', (ds) => { ds.counts = null; }, /counts and genes must both be present or both be null/],
    ['counts with the wrong number of rows', (ds) => { ds.counts.nRows = 3; }, /counts has 3 rows, but the dataset has 4 cells/],
    ['indptr of the wrong length', (ds) => { ds.counts.indptr = Uint32Array.from([0, 2, 2, 6]); }, /indptr must be a typed array of 5 entries/],
    ['indptr that does not end at nnz', (ds) => { ds.counts.indptr[4] = 5; }, /indptr must start at 0 and end at nnz \(6\)/],
    ['indptr that goes down', (ds) => { ds.counts.indptr[2] = 3; ds.counts.indptr[3] = 2; }, /indptr goes down at row 2/],
    ['indices of the wrong length', (ds) => { ds.counts.indices = new Uint16Array(5); }, /indices must be a typed array of nnz = 6/],
    ['data of the wrong length', (ds) => { ds.counts.data = new Uint32Array(7); }, /data must be a typed array of nnz = 6/],
    ['a column index past nCols', (ds) => { ds.counts.indices[2] = 3; }, /row 2 names column 3, but there are only 3 columns/],
    ['columns out of order within a row', (ds) => { ds.counts.indices[3] = 1; ds.counts.indices[4] = 0; }, /columns of row 3 are not in strictly rising order/],
    ['a duplicate column within a row', (ds) => { ds.counts.indices[1] = 0; }, /columns of row 0 are not in strictly rising order/],
    ['a stored zero', (ds) => { ds.counts.data[2] = 0; }, /row 2 stores the value 0/],
    ['a gene list of the wrong length', (ds) => { ds.genes.genes = ['g1', 'g2']; }, /one symbol per count column \(3\)/],
    ['a gene without a name', (ds) => { ds.genes.genes[1] = ''; }, /every gene needs a non-empty name/],
    ['library sizes of the wrong length', (ds) => { ds.genes.librarySize = [10, 5, 7]; }, /librarySize must have one entry per cell \(4\)/],
    ['a library size of 0', (ds) => { ds.genes.librarySize[1] = 0; }, /cell 1 has total 0/],
    ['hvgRank of the wrong length', (ds) => { ds.genes.hvgRank = [0, 1]; }, /hvgRank must have one entry per count column/],
    ['hvgRank with a repeated rank', (ds) => { ds.genes.hvgRank = [0, 1, 1]; }, /every rank from 0 to 2 exactly once \(column 2 has 1\)/],
    ['hvgRank with a rank out of range', (ds) => { ds.genes.hvgRank = [0, 1, 3]; }, /every rank from 0 to 2 exactly once/],
    ['notes not a list of strings', (ds) => { ds.notes = ['ok', 3]; }, /notes must be a list of strings/],
    ['loadCounts that is not a function', (ds) => { ds.loadCounts = true; }, /loadCounts must be null or a function/],
  ];
  for (const [what, breakIt, expected] of cases) {
    const ds = tiny();
    breakIt(ds);
    assert.throws(() => checkDataset(ds), expected, what);
  }
  assert.throws(() => checkDataset(null), /expected an object/);
  // The message says which dataset it is about.
  const named = tiny();
  named.n = -1;
  assert.throws(() => checkDataset(named), /^Error: Dataset "Tiny": /);
});

test('hvgRank may be any permutation, and typed arrays are accepted where lists are', () => {
  const ds = tiny();
  ds.genes.hvgRank = Int32Array.from([2, 0, 1]);
  ds.genes.librarySize = Float64Array.from([10, 5, 7, 20]);
  assert.equal(checkDataset(ds), ds);
});


/**********************************************
 *             builtinDataset                 *
 **********************************************/

test("builtinDataset matches today's meta.json and pca50.bin exactly, and downloads only those two", async () => {
  const ds = await builtinDataset();
  assert.deepEqual(requests.sort(), ['data/meta.json', 'data/pca50.bin']);

  const meta = JSON.parse(readFileSync(repoFile('data/meta.json'), 'utf8'));
  assert.equal(ds.id, 'pbmc3k');
  assert.equal(ds.name, 'PBMC3k');
  assert.equal(ds.source, 'builtin');
  assert.equal(ds.n, meta.n);
  assert.equal(ds.d, meta.d);
  assert.equal(ds.pca, await load('pca50'), 'the very array the loader returns: nothing is copied');

  assert.equal(ds.labelColumns.length, 1);
  const [column] = ds.labelColumns;
  assert.equal(column.name, 'Cell types');
  assert.deepEqual(Array.from(column.codes), meta.labels);
  assert.deepEqual(column.categories, meta.labelNames);
  assert.deepEqual(column.colors, meta.colors);
  assert.equal(ds.activeLabel, 0);
  assert.equal(ds.cellIds, null);
  assert.deepEqual(ds.notes, []);

  assert.equal(ds.counts, null, 'the counts are not downloaded until a tab asks');
  assert.equal(ds.genes, null);
  assert.equal(checkDataset(ds), ds);
});

test('the built-in counts arrive on ensureCounts, once, and are what the loaders return', async () => {
  const ds = await builtinDataset();
  assert.equal(hasCounts(ds), true, 'they can be fetched, so a tab that needs counts may open');
  requests.length = 0;

  const [first, second] = await Promise.all([ensureCounts(ds), ensureCounts(ds)]);
  assert.equal(first, ds);
  assert.equal(second, ds);
  assert.deepEqual(requests.sort(), ['data/counts2000.bin', 'data/genes2000.json'], 'two calls, one download of each file');
  assert.equal(ds.counts, await load('counts2000'));
  assert.equal(ds.genes, await load('genes2000'));
  assert.equal(ds.counts.nRows, ds.n);
  assert.equal(checkDataset(ds), ds, 'still a valid Dataset with the counts filled in');

  requests.length = 0;
  await ensureCounts(ds);
  assert.deepEqual(requests, [], 'already there: nothing is downloaded');
});

test('withCounts downloads all four files in one round', async () => {
  const ds = await builtinDataset({ withCounts: true });
  assert.deepEqual(requests.slice().sort(), ['data/counts2000.bin', 'data/genes2000.json', 'data/meta.json', 'data/pca50.bin']);
  assert.notEqual(ds.counts, null);
  assert.equal(ds.genes.genes.length, ds.counts.nCols);
  assert.equal(checkDataset(ds), ds);
});

test('a failed counts download does not spoil the dataset, and the next ensureCounts tries again', async () => {
  failing = 'data/counts2000.bin';
  const ds = await builtinDataset({ withCounts: true });
  assert.equal(ds.counts, null, 'the dataset is returned without counts');
  assert.equal(checkDataset(ds), ds);
  await assert.rejects(ensureCounts(ds), /Could not load data\/counts2000\.bin \(HTTP 500\)/);
  assert.equal(ds.counts, null);

  failing = null;
  await ensureCounts(ds);
  assert.equal(ds.counts.nRows, ds.n, 'the retry succeeded');
});

test('builtinDataset rejects if pca50.bin and meta.json disagree', async () => {
  const meta = JSON.parse(readFileSync(repoFile('data/meta.json'), 'utf8'));
  const loader = async (name) => (name === 'meta' ? meta : new Float32Array(10));
  await assert.rejects(builtinDataset({ load: loader }), /holds 10 numbers, but meta\.json says 2638 x 50/);
});

test('a dataset without counts and without a way to get them has none', async () => {
  const bare = { ...tiny(), counts: null, genes: null };
  assert.equal(hasCounts(bare), false);
  assert.deepEqual(capabilities(bare), { counts: false });
  assert.deepEqual(capabilities(tiny()), { counts: true });
  await assert.rejects(ensureCounts(bare), /has no raw counts/);
  const ds = tiny();
  assert.equal(await ensureCounts(ds), ds, 'counts already in memory: nothing to do');
});

test('ensureCounts refuses counts that do not fit the dataset, and stores nothing', async () => {
  const good = tiny();
  const ds = { ...tiny(), counts: null, genes: null, loadCounts: async () => ({ counts: { ...good.counts, nRows: 3 }, genes: good.genes }) };
  await assert.rejects(ensureCounts(ds), /Dataset "Tiny": counts has 3 rows, but the dataset has 4 cells/);
  assert.equal(ds.counts, null);
  assert.equal(ds.genes, null);
});


/**********************************************
 *                  Labels                    *
 **********************************************/

test('labelColors gives every cell the color of its category in the active column', () => {
  const ds = tiny();
  // kind: a = red, b = blue; cells are a, b, b, a.
  assert.deepEqual(Array.from(labelColors(ds)), [1, 0, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0]);
  // Asking for another column does not change which one is active.
  const batch = labelColors(ds, 1);
  assert.deepEqual(Array.from(batch.subarray(0, 3)), [0, 1, 0]);
  assert.ok(Math.abs(batch[9] - 128 / 255) < 1e-6, 'cell 3 is in batch y: gray #808080');
  assert.equal(ds.activeLabel, 0);
});

test('setActiveLabel recolors and changes nothing else', () => {
  const ds = tiny();
  const pca = ds.pca, counts = ds.counts;
  const rgb = setActiveLabel(ds, 1);
  assert.ok(rgb instanceof Float32Array);
  assert.equal(rgb.length, 3 * ds.n);
  assert.deepEqual(Array.from(rgb), Array.from(labelColors(ds, 1)), 'the buffer for column 1');
  assert.equal(ds.activeLabel, 1);
  assert.equal(activeColumn(ds).name, 'batch');
  assert.equal(ds.pca, pca);
  assert.equal(ds.counts, counts);
  assert.equal(checkDataset(ds), ds);
});

test('with no labels every cell gets the one no-label color', () => {
  const ds = tiny();
  const rgb = setActiveLabel(ds, -1);
  assert.equal(activeColumn(ds), null);
  const expected = [1, 3, 5].map((at) => parseInt(NO_LABEL_COLOR.slice(at, at + 2), 16) / 255);
  for (let i = 0; i < ds.n; i++) {
    for (let channel = 0; channel < 3; channel++) assert.ok(Math.abs(rgb[3 * i + channel] - expected[channel]) < 1e-6);
  }
});

test('setActiveLabel refuses a column that does not exist, and leaves the dataset as it was', () => {
  const ds = tiny();
  for (const bad of [2, -2, 0.5, '1', undefined]) {
    assert.throws(() => setActiveLabel(ds, bad), /has no label column/);
    assert.equal(ds.activeLabel, 0);
  }
  assert.throws(() => labelColors(ds, 5), /has no label column 5/);
});

test('the built-in colors are the ones data/meta.json gives each cell', async () => {
  const ds = await builtinDataset();
  const meta = JSON.parse(readFileSync(repoFile('data/meta.json'), 'utf8'));
  const rgb = labelColors(ds);
  assert.equal(rgb.length, 3 * meta.n);
  // The same arithmetic main.js used before there were Datasets.
  const palette = meta.colors.map((hex) => [1, 3, 5].map((at) => parseInt(hex.slice(at, at + 2), 16) / 255));
  const expected = new Float32Array(3 * meta.n);
  for (let i = 0; i < meta.n; i++) expected.set(palette[meta.labels[i]], 3 * i);
  assert.deepEqual(rgb, expected);
});

test('cellText: the label, the cell name, both, or a number', async () => {
  const ds = tiny();
  assert.equal(cellText(ds, 1), 'c2: b');
  setActiveLabel(ds, -1);
  assert.equal(cellText(ds, 1), 'c2');
  ds.cellIds = null;
  assert.equal(cellText(ds, 1), 'Cell 2');
  setActiveLabel(ds, 0);
  assert.equal(cellText(ds, 3), 'a');

  // The built-in data has no cell names: the tooltip is the cell type alone, as before.
  const builtin = await builtinDataset();
  const meta = JSON.parse(readFileSync(repoFile('data/meta.json'), 'utf8'));
  for (const index of [0, 1, 1000, meta.n - 1]) assert.equal(cellText(builtin, index), meta.labelNames[meta.labels[index]]);
});


/**********************************************
 *       dataMessage and the registry         *
 **********************************************/

test("dataMessage builds each tab's 'data' message exactly as before", async () => {
  const ds = await builtinDataset({ withCounts: true });
  const meta = await load('meta');
  for (const entry of ALGORITHMS) {
    const message = dataMessage(ds, entry.needs);
    // What main.js built before: n and d from meta.json, pca50 as `values`,
    // every other file under its own name.
    const expected = { type: 'data', n: meta.n, d: meta.d };
    for (const name of entry.needs) {
      if (name === 'pca50') expected.values = await load('pca50');
      else expected[name] = await load(name);
    }
    assert.deepEqual(Object.keys(message), Object.keys(expected), `${entry.id}: same properties in the same order`);
    for (const key of Object.keys(expected)) assert.equal(message[key], expected[key], `${entry.id}: ${key} is the loader's own value`);
  }
});

test('dataMessage refuses names it does not know and counts that are not in memory', async () => {
  const ds = await builtinDataset();
  assert.throws(() => dataMessage(ds, ['pca50', 'umap3']), /nothing called "umap3"/);
  assert.throws(() => dataMessage(ds, ['counts2000']), /no raw counts in memory/);
  assert.deepEqual(Object.keys(dataMessage(tiny(), ['pca50'])), ['type', 'n', 'd', 'values']);
});

test('every requirement a tab lists is one a dataset can be asked about', async () => {
  const ds = await builtinDataset();
  const has = capabilities(ds);
  for (const entry of ALGORITHMS) {
    for (const name of entry.requires || []) {
      assert.ok(name in REQUIREMENTS, `entry "${entry.id}" requires "${name}", which REQUIREMENTS does not explain`);
      assert.ok(name in has, `entry "${entry.id}" requires "${name}", which capabilities() does not report`);
    }
    assert.equal(unmetRequirement(entry, has), null, `PBMC3k can run every tab, including ${entry.id}`);
  }
});

test('a dataset without counts disables ZIFA, with the reason, and nothing else', () => {
  const has = capabilities({ ...tiny(), counts: null, genes: null });
  assert.equal(unmetRequirement(findAlgorithm('zifa'), has), 'ZIFA needs raw counts: upload a 10x folder or a counts CSV.');
  for (const id of ['t-sne', 'umap', 'scvis']) assert.equal(unmetRequirement(findAlgorithm(id), has), null);
  assert.deepEqual(findAlgorithm('zifa').requires, ['counts']);
});
