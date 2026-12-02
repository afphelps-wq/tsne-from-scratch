// src/data.js in Node: fetch is replaced by a stand-in that serves the real
// files in data/ from disk (or whatever a test tells it to) and counts how
// often each URL is asked for.

import { test, beforeEach, after } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, existsSync } from 'node:fs';
import { load, forget, parseCsr, checkMeta, checkGenes, DATA_NAMES } from '../src/data.js';

const repoFile = (path) => new URL(`../${path}`, import.meta.url);

// --- the stand-in for fetch --------------------------------------------------

const requests = [];          // every URL asked for, in order
let respond = fromDisk;       // what the next fetch answers with; a test may swap it

// A minimal Response: the three members src/data.js uses.
function response(bytes, status = 200) {
  return {
    ok: status >= 200 && status < 300,
    status,
    arrayBuffer: async () => bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength),
    json: async () => JSON.parse(Buffer.from(bytes).toString('utf8')),
  };
}

// Serve the committed file the URL names (the URLs are relative to index.html,
// which is the repo root).
function fromDisk(url) {
  return response(readFileSync(repoFile(url)));
}

const realFetch = globalThis.fetch;
globalThis.fetch = async (url) => { requests.push(url); return respond(url); };
after(() => { globalThis.fetch = realFetch; });

beforeEach(() => {
  forget();                   // every test starts with an empty cache
  requests.length = 0;
  respond = fromDisk;
});

// --- loaders -----------------------------------------------------------------

test('nothing is downloaded until a loader is asked', () => {
  assert.deepEqual(requests, [], 'importing src/data.js must not fetch anything');
  assert.deepEqual(DATA_NAMES, ['pca50', 'meta', 'counts2000', 'genes2000']);
});

test("load('pca50') returns the numbers of data/pca50.bin, and a second call does not refetch", async () => {
  const first = await load('pca50');
  assert.ok(first instanceof Float32Array);
  assert.equal(first.length, 2638 * 50);
  assert.deepEqual(requests, ['data/pca50.bin']);

  const second = await load('pca50');
  assert.equal(second, first, 'the very same array, not a second copy');
  assert.deepEqual(requests, ['data/pca50.bin'], 'still one request');
});

test('two tabs asking at the same moment share one request', async () => {
  const a = load('meta');
  const b = load('meta');                     // asked before the first has finished
  assert.equal(a, b, 'the same promise');
  const [metaA, metaB] = await Promise.all([a, b]);
  assert.equal(metaA, metaB);
  assert.deepEqual(requests, ['data/meta.json']);
  assert.equal(metaA.n, 2638);
  assert.equal(metaA.labels.length, 2638);
});

test('each name has its own file and its own cache entry', async () => {
  const meta = await load('meta');
  const values = await load('pca50');
  assert.deepEqual(requests, ['data/meta.json', 'data/pca50.bin']);
  assert.equal(values.length, meta.n * meta.d);
  await load('meta');
  await load('pca50');
  assert.equal(requests.length, 2);
});

test('a failed download is reported, is not cached, and can be retried', async () => {
  respond = () => response(new Uint8Array(0), 404);
  await assert.rejects(load('pca50'), /Could not load data\/pca50\.bin \(HTTP 404\)\./);

  respond = fromDisk;                         // the server is back
  const values = await load('pca50');
  assert.equal(values.length, 2638 * 50);
  assert.deepEqual(requests, ['data/pca50.bin', 'data/pca50.bin'], 'the second call tried again');
});

test('a file that breaks the data contract is rejected with a readable message', async () => {
  respond = () => response(Buffer.from(JSON.stringify({ n: 2, d: 1, labels: [0], labelNames: ['a'], colors: ['#000000'] })));
  await assert.rejects(load('meta'), /meta\.json: expected 2 labels\./);
});

test('an unknown name is an error, not a request', async () => {
  await assert.rejects(load('banana'), /Unknown data set "banana"\./);
  assert.deepEqual(requests, []);
});

test('forget(name) drops one entry, so the next load downloads it again', async () => {
  await load('meta');
  await load('pca50');
  forget('meta');
  await load('meta');
  await load('pca50');
  assert.deepEqual(requests, ['data/meta.json', 'data/pca50.bin', 'data/meta.json']);
});

// --- the CSR parser ----------------------------------------------------------

// Build a CSR1 file in memory from a small dense matrix (rows of counts), the
// same way prep/prepare_counts.py does: header, indptr, indices, data.
function csrFile(rows, nCols = rows[0].length) {
  const indptr = [0], indices = [], data = [];
  for (const row of rows) {
    row.forEach((count, column) => { if (count !== 0) { indices.push(column); data.push(count); } });
    indptr.push(indices.length);
  }
  const nnz = indices.length;
  const buffer = new ArrayBuffer(16 + 4 * indptr.length + 4 * nnz);
  const view = new DataView(buffer);
  [...'CSR1'].forEach((letter, at) => view.setUint8(at, letter.charCodeAt(0)));
  view.setUint32(4, rows.length, true);
  view.setUint32(8, nCols, true);
  view.setUint32(12, nnz, true);
  let at = 16;
  for (const value of indptr) { view.setUint32(at, value, true); at += 4; }
  for (const value of indices) { view.setUint16(at, value, true); at += 2; }
  for (const value of data) { view.setUint16(at, value, true); at += 2; }
  return buffer;
}

// The dense matrix a parsed CSR stands for.
function toDense({ nRows, nCols, indptr, indices, data }) {
  return Array.from({ length: nRows }, (_, i) => {
    const row = new Array(nCols).fill(0);
    for (let at = indptr[i]; at < indptr[i + 1]; at++) row[indices[at]] = data[at];
    return row;
  });
}

test('parseCsr reads a tiny file back to the matrix it was made from', () => {
  const dense = [
    [0, 5, 0, 1],
    [0, 0, 0, 0],             // an empty row: indptr repeats
    [7, 0, 2, 0],
  ];
  const csr = parseCsr(csrFile(dense));
  assert.equal(csr.nRows, 3);
  assert.equal(csr.nCols, 4);
  assert.equal(csr.nnz, 4);
  assert.ok(csr.indptr instanceof Uint32Array && csr.indices instanceof Uint16Array && csr.data instanceof Uint16Array);
  assert.deepEqual(Array.from(csr.indptr), [0, 2, 2, 4]);
  assert.deepEqual(Array.from(csr.indices), [1, 3, 0, 2]);
  assert.deepEqual(Array.from(csr.data), [5, 1, 7, 2]);
  assert.deepEqual(toDense(csr), dense);
});

test('parseCsr keeps counts up to 65,535, handles an odd nnz and an all-zero matrix', () => {
  assert.deepEqual(toDense(parseCsr(csrFile([[65535, 0], [0, 1], [3, 0]]))), [[65535, 0], [0, 1], [3, 0]]);
  const empty = parseCsr(csrFile([[0, 0, 0], [0, 0, 0]]));
  assert.equal(empty.nnz, 0);
  assert.deepEqual(toDense(empty), [[0, 0, 0], [0, 0, 0]]);
});

test('parseCsr returns views into the buffer, not copies', () => {
  const buffer = csrFile([[0, 5], [7, 0]]);
  const csr = parseCsr(buffer);
  assert.equal(csr.indptr.buffer, buffer);
  assert.equal(csr.indices.buffer, buffer);
  assert.equal(csr.data.buffer, buffer);
});

test('parseCsr refuses a file that is not what its header says', () => {
  const good = csrFile([[0, 5, 0, 1], [7, 0, 2, 0]]);

  assert.throws(() => parseCsr(new ArrayBuffer(8), 'tiny.bin'), /tiny\.bin: too short to hold a header\./);

  const badMagic = good.slice(0);
  new DataView(badMagic).setUint8(3, '2'.charCodeAt(0));
  assert.throws(() => parseCsr(badMagic, 'x.bin'), /x\.bin: expected magic "CSR1", got "CSR2"\./);

  assert.throws(() => parseCsr(good.slice(0, good.byteLength - 2)), /bytes, but its header describes/);

  const badStart = good.slice(0);
  new DataView(badStart).setUint32(16, 1, true);          // indptr[0] must be 0
  assert.throws(() => parseCsr(badStart), /indptr must start at 0 and end at nnz \(4\)\./);

  const decreasing = csrFile([[1, 1], [0, 0], [1, 1]]);  // indptr 0, 2, 2, 4
  new DataView(decreasing).setUint32(16 + 4, 3, true);    // 0, 3, 2, 4
  assert.throws(() => parseCsr(decreasing), /indptr decreases at row 1\./);
});

test("load('counts2000') and load('genes2000') read the committed files", { skip: !existsSync(repoFile('data/counts2000.bin')) && 'data/counts2000.bin is not on this branch' }, async () => {
  const [counts, genes, meta] = await Promise.all([load('counts2000'), load('genes2000'), load('meta')]);
  assert.equal(counts.nRows, meta.n);
  assert.equal(counts.nCols, 2000);
  assert.equal(counts.indptr[counts.nRows], counts.nnz);
  assert.equal(genes.genes.length, counts.nCols);
  assert.equal(genes.librarySize.length, counts.nRows);
  // Cell 0's counts, summed, cannot be more than its library size.
  let rowSum = 0;
  for (let at = counts.indptr[0]; at < counts.indptr[1]; at++) rowSum += counts.data[at];
  assert.ok(rowSum > 0 && rowSum <= genes.librarySize[0]);
});

// --- the JSON checks ---------------------------------------------------------

test('checkMeta passes the committed meta.json and names what is wrong with a broken one', () => {
  const meta = JSON.parse(readFileSync(repoFile('data/meta.json'), 'utf8'));
  assert.equal(checkMeta(meta), meta);

  assert.throws(() => checkMeta({ ...meta, n: 0 }), /n and d must be positive integers/);
  assert.throws(() => checkMeta({ ...meta, labels: meta.labels.slice(1) }), /expected 2638 labels/);
  assert.throws(() => checkMeta({ ...meta, colors: meta.colors.slice(1) }), /same length/);
  assert.throws(() => checkMeta({ ...meta, labels: meta.labels.map(() => 99) }), /code into labelNames/);
  assert.throws(() => checkMeta({ ...meta, colors: meta.colors.map(() => 'red') }), /#rrggbb/);
});

test('checkGenes names what is wrong with a broken genes file', () => {
  const genes = { genes: ['A', 'B'], librarySize: [10, 20, 30], hvgRank: [0, 1] };
  assert.equal(checkGenes(genes), genes);
  assert.throws(() => checkGenes({ ...genes, genes: ['A', ''] }), /list of gene symbols/);
  assert.throws(() => checkGenes({ ...genes, librarySize: [10, 0, 30] }), /positive integers/);
  assert.throws(() => checkGenes({ ...genes, hvgRank: [0] }), /one entry per gene/);
});
