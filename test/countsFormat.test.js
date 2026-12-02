// Checks data/counts2000.bin and data/genes2000.json against the data contract
// in data/README.md. The loader below is the README's browser snippet, with
// fs.readFileSync standing in for fetch: if this test passes, the snippet
// reads the committed file correctly.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const dataFile = (name) => new URL(`../data/${name}`, import.meta.url);

// readCsr(buffer)
// What it is for: turns the bytes of counts2000.bin into four things a program
//   can index: the shape, and the three arrays of a CSR ("compressed sparse
//   row") matrix. Only the nonzero counts are stored. Row i (one cell) owns
//   the entries from indptr[i] up to, not including, indptr[i + 1]; for each
//   of them, indices[] says which gene and data[] says how many molecules.
// Input:  buffer = ArrayBuffer holding the whole file.
// Output: { nRows, nCols, nnz, indptr: Uint32Array(nRows + 1),
//           indices: Uint16Array(nnz), data: Uint16Array(nnz) }
//         The three arrays are views into `buffer`: nothing is copied.
// Cost:   O(1) time and memory (it only reads the 16-byte header).
function readCsr(buffer) {
  const header = new DataView(buffer, 0, 16);
  const magic = String.fromCharCode(header.getUint8(0), header.getUint8(1), header.getUint8(2), header.getUint8(3));
  if (magic !== 'CSR1') throw new Error(`counts2000.bin: expected magic "CSR1", got "${magic}"`);
  const nRows = header.getUint32(4, true);     // true = little-endian
  const nCols = header.getUint32(8, true);
  const nnz = header.getUint32(12, true);

  const indptrAt = 16;                         // right after the header
  const indicesAt = indptrAt + 4 * (nRows + 1);
  const dataAt = indicesAt + 2 * nnz;
  if (buffer.byteLength !== dataAt + 2 * nnz) {
    throw new Error(`counts2000.bin: ${buffer.byteLength} bytes, but the header describes ${dataAt + 2 * nnz}`);
  }
  // A typed-array view must start at a multiple of its element size. These
  // always do (16 + 4 x anything is a multiple of 4, and adding 2 x nnz keeps
  // it even), but check, so a format change fails here and not as a RangeError.
  if (indptrAt % 4 !== 0 || indicesAt % 2 !== 0 || dataAt % 2 !== 0) {
    throw new Error('counts2000.bin: a section does not start on an aligned offset');
  }
  return {
    nRows, nCols, nnz,
    indptr: new Uint32Array(buffer, indptrAt, nRows + 1),
    indices: new Uint16Array(buffer, indicesAt, nnz),
    data: new Uint16Array(buffer, dataAt, nnz),
  };
}

// Node's readFileSync returns a Buffer that may sit anywhere inside a larger
// pooled ArrayBuffer; slice out exactly the file's bytes, as fetch would give.
function fileBuffer(name) {
  const file = readFileSync(dataFile(name));
  return file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength);
}

const csr = readCsr(fileBuffer('counts2000.bin'));
const genes = JSON.parse(readFileSync(dataFile('genes2000.json'), 'utf8'));
const meta = JSON.parse(readFileSync(dataFile('meta.json'), 'utf8'));

test('header: 2,638 cells x 2,000 genes, and the file is exactly as long as it says', () => {
  assert.equal(csr.nRows, 2638);
  assert.equal(csr.nRows, meta.n, 'same number of rows as pca50.bin / meta.json');
  assert.equal(csr.nCols, 2000);
  assert.ok(csr.nnz > 0 && csr.nnz <= csr.nRows * csr.nCols);
  assert.equal(csr.indptr.length, csr.nRows + 1);
  assert.equal(csr.indices.length, csr.nnz);
  assert.equal(csr.data.length, csr.nnz);
});

test('indptr starts at 0, never decreases and ends at nnz', () => {
  assert.equal(csr.indptr[0], 0);
  for (let i = 0; i < csr.nRows; i++) {
    assert.ok(csr.indptr[i + 1] >= csr.indptr[i], `indptr decreases at row ${i}`);
  }
  assert.equal(csr.indptr[csr.nRows], csr.nnz);
});

test('every entry names a real gene column, ascending within its row, with a count of at least 1', () => {
  for (let i = 0; i < csr.nRows; i++) {
    for (let at = csr.indptr[i]; at < csr.indptr[i + 1]; at++) {
      assert.ok(csr.indices[at] < csr.nCols, `row ${i}: column ${csr.indices[at]} is out of range`);
      assert.ok(at === csr.indptr[i] || csr.indices[at] > csr.indices[at - 1], `row ${i}: columns not ascending`);
      assert.ok(csr.data[at] >= 1, `row ${i}: a stored count of 0`);
    }
  }
});

test('genes2000.json describes the same matrix', () => {
  assert.equal(genes.genes.length, csr.nCols);
  assert.equal(new Set(genes.genes).size, csr.nCols, 'gene symbols are unique');
  assert.ok(genes.genes.every((symbol) => typeof symbol === 'string' && symbol.length > 0));
  assert.equal(genes.librarySize.length, csr.nRows);
  assert.ok(genes.librarySize.every((total) => Number.isInteger(total) && total > 0));
  // Columns are sorted most variable first, so the rank of column j is j.
  assert.deepEqual(genes.hvgRank, Array.from({ length: csr.nCols }, (_, j) => j));
});

test('no cell has more counts in these 2,000 genes than in all genes (librarySize)', () => {
  let total = 0;
  for (let i = 0; i < csr.nRows; i++) {
    let rowSum = 0;
    for (let at = csr.indptr[i]; at < csr.indptr[i + 1]; at++) rowSum += csr.data[at];
    assert.ok(rowSum > 0, `row ${i} has no counts at all`);
    assert.ok(rowSum <= genes.librarySize[i], `row ${i}: ${rowSum} counts here, library size ${genes.librarySize[i]}`);
    total += rowSum;
  }
  assert.ok(total > csr.nnz, 'some counts are above 1');
});
