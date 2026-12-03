// src/parsers/csv.js and metadata.js: sniffing a table, parsing it by a plan,
// and joining a metadata table to cells by barcode. The fixtures are
// test/fixtures/tiny_counts.csv, tiny_numeric.csv and tiny_10x/metadata.csv
// (prep/make_upload_fixtures.py); the malformed tables are made here.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { gunzipSync, gzipSync } from 'node:zlib';
import { mulberry32 } from '../src/tsne.js';
import { looksLikeCounts } from '../src/preprocess.js';
import { ParseError, MAX_CELLS } from '../src/parsers/bytes.js';
import { sniff, defaultPlan, parseCsv, parseNumber, readTable, DELIMITERS, SPARSE_DENSITY } from '../src/parsers/csv.js';
import { joinMetadata, describeJoin, barcodeKey, NO_METADATA, MISSING_VALUE, MAX_INTEGER_CATEGORIES } from '../src/parsers/metadata.js';

const fixturePath = (path) => new URL(`./fixtures/${path}`, import.meta.url);
const fixtureText = (path) => readFileSync(fixturePath(path), 'utf8');
const fixture = (path, name = path.split('/').pop()) => new File([readFileSync(fixturePath(path))], name);
const reference = JSON.parse(fixtureText('reference.json'));
const csv = (text, name = 'table.csv') => new File([text], name);

// Every ParseError must name the file, say what is wrong and say what to do.
async function rejectsWith(promise, { file, line = undefined, problem, fix = /./ }) {
  await assert.rejects(promise, (error) => {
    assert.ok(error instanceof ParseError, `expected a ParseError, got ${error}`);
    assert.ok(error.message.startsWith(file), `the message must start with the file name "${file}": ${error.message}`);
    if (line !== undefined) assert.equal(error.line, line, `line number in: ${error.message}`);
    if (line) assert.ok(error.message.includes(`line ${line}`), error.message);
    assert.match(error.problem, problem);
    assert.match(error.fix, fix);
    assert.ok(error.fix.length > 10, 'the fix is a sentence');
    return true;
  });
}

// A plan for a small hand-made table: sniff it and take what it suggests.
async function parsed(file, changes = {}, options = {}) {
  const sniffed = await sniff(file);
  return parseCsv(file, { ...sniffed.plan, ...changes }, options);
}

// The dense table of a parseCsv result, as a list of rows.
function tableOf({ n, d, values, counts }) {
  const table = Array.from({ length: n }, () => new Array(d).fill(0));
  if (values) for (let i = 0; i < n; i++) for (let j = 0; j < d; j++) table[i][j] = values[i * d + j];
  else for (let i = 0; i < n; i++) for (let at = counts.indptr[i]; at < counts.indptr[i + 1]; at++) table[i][counts.indices[at]] = counts.data[at];
  return table;
}


/**********************************************
 *               parseNumber                  *
 **********************************************/

test('parseNumber reads signs, decimals and exponents, and returns NaN for anything else', () => {
  const read = (text) => { const bytes = new TextEncoder().encode(text); return parseNumber(bytes, 0, bytes.length); };
  for (const [text, value] of [['0', 0], ['7', 7], ['-12', -12], ['+3', 3], ['3.25', 3.25], ['-0.5', -0.5], ['.5', 0.5], ['5.', 5], ['1e3', 1000], ['-2.5E-2', -0.025], ['123456789012', 123456789012]]) {
    assert.ok(Math.abs(read(text) - value) <= 1e-12 * Math.max(1, Math.abs(value)), `"${text}" -> ${read(text)}`);
  }
  for (const text of ['', '-', 'abc', '1,5', '1 2', 'NaN', 'NA', 'Infinity', '0x10', '1e', '--1', '1.2.3']) assert.ok(Number.isNaN(read(text)), `"${text}" is not a number`);
  // Only the range asked for is read.
  const bytes = new TextEncoder().encode('xx42yy');
  assert.equal(parseNumber(bytes, 2, 4), 42);
});


/**********************************************
 *                   sniff                    *
 **********************************************/

test('sniff on the counts fixture: comma, header, 500 whole-number columns, an id and a label', async () => {
  const file = fixture('tiny_counts.csv');
  const sniffed = await sniff(file);
  assert.equal(sniffed.name, 'tiny_counts.csv');
  assert.equal(sniffed.size, file.size);
  assert.equal(sniffed.delimiter, ',');
  assert.equal(sniffed.hasHeader, true);
  assert.equal(sniffed.nColumns, 502);
  assert.equal(sniffed.header[0], 'barcode');
  assert.equal(sniffed.header[501], 'cell_type');
  assert.equal(sniffed.rows.length, 10, 'a preview of ten rows');
  assert.equal(sniffed.rows[0].length, 502);
  assert.match(sniffed.rows[0][0], /^[ACGT]+-1$/);
  assert.equal(sniffed.complete, false, 'the file is larger than the sample');
  assert.ok(Math.abs(sniffed.estimatedRows - 300) <= 30, `estimated ${sniffed.estimatedRows} rows; the file has 300`);

  assert.equal(sniffed.columns[0].type, 'text');
  assert.equal(sniffed.columns[0].distinct, sniffed.sampledRows, 'every barcode is different');
  assert.ok(sniffed.columns.slice(1, 501).every((column) => column.type === 'integer'));
  assert.equal(sniffed.columns[501].type, 'text');
  assert.ok(sniffed.columns[501].distinct <= 8);
  assert.ok(sniffed.columns[501].examples.length > 0);

  assert.equal(sniffed.orientation, 'cellsAsRows');
  assert.deepEqual(sniffed.plan, {
    delimiter: ',', hasHeader: true, orientation: 'cellsAsRows', idColumn: 0,
    featureColumns: Array.from({ length: 500 }, (_, c) => c + 1), labelColumns: [501], missing: 'reject',
  });
});

test('sniff on the numeric fixture: 20 decimal columns, an id and a label', async () => {
  const sniffed = await sniff(fixture('tiny_numeric.csv'));
  assert.equal(sniffed.nColumns, 22);
  assert.deepEqual(sniffed.header.slice(0, 3), ['cell', 'PC1', 'PC2']);
  assert.ok(sniffed.columns.slice(1, 21).every((column) => column.type === 'numeric'));
  assert.equal(sniffed.plan.idColumn, 0);
  assert.deepEqual(sniffed.plan.featureColumns, Array.from({ length: 20 }, (_, c) => c + 1));
  assert.deepEqual(sniffed.plan.labelColumns, [21]);
});

test('sniff finds tabs and semicolons, and is not fooled by delimiters inside quotes', async () => {
  const tsv = await sniff(csv('name\tx\ty\na\t1\t2\nb\t3\t4\n', 't.tsv'));
  assert.equal(tsv.delimiter, '\t');
  assert.equal(tsv.nColumns, 3);
  const semicolon = await sniff(csv('name;x;y\na;1,5;2\nb;3,5;4\n'));
  assert.equal(semicolon.delimiter, ';', 'a decimal comma does not make it a comma file');
  // Three commas inside quotes on every line, one real tab.
  const quoted = await sniff(csv('note\tvalue\n"a, b, c, d"\t1\n"e, f, g, h"\t2\n'));
  assert.equal(quoted.delimiter, '\t');
  assert.equal(quoted.quoted, true);
  assert.deepEqual(quoted.rows[0], ['a, b, c, d', '1']);
  assert.deepEqual(DELIMITERS.map((entry) => entry.value), [',', '\t', ';']);
});

test('sniff: a first line of numbers is data, not a header', async () => {
  const sniffed = await sniff(csv('1,2,3\n4,5,6\n7,8,9\n'));
  assert.equal(sniffed.hasHeader, false);
  assert.deepEqual(sniffed.header, ['Column 1', 'Column 2', 'Column 3']);
  assert.equal(sniffed.rows.length, 3);
  assert.equal(sniffed.estimatedRows, 3);
  assert.equal(sniffed.complete, true);
  assert.equal(sniffed.plan.idColumn, null);
  assert.deepEqual(sniffed.plan.featureColumns, [0, 1, 2]);
});

test('sniff types columns: whole numbers, decimals, text, empty, and the missing-value tokens', async () => {
  const sniffed = await sniff(csv('id,count,score,kind,blank,cluster\nc1,3,0.5,a,,0\nc2,NA,1.5,b,NA,1\nc3,7,nan,a,null,0\nc4,0,2,,,1\n'));
  const byName = Object.fromEntries(sniffed.columns.map((column) => [column.name, column]));
  assert.equal(byName.id.type, 'text');
  assert.equal(byName.count.type, 'integer');
  assert.equal(byName.count.missing, 1);
  assert.equal(byName.score.type, 'numeric');
  assert.equal(byName.score.missing, 1);
  assert.equal(byName.kind.type, 'text');
  assert.equal(byName.kind.distinct, 2);
  assert.deepEqual(byName.kind.examples, ['a', 'b']);
  assert.equal(byName.blank.type, 'empty');
  assert.equal(byName.blank.missing, 4);
  // Roles: the all-different text column is the id; "cluster" is a whole-number
  // column with few values and a telling name, so it is a label; the empty
  // column is left out.
  assert.equal(sniffed.plan.idColumn, 0);
  assert.deepEqual(sniffed.plan.featureColumns, [1, 2]);
  assert.deepEqual(sniffed.plan.labelColumns, [3, 5]);
});

test('sniff suggests cells-as-columns when the header holds barcodes', async () => {
  const sniffed = await sniff(csv('gene,AAACATACAACCAC-1,AAACATTGAGCTAC-1,AAACGCACTGGTAC-1\nCD3E,0,2,1\nMS4A1,5,0,0\n'));
  assert.equal(sniffed.orientation, 'cellsAsColumns');
  assert.deepEqual(sniffed.plan, { delimiter: ',', hasHeader: true, orientation: 'cellsAsColumns', idColumn: 0, featureColumns: [1, 2, 3], labelColumns: [], missing: 'reject' });
  // The same shape with ordinary column names stays cells-as-rows.
  assert.equal((await sniff(csv('gene,s1,s2,s3\nCD3E,0,2,1\nMS4A1,5,0,0\n'))).orientation, 'cellsAsRows');
});

test('sniff handles a byte order mark, Windows line ends, a gzipped table and very long lines', async () => {
  const bom = await sniff(new File([new Uint8Array([0xef, 0xbb, 0xbf]), 'id,x\r\na,1\r\nb,2\r\n'], 'excel.csv'));
  assert.deepEqual(bom.header, ['id', 'x'], 'no stray characters in the first column name');
  assert.deepEqual(bom.rows, [['a', '1'], ['b', '2']]);

  const gz = await sniff(new File([gzipSync(fixtureText('tiny_numeric.csv'))], 'tiny_numeric.csv.gz'));
  assert.equal(gz.nColumns, 22);
  assert.equal(gz.estimatedRows, 300, 'small enough to be read whole, so the count is exact');

  // 3,000 columns: one line is longer than the first 64 KB sample.
  const wide = `id,${Array.from({ length: 3000 }, (_, c) => `gene_number_${c}_with_a_long_name`).join(',')}\n${Array.from({ length: 8 }, (_, r) => `cell${r},${new Array(3000).fill(r).join(',')}`).join('\n')}\n`;
  const sniffedWide = await sniff(csv(wide));
  assert.equal(sniffedWide.nColumns, 3001);
  assert.equal(sniffedWide.hasHeader, true);
  assert.equal(sniffedWide.plan.featureColumns.length, 3000);
});

test('sniff takes the delimiter and the header from the visitor when they are given', async () => {
  // Guessed as comma (three fields on every line); the visitor says semicolon.
  const file = csv('a;b,c,d\n1;2,3,4\n5;6,7,8\n');
  assert.equal((await sniff(file)).delimiter, ',');
  const forced = await sniff(file, { delimiter: ';' });
  assert.equal(forced.delimiter, ';');
  assert.equal(forced.nColumns, 2);
  assert.deepEqual(forced.header, ['a', 'b,c,d']);
  // A delimiter that is not in the file at all gives one column, not an error.
  assert.equal((await sniff(file, { delimiter: '\t' })).nColumns, 1);

  // A first line of text that is really data (a table with no numbers and no column names).
  const noHeader = csv('alpha,x\nbeta,y\ngamma,x\n');
  assert.equal((await sniff(noHeader)).hasHeader, true, 'the guess: a first line without numbers is a header');
  const told = await sniff(noHeader, { hasHeader: false });
  assert.equal(told.hasHeader, false);
  assert.deepEqual(told.header, ['Column 1', 'Column 2']);
  assert.equal(told.rows.length, 3);
  assert.equal(told.columns[1].distinct, 2);
  // And a first line of numbers that is really a header.
  assert.deepEqual((await sniff(csv('1,2\n3,4\n5,6\n'), { hasHeader: true })).header, ['1', '2']);
});

test('sniff refuses an empty file', async () => {
  await rejectsWith(sniff(csv('', 'nothing.csv')), { file: 'nothing.csv', line: null, problem: /is empty/, fix: /CSV or TSV/ });
  await rejectsWith(sniff(csv('\n\n', 'blank.csv')), { file: 'blank.csv', problem: /is empty/ });
});

test('defaultPlan: whole-number columns of a count matrix are never labels, whatever their names', () => {
  const columns = [
    { index: 0, name: 'barcode', type: 'text', distinct: 10, missing: 0 },
    ...Array.from({ length: 200 }, (_, c) => ({ index: c + 1, name: c === 0 ? 'SAMPLE_TYPE_GENE' : `g${c}`, type: 'integer', distinct: 3, missing: 0 })),
  ];
  const plan = defaultPlan({ delimiter: ',', hasHeader: true, orientation: 'cellsAsRows', columns, sampledRows: 10 });
  assert.equal(plan.idColumn, 0);
  assert.equal(plan.featureColumns.length, 200);
  assert.deepEqual(plan.labelColumns, []);
});


/**********************************************
 *                 parseCsv                   *
 **********************************************/

test('parseCsv reads the counts fixture: every number, the barcodes and the cell types', async () => {
  const file = fixture('tiny_counts.csv');
  const result = await parsed(file);
  assert.equal(result.n, 300);
  assert.equal(result.d, 500);
  assert.equal(result.integerCounts, true);
  assert.deepEqual(result.inFile, { cells: 300, lines: 300 });
  assert.equal(result.droppedLines, 0);
  assert.equal(result.keptCells, null);

  // The same file, read the slow and obvious way.
  const lines = fixtureText('tiny_counts.csv').trim().split('\n').map((line) => line.split(','));
  assert.deepEqual(result.featureNames, lines[0].slice(1, 501));
  assert.deepEqual(result.ids, lines.slice(1).map((line) => line[0]));
  assert.deepEqual(tableOf(result), lines.slice(1).map((line) => line.slice(1, 501).map(Number)));

  assert.equal(result.labels.length, 1);
  const [label] = result.labels;
  assert.equal(label.name, 'cell_type');
  assert.ok(label.codes instanceof Int32Array);
  assert.deepEqual(Array.from(label.codes, (code) => label.categories[code]), lines.slice(1).map((line) => line[501]));

  // Dense or sparse is decided by how full the table is; either way it is counts.
  const filled = lines.slice(1).reduce((sum, line) => sum + line.slice(1, 501).filter((value) => value !== '0').length, 0) / (300 * 500);
  assert.equal(result.counts !== null, filled < SPARSE_DENSITY, `the table is ${(100 * filled).toFixed(0)}% filled`);
  assert.equal(result.values === null, result.counts !== null, 'exactly one of values and counts is set');
  assert.equal(result.values ? looksLikeCounts(result.values, result.d) : looksLikeCounts(result.counts), true);
});

test('parseCsv reads the numeric fixture as a dense table of decimals', async () => {
  const result = await parsed(fixture('tiny_numeric.csv'));
  assert.equal(result.n, 300);
  assert.equal(result.d, 20);
  assert.equal(result.counts, null);
  assert.ok(result.values instanceof Float32Array);
  assert.equal(result.integerCounts, false);
  assert.deepEqual(result.featureNames, Array.from({ length: 20 }, (_, k) => `PC${k + 1}`));
  const lines = fixtureText('tiny_numeric.csv').trim().split('\n').map((line) => line.split(','));
  lines.slice(1).forEach((line, i) => {
    for (let j = 0; j < 20; j++) assert.ok(Math.abs(result.values[i * 20 + j] - Number(line[j + 1])) < 1e-5, `cell ${i}, PC${j + 1}`);
  });
  assert.equal(result.labels[0].name, 'cell_type');
  assert.equal(result.ids[0], lines[1][0]);
});

test('a sparse count table comes back as CSR, in either orientation, and transposing changes nothing', async () => {
  // 60 cells x 250 genes, about 5% filled, seeded.
  const rng = mulberry32(31);
  const nCells = 60, nGenes = 250;
  const table = Array.from({ length: nCells }, () => Array.from({ length: nGenes }, () => (rng() < 0.05 ? 1 + Math.floor(rng() * 40) : 0)));
  const cells = Array.from({ length: nCells }, (_, i) => `AAACATACAACC${'ACGT'[i % 4]}${'ACGT'[Math.floor(i / 4) % 4]}${'ACGT'[Math.floor(i / 16) % 4]}-1`);
  const genes = Array.from({ length: nGenes }, (_, j) => `GENE${j}`);

  const asRows = csv([`barcode,${genes.join(',')}`, ...table.map((row, i) => `${cells[i]},${row.join(',')}`)].join('\n') + '\n', 'rows.csv');
  const byRows = await parsed(asRows);
  assert.equal(byRows.values, null);
  assert.ok(byRows.counts.data instanceof Uint32Array);
  assert.equal(byRows.counts.nRows, nCells);
  assert.equal(byRows.counts.nCols, nGenes);
  assert.deepEqual(tableOf(byRows), table);
  assert.deepEqual(byRows.ids, cells);
  assert.deepEqual(byRows.featureNames, genes);
  for (let i = 0; i < nCells; i++) {
    for (let at = byRows.counts.indptr[i] + 1; at < byRows.counts.indptr[i + 1]; at++) assert.ok(byRows.counts.indices[at] > byRows.counts.indices[at - 1]);
  }

  // The same matrix with a line per gene and a column per cell.
  const asColumns = csv([`gene,${cells.join(',')}`, ...genes.map((gene, j) => `${gene},${table.map((row) => row[j]).join(',')}`)].join('\n') + '\n', 'columns.csv');
  const sniffed = await sniff(asColumns);
  assert.equal(sniffed.orientation, 'cellsAsColumns', 'the barcodes in the header give it away');
  const byColumns = await parseCsv(asColumns, sniffed.plan);
  assert.equal(byColumns.n, nCells);
  assert.equal(byColumns.d, nGenes);
  assert.deepEqual(tableOf(byColumns), table, 'transposed while streaming');
  assert.deepEqual(byColumns.ids, cells, 'the header holds the cell names');
  assert.deepEqual(byColumns.featureNames, genes, 'the first column holds the gene names');
  assert.deepEqual(byColumns.labels, []);
  assert.deepEqual(Array.from(byColumns.counts.indptr), Array.from(byRows.counts.indptr));
  assert.deepEqual(Array.from(byColumns.counts.indices), Array.from(byRows.counts.indices));
  assert.deepEqual(Array.from(byColumns.counts.data), Array.from(byRows.counts.data));
});

test('a transposed table of decimals is dense, cells as rows', async () => {
  const file = csv('feature,c1,c2,c3\nPC1,0.5,-1.5,2\nPC2,10,20,30.25\n');
  const sniffed = await sniff(file);
  const result = await parseCsv(file, { ...sniffed.plan, orientation: 'cellsAsColumns', idColumn: 0, featureColumns: [1, 2, 3], labelColumns: [] });
  assert.equal(result.n, 3);
  assert.equal(result.d, 2);
  assert.deepEqual(tableOf(result), [[0.5, 10], [-1.5, 20], [2, 30.25]]);
  assert.deepEqual(result.ids, ['c1', 'c2', 'c3']);
  assert.deepEqual(result.featureNames, ['PC1', 'PC2']);
});

test('chooseCells sees the number of cells and their labels, and only the chosen cells are parsed', async () => {
  const file = fixture('tiny_counts.csv');
  const all = await parsed(file);
  const keep = Int32Array.from([0, 7, 8, 150, 299]);
  let asked = null;
  const some = await parsed(file, {}, { chooseCells: async (info) => { asked = info; return keep; } });
  assert.equal(asked.n, 300);
  assert.equal(asked.labels.length, 1);
  assert.equal(asked.labels[0].name, 'cell_type');
  assert.equal(asked.labels[0].codes.length, 300, 'the labels of every cell, to stratify by');
  assert.equal(some.n, 5);
  assert.deepEqual(some.inFile, { cells: 300, lines: 300 });
  assert.deepEqual(Array.from(some.keptCells), Array.from(keep));
  const full = tableOf(all);
  assert.deepEqual(tableOf(some), Array.from(keep, (cell) => full[cell]));
  assert.deepEqual(some.ids, Array.from(keep, (cell) => all.ids[cell]));
  assert.deepEqual(Array.from(some.labels[0].codes, (code) => some.labels[0].categories[code]), Array.from(keep, (cell) => all.labels[0].categories[all.labels[0].codes[cell]]));

  // In a transposed table the cells are columns: the same choice picks columns.
  const transposed = csv('gene,c1,c2,c3,c4\nA,1,2,3,4\nB,5,6,7,8\n');
  const picked = await parseCsv(transposed, { delimiter: ',', hasHeader: true, orientation: 'cellsAsColumns', idColumn: 0, featureColumns: [1, 2, 3, 4], labelColumns: [], missing: 'reject' },
    { chooseCells: ({ n }) => { assert.equal(n, 4); return Int32Array.from([1, 3]); } });
  assert.deepEqual(tableOf(picked), [[2, 6], [4, 8]]);
  assert.deepEqual(picked.ids, ['c2', 'c4']);
});

test('quoted fields: delimiters, line breaks and doubled quotes inside them are text', async () => {
  const file = csv('id,kind,x\r\nc1,"T cell, CD4+",1\r\nc2,"say ""B"" cell",2\r\n"c,3","two\nlines",3\r\n');
  const result = await parsed(file);
  assert.equal(result.n, 3);
  assert.deepEqual(result.ids, ['c1', 'c2', 'c,3']);
  assert.deepEqual(tableOf(result), [[1], [2], [3]]);
  assert.deepEqual(result.labels[0].categories, ['T cell, CD4+', 'say "B" cell', 'two\nlines']);
});

test('a byte order mark, Windows line ends, blank lines and a missing final line end are all fine', async () => {
  const text = 'id,x,y\r\na,1,2\r\n\r\nb,3,4';
  const result = await parsed(new File([new Uint8Array([0xef, 0xbb, 0xbf]), text], 'excel.csv'));
  assert.deepEqual(result.featureNames, ['x', 'y']);
  assert.deepEqual(result.ids, ['a', 'b']);
  assert.deepEqual(tableOf(result), [[1, 2], [3, 4]]);
  assert.equal(result.inFile.lines, 2);
});

test('a gzipped table and a table without a header', async () => {
  const gz = new File([gzipSync(fixtureText('tiny_numeric.csv'))], 'tiny_numeric.csv.gz');
  const plain = await parsed(fixture('tiny_numeric.csv'));
  const zipped = await parsed(gz);
  assert.deepEqual(zipped.values, plain.values);
  assert.deepEqual(zipped.ids, plain.ids);

  const bare = await parsed(csv('1,2,3\n4,5,6\n'));
  assert.equal(bare.n, 2);
  assert.deepEqual(bare.featureNames, ['Column 1', 'Column 2', 'Column 3']);
  assert.equal(bare.ids, null);
  assert.deepEqual(tableOf(bare), [[1, 2, 3], [4, 5, 6]]);
});

test('a line with the wrong number of fields is reported with its line number', async () => {
  const file = csv('id,x,y\na,1,2\nb,3\nc,5,6\n', 'ragged.csv');
  await rejectsWith(parsed(file), { file: 'ragged.csv', line: 3, problem: /this line has 2 fields, but the first line has 3/, fix: /missing or extra delimiter|double quote/ });
  const extra = csv('id,x,y\na,1,2\nb,3,4\nc,5,6,7\n', 'ragged.csv');
  await rejectsWith(parseCsv(extra, { delimiter: ',', hasHeader: true, orientation: 'cellsAsRows', idColumn: 0, featureColumns: [1, 2], labelColumns: [], missing: 'reject' }),
    { file: 'ragged.csv', line: 4, problem: /4 fields, but the first line has 3/ });
});

test('a value that is not a number in a feature column is reported with line, column and what to do', async () => {
  const file = csv('id,x,y\na,1,2\nb,oops,4\n', 'bad.csv');
  await rejectsWith(parseCsv(file, { delimiter: ',', hasHeader: true, orientation: 'cellsAsRows', idColumn: 0, featureColumns: [1, 2], labelColumns: [], missing: 'reject' }),
    { file: 'bad.csv', line: 3, problem: /"oops" in column "x" is not a number/, fix: /role "label" or "ignore"/ });
  // With that column made a label, as the message suggests, the file loads.
  const fixed = await parseCsv(file, { delimiter: ',', hasHeader: true, orientation: 'cellsAsRows', idColumn: 0, featureColumns: [2], labelColumns: [1], missing: 'reject' });
  assert.deepEqual(tableOf(fixed), [[2], [4]]);
  assert.deepEqual(fixed.labels[0].categories, ['1', 'oops']);
});

test('missing values: rejected, dropped with their line, or read as 0', async () => {
  const file = csv('id,x,y,kind\na,1,2,p\nb,,4,q\nc,5,NA,p\nd,7,8,q\n', 'gaps.csv');
  const plan = { delimiter: ',', hasHeader: true, orientation: 'cellsAsRows', idColumn: 0, featureColumns: [1, 2], labelColumns: [3] };
  await rejectsWith(parseCsv(file, { ...plan, missing: 'reject' }), { file: 'gaps.csv', line: 3, problem: /value in column "x" is missing \(empty\)/, fix: /drop rows with missing values|treat missing values as 0/ });

  const dropped = await parseCsv(file, { ...plan, missing: 'dropRows' });
  assert.equal(dropped.n, 2);
  assert.equal(dropped.droppedLines, 2);
  assert.deepEqual(dropped.inFile, { cells: 2, lines: 4 });
  assert.deepEqual(dropped.ids, ['a', 'd']);
  assert.deepEqual(tableOf(dropped), [[1, 2], [7, 8]]);
  assert.deepEqual(Array.from(dropped.labels[0].codes, (code) => dropped.labels[0].categories[code]), ['p', 'q'], 'the labels stay lined up with the kept lines');

  const zeroed = await parseCsv(file, { ...plan, missing: 'zero' });
  assert.equal(zeroed.n, 4);
  assert.deepEqual(tableOf(zeroed), [[1, 2], [0, 4], [5, 0], [7, 8]]);

  await rejectsWith(parseCsv(csv('id,x\na,\nb,NA\n', 'allgaps.csv'), { ...plan, featureColumns: [1], labelColumns: [], missing: 'dropRows' }),
    { file: 'allgaps.csv', problem: /every line has a missing value/, fix: /treat missing values as 0/ });
});

test('a file with only a header, an empty file, and a plan with no feature column', async () => {
  const plan = { delimiter: ',', hasHeader: true, orientation: 'cellsAsRows', idColumn: 0, featureColumns: [1], labelColumns: [], missing: 'reject' };
  await rejectsWith(parseCsv(csv('id,x,y\n', 'header.csv'), plan), { file: 'header.csv', line: null, problem: /has a header line but no data lines/, fix: /export finished/ });
  await rejectsWith(parseCsv(csv('', 'empty.csv'), plan), { file: 'empty.csv', problem: /is empty/ });
  await rejectsWith(parseCsv(csv('id,x\na,1\n', 'none.csv'), { ...plan, featureColumns: [] }), { file: 'none.csv', problem: /no column is marked as holding numbers/, fix: /role "feature"/ });
  // A plan made for a comma file, used on a tab file: the columns it names do not exist.
  // (Reported at the first data line: a header may have one field fewer than the data, as R writes it.)
  await rejectsWith(parseCsv(csv('id\tx\na\t1\n', 'tabs.tsv'), plan), { file: 'tabs.tsv', line: 2, problem: /refers to column 2, but this line has only 1 fields/, fix: /delimiter is probably wrong/ });
});

test('a table with more cells than the limit is refused, with a hint about its orientation', async () => {
  // One gene, MAX_CELLS + 1 cell columns: cheap to build, and over the limit.
  const cells = MAX_CELLS + 1;
  const file = csv(`gene,${new Array(cells).fill('c').join(',')}\nA,${new Array(cells).fill('0').join(',')}\n`, 'wide.csv');
  const plan = { delimiter: ',', hasHeader: true, orientation: 'cellsAsColumns', idColumn: 0, featureColumns: Array.from({ length: cells }, (_, c) => c + 1), labelColumns: [], missing: 'reject' };
  await rejectsWith(parseCsv(file, plan), { file: 'wide.csv', problem: /200,001 cells x 1 columns; this page reads at most 200,000 x 40,000/, fix: /switch the orientation/ });
});

test('parseCsv reports progress over both passes and can be cancelled', async () => {
  const file = fixture('tiny_counts.csv');
  const seen = [];
  await parsed(file, {}, { onProgress: (done, total) => seen.push(done / total) });
  assert.ok(seen.length >= 2);
  for (let i = 1; i < seen.length; i++) assert.ok(seen[i] >= seen[i - 1], 'progress never goes back');
  assert.ok(Math.abs(seen[seen.length - 1] - 1) < 1e-9, 'it ends at 100%');
  assert.ok(seen.some((share) => share <= 0.3 + 1e-9), 'the first pass is the first 30%');

  const controller = new AbortController();
  const sniffed = await sniff(file);
  await assert.rejects(parseCsv(file, sniffed.plan, { signal: controller.signal, onProgress: () => controller.abort() }), { name: 'AbortError' });
});

test('timing: a 2,000-cell x 2,000-gene count table as CSV, both orientations', { timeout: 300000 }, async () => {
  const rng = mulberry32(23);
  const nCells = 2000, nGenes = 2000;
  const table = Array.from({ length: nCells }, () => Uint8Array.from({ length: nGenes }, () => (rng() < 0.08 ? 1 + Math.floor(rng() * 9) : 0)));
  let checksum = 0;
  for (const row of table) for (const value of row) checksum += value;
  const rowsText = [`id,${Array.from({ length: nGenes }, (_, j) => `g${j}`).join(',')},kind`, ...table.map((row, i) => `c${i},${row.join(',')},${'abc'[i % 3]}`)].join('\n');
  const file = csv(rowsText, 'big.csv');
  const megabytes = file.size / (1024 * 1024);

  const started = performance.now();
  const result = await parsed(file);
  const seconds = (performance.now() - started) / 1000;
  assert.equal(result.n, nCells);
  assert.ok(result.counts, 'sparse counts');
  let sum = 0;
  for (const value of result.counts.data) sum += value;
  assert.equal(sum, checksum, 'every count arrived');
  assert.equal(result.labels[0].categories.length, 3);

  const columnsText = [`gene,${Array.from({ length: nCells }, (_, i) => `c${i}`).join(',')}`, ...Array.from({ length: nGenes }, (_, j) => `g${j},${table.map((row) => row[j]).join(',')}`)].join('\n');
  const transposed = csv(columnsText, 'big_t.csv');
  const startedT = performance.now();
  const resultT = await parseCsv(transposed, { delimiter: ',', hasHeader: true, orientation: 'cellsAsColumns', idColumn: 0, featureColumns: Array.from({ length: nCells }, (_, c) => c + 1), labelColumns: [], missing: 'reject' });
  const secondsT = (performance.now() - startedT) / 1000;
  assert.deepEqual(Array.from(resultT.counts.data), Array.from(result.counts.data), 'the transposed file gives the same matrix');
  assert.deepEqual(Array.from(resultT.counts.indices), Array.from(result.counts.indices));
  console.log(`CSV, 2,000 cells x 2,000 genes, ${megabytes.toFixed(1)} MB: parsed (two passes) in ${seconds.toFixed(2)} s (${(megabytes / seconds).toFixed(0)} MB/s); the same table with cells as columns: ${secondsT.toFixed(2)} s`);
});

test('readTable reads a small table whole, as text', async () => {
  const table = await readTable(csv('a;b\n1;"x;y"\n\n3;z\n'), { delimiter: ';', hasHeader: true });
  assert.deepEqual(table.header, ['a', 'b']);
  assert.deepEqual(table.rows, [['1', 'x;y'], ['3', 'z']]);
  assert.deepEqual(table.lines, [2, 4]);
  await rejectsWith(readTable(csv('a,b\n1\n', 'short.csv'), { delimiter: ',', hasHeader: true }), { file: 'short.csv', line: 2, problem: /1 fields, but the first line has 2/ });
});


/**********************************************
 *                 metadata                   *
 **********************************************/

const barcodesOfFixture = () => gunzipSync(readFileSync(fixturePath('tiny_10x/barcodes.tsv.gz'))).toString('utf8').trim().split('\n');
// barcode -> [cell_type, n_counts], read from metadata.csv the obvious way.
const metadataOfFixture = () => new Map(fixtureText('tiny_10x/metadata.csv').trim().split('\n').slice(1).map((line) => { const [barcode, type, total] = line.split(','); return [barcode, [type, total]]; }));

test('joinMetadata lines the fixture metadata up with the cells by barcode, not by position', async () => {
  const barcodes = barcodesOfFixture();
  const join = await joinMetadata(barcodes, fixture('tiny_10x/metadata.csv'));
  assert.equal(join.file, 'metadata.csv');
  assert.equal(join.barcodeColumn, 'barcode');
  assert.equal(join.matched, 300);
  assert.equal(join.unmatched, 0);
  assert.equal(join.unusedLines, 0);
  assert.equal(join.suffixIgnored, false);

  assert.deepEqual(join.columns.map((column) => column.name), ['cell_type']);
  const [cellType] = join.columns;
  assert.ok(cellType.codes instanceof Int32Array);
  const expected = metadataOfFixture();
  // The file's lines are shuffled: a join by position would get most of these wrong.
  assert.notEqual(fixtureText('tiny_10x/metadata.csv').split('\n')[1].split(',')[0], barcodes[0]);
  barcodes.forEach((barcode, cell) => assert.equal(cellType.categories[cellType.codes[cell]], expected.get(barcode)[0], `cell ${cell}`));
  assert.ok(!cellType.categories.includes(NO_METADATA));

  // n_counts is a measurement, not a grouping.
  assert.equal(join.skipped.length, 1);
  assert.equal(join.skipped[0].name, 'n_counts');
  assert.match(join.skipped[0].reason, /whole numbers with \d+ different values: a measurement, not a grouping/);
  assert.equal(MAX_INTEGER_CATEGORIES, 50);
});

test('joinMetadata tolerates a missing or extra "-1" suffix', async () => {
  const barcodes = barcodesOfFixture();
  const stripped = csv(fixtureText('tiny_10x/metadata.csv').replace(/-1,/g, ','), 'no_suffix.csv');
  const join = await joinMetadata(barcodes, stripped);
  assert.equal(join.matched, 300);
  assert.equal(join.suffixIgnored, true);
  const expected = metadataOfFixture();
  barcodes.forEach((barcode, cell) => assert.equal(join.columns[0].categories[join.columns[0].codes[cell]], expected.get(barcode)[0]));
  // The other way round: cells without the suffix, a table with it.
  const reverse = await joinMetadata(barcodes.map(barcodeKey), fixture('tiny_10x/metadata.csv'));
  assert.equal(reverse.matched, 300);
  assert.equal(barcodeKey('AAACATACAACCAC-1'), 'AAACATACAACCAC');
  assert.equal(barcodeKey('AAACATACAACCAC-12'), 'AAACATACAACCAC');
  assert.equal(barcodeKey('cell-type-A'), 'cell-type-A', 'only a numeric suffix is removed');
});

test('cells without a line get "(no metadata)", empty fields "(missing)", and unused lines are counted', async () => {
  const barcodes = ['AAA-1', 'CCC-1', 'GGG-1', 'TTT-1'];
  const table = csv('cell,kind,cluster,score,empty\nGGG-1,b,2,0.5,\nAAA-1,a,1,1.5,\nZZZ-1,c,3,2.5,\nTTT-1,,1,3.5,\nAAA-1,ignored,9,9.5,\n', 'meta.csv');
  const join = await joinMetadata(barcodes, table);
  assert.equal(join.barcodeColumn, 'cell');
  assert.equal(join.matched, 3);
  assert.equal(join.unmatched, 1);
  assert.equal(join.unusedLines, 1, 'ZZZ-1 is no cell of the dataset');
  const byName = Object.fromEntries(join.columns.map((column) => [column.name, Array.from(column.codes, (code) => column.categories[code])]));
  assert.deepEqual(byName.kind, ['a', NO_METADATA, 'b', MISSING_VALUE], 'the first line for AAA-1 is used, the second ignored');
  assert.deepEqual(byName.cluster, ['1', NO_METADATA, '2', '1'], 'a whole-number column with few values is a grouping');
  assert.deepEqual(join.skipped.map((column) => column.name), ['score', 'empty']);
  assert.match(join.skipped[0].reason, /decimal numbers/);
  assert.match(join.skipped[1].reason, /empty for every cell/);
});

test('joinMetadata finds the barcode column wherever it is, and refuses a table without one', async () => {
  const barcodes = ['AAA-1', 'CCC-1', 'GGG-1'];
  const join = await joinMetadata(barcodes, csv('kind\tid\na\tCCC-1\nb\tAAA-1\nc\tGGG-1\n', 'meta.tsv'));
  assert.equal(join.barcodeColumn, 'id', 'the second column, in a tab-separated file');
  assert.deepEqual(Array.from(join.columns[0].codes, (code) => join.columns[0].categories[code]), ['b', 'a', 'c']);
  await rejectsWith(joinMetadata(barcodes, csv('sample,kind\ns1,a\ns2,b\n', 'wrong.csv')),
    { file: 'wrong.csv', line: null, problem: /none of its columns \(sample, kind\) holds the cells' barcodes/, fix: /same barcodes as barcodes\.tsv, for example AAA-1/ });
});

test('describeJoin says what was matched, what became labels and what was left out', async () => {
  const barcodes = barcodesOfFixture();
  const text = describeJoin(await joinMetadata(barcodes, fixture('tiny_10x/metadata.csv')), barcodes.length);
  assert.match(text, /^metadata\.csv: matched 300 of 300 cells on column "barcode"; label columns: cell_type; not used: n_counts \(it holds whole numbers with \d+ different values: a measurement, not a grouping\)\.$/);
  assert.equal(reference.n_cells, 300);
});
