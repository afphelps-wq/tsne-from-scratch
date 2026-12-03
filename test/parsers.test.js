// src/parsers/bytes.js, mtx.js and files.js: reading bytes and lines, Matrix
// Market and the other two 10x files, and recognizing a selection by its file
// names. The fixtures are test/fixtures/tiny_10x (prep/make_upload_fixtures.py);
// the malformed files are made here, by hand.
//
// Blob, File and DecompressionStream are browser built-ins that Node has too,
// so the parsers run here exactly as they do on the page.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { gunzipSync, gzipSync } from 'node:zlib';
import { mulberry32 } from '../src/tsne.js';
import { csrFromTriplets } from '../src/preprocess.js';
import {
  ParseError, WARN_BYTES, MAX_BYTES, MAX_GENES, MAX_CELLS,
  checkSize, isGzip, openText, readChunks, readHead, createLineSplitter, readLines, textOf, createGrowable, megabytes,
} from '../src/parsers/bytes.js';
import { parseMatrixMarket, parseFeatures, parseBarcodes, find10x, load10x } from '../src/parsers/mtx.js';
import { recognizeFiles, filesFromDataTransfer } from '../src/parsers/files.js';

const fixturePath = (path) => new URL(`./fixtures/${path}`, import.meta.url);
const fixture = (path, name = path.split('/').pop()) => new File([readFileSync(fixturePath(path))], name);
const reference = JSON.parse(readFileSync(fixturePath('reference.json'), 'utf8'));
const textFile = (text, name) => new File([text], name);
const bytesOf = (text) => new TextEncoder().encode(text);

// Every ParseError must name the file, say what is wrong and say what to do.
async function rejectsWith(promise, { file, line = undefined, problem, fix = /./ }) {
  await assert.rejects(promise, (error) => {
    assert.ok(error instanceof ParseError, `expected a ParseError, got ${error}`);
    assert.ok(error.message.startsWith(file), `the message must start with the file name "${file}": ${error.message}`);
    if (line !== undefined) {
      assert.equal(error.line, line, `line number in: ${error.message}`);
      if (line !== null) assert.ok(error.message.includes(`line ${line.toLocaleString('en-US')}`), error.message);
    }
    assert.match(error.problem, problem);
    assert.match(error.fix, fix);
    assert.ok(error.fix.length > 10, 'the fix is a sentence');
    return true;
  });
}

// The lines a splitter delivers for some chunks, as [text, lineNumber] pairs.
function linesOf(chunks, options) {
  const out = [];
  const splitter = createLineSplitter((bytes, start, end, lineNumber) => out.push([textOf(bytes, start, end), lineNumber]), options);
  for (const chunk of chunks) splitter.push(typeof chunk === 'string' ? bytesOf(chunk) : chunk);
  splitter.end();
  return out;
}


/**********************************************
 *                 bytes.js                   *
 **********************************************/

test('the line splitter handles \\n, \\r\\n, blank lines and a last line without a line end', () => {
  assert.deepEqual(linesOf(['one\ntwo\r\n\nfour']), [['one', 1], ['two', 2], ['', 3], ['four', 4]]);
  assert.deepEqual(linesOf(['one\n']), [['one', 1]], 'no empty line after a final line end');
  assert.deepEqual(linesOf(['']), []);
});

test('the line splitter joins a line that is split across chunks, wherever the cut falls', () => {
  const text = 'alpha,1\r\nbeta,22\ngamma,333\r\n';
  const expected = [['alpha,1', 1], ['beta,22', 2], ['gamma,333', 3]];
  // Every possible single cut, including between \r and \n.
  for (let cut = 0; cut <= text.length; cut++) assert.deepEqual(linesOf([text.slice(0, cut), text.slice(cut)]), expected, `cut at ${cut}`);
  // One byte at a time.
  assert.deepEqual(linesOf(text.split('')), expected);
  // A line much longer than the splitter's first buffer, over many chunks.
  const long = 'x'.repeat(5000);
  assert.deepEqual(linesOf([long.slice(0, 1000), long.slice(1000, 1100), long.slice(1100), '\nend']), [[long, 1], ['end', 2]]);
});

test('the line splitter skips a byte order mark at the start', () => {
  const withBom = new Uint8Array([0xef, 0xbb, 0xbf, ...bytesOf('a,b\n1,2\n')]);
  assert.deepEqual(linesOf([withBom]), [['a,b', 1], ['1,2', 2]]);
});

test('with quoted: true a line break inside double quotes does not end the line', () => {
  const text = 'id,note\n1,"two\nlines"\n2,"say ""hi""\nagain"\n3,plain\n';
  assert.deepEqual(linesOf([text], { quoted: true }), [['id,note', 1], ['1,"two\nlines"', 2], ['2,"say ""hi""\nagain"', 3], ['3,plain', 4]]);
  // Without the option every line break counts.
  assert.equal(linesOf([text]).length, 6);
  // The quote state survives a chunk boundary.
  assert.equal(linesOf([text.slice(0, 14), text.slice(14)], { quoted: true }).length, 4);
});

test('readChunks decompresses a .gz file, by name or by its first two bytes', async () => {
  const gz = readFileSync(fixturePath('tiny_10x/barcodes.tsv.gz'));
  const expected = gunzipSync(gz).toString('utf8');
  for (const file of [new File([gz], 'barcodes.tsv.gz'), new File([gz], 'no-extension'), new Blob([gz])]) {
    assert.equal(await isGzip(file), true);
    let text = '';
    await readChunks(file, (chunk) => { text += textOf(chunk); });
    assert.equal(text, expected);
  }
  assert.equal(await isGzip(textFile('plain text', 'a.txt')), false);
  assert.equal(await isGzip(textFile('x', 'x')), false, 'too short to carry the two gzip bytes');
});

test('openText gives the content as a stream of bytes, decompressed if the file is gzip', async () => {
  // Read a stream to its end, as text.
  const drain = async (stream) => {
    let text = '';
    const reader = stream.getReader();
    for (;;) { const { done, value } = await reader.read(); if (done) return text; text += textOf(value); }
  };
  const gz = readFileSync(fixturePath('tiny_10x/barcodes.tsv.gz'));
  const zipped = await openText(new File([gz], 'barcodes.tsv.gz'));
  assert.equal(zipped.gzip, true);
  assert.ok(zipped.stream instanceof ReadableStream);
  assert.equal(zipped.fileBytes(), 0, 'nothing is read until the stream is');
  assert.equal(await drain(zipped.stream), gunzipSync(gz).toString('utf8'));
  assert.equal(zipped.fileBytes(), gz.length, 'the compressed bytes are what is counted');

  const plain = await openText(textFile('a,b\n1,2\n', 'small.csv'));
  assert.equal(plain.gzip, false);
  assert.equal(await drain(plain.stream), 'a,b\n1,2\n');
  assert.equal(plain.fileBytes(), 8);
  // Gzip without the extension is recognized by its first two bytes, 1f 8b.
  assert.equal((await openText(new Blob([gz]))).gzip, true);
  await assert.rejects(openText({ name: 'huge.csv', size: MAX_BYTES + 1 }), (error) => error instanceof ParseError && /more than the 2\.0 GB/.test(error.message));
});

test('readChunks reports progress in bytes of the file, up to its size', async () => {
  const file = fixture('tiny_10x/matrix.mtx.gz');
  const seen = [];
  await readChunks(file, () => {}, { onProgress: (done, total) => seen.push([done, total]) });
  assert.ok(seen.length > 1);
  for (let i = 1; i < seen.length; i++) assert.ok(seen[i][0] >= seen[i - 1][0], 'progress never goes back');
  assert.ok(seen.every(([done, total]) => total === file.size && done <= total));
  assert.equal(seen[seen.length - 1][0], file.size, 'the last report is the whole file (compressed bytes)');
});

test('readChunks stops when its signal is aborted, and when the callback returns false', async () => {
  const file = fixture('tiny_counts.csv');
  const controller = new AbortController();
  let chunks = 0;
  await assert.rejects(readChunks(file, () => { chunks += 1; controller.abort(); }, { signal: controller.signal }), { name: 'AbortError' });
  assert.equal(chunks, 1, 'no chunk is delivered after the abort');

  let early = 0;
  await readChunks(file, () => { early += 1; return false; });
  assert.equal(early, 1);
});

test('a truncated gzip file is reported with its name and what to do', async () => {
  const gz = readFileSync(fixturePath('tiny_10x/matrix.mtx.gz'));
  const truncated = new File([gz.subarray(0, Math.floor(gz.length / 2))], 'matrix.mtx.gz');
  await rejectsWith(readLines(truncated, () => {}), { file: 'matrix.mtx.gz', line: null, problem: /gzip data is damaged or ends early/, fix: /get it again/ });
  // Bytes that only start like gzip.
  const garbage = new File([new Uint8Array([0x1f, 0x8b, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])], 'bad.csv.gz');
  await rejectsWith(readLines(garbage, () => {}), { file: 'bad.csv.gz', problem: /gzip/ });
});

test('readLines counts lines and can stop early; readHead returns the start of a file', async () => {
  const file = fixture('tiny_10x/barcodes.tsv.gz');
  const barcodes = [];
  assert.equal(await readLines(file, (bytes, start, end) => { barcodes.push(textOf(bytes, start, end)); }), 300);
  assert.equal(barcodes.length, 300);
  assert.match(barcodes[0], /^[ACGT]+-1$/);
  let seen = 0;
  await readLines(file, () => { seen += 1; return seen < 5; });
  assert.equal(seen, 5);

  const counts = fixture('tiny_counts.csv');
  const head = await readHead(counts, 1000);
  assert.equal(head.complete, false);
  assert.equal(head.bytes.length, 1000, 'exactly what was asked for, however the file arrives in chunks');
  assert.ok(textOf(head.bytes).startsWith('barcode,'));
  // The start of a gzipped file is the start of its CONTENT.
  const gzHead = await readHead(fixture('tiny_10x/matrix.mtx.gz'), 14);
  assert.equal(textOf(gzHead.bytes), '%%MatrixMarket');
  assert.equal(gzHead.complete, false);
  const whole = await readHead(textFile('a,b\n1,2\n', 'small.csv'));
  assert.equal(whole.complete, true);
  assert.equal(textOf(whole.bytes), 'a,b\n1,2\n');
});

test('the limits are the documented ones, and a file over 2 GB is refused before it is read', () => {
  assert.equal(WARN_BYTES, 500 * 1024 * 1024);
  assert.equal(MAX_BYTES, 2 * 1024 * 1024 * 1024);
  assert.equal(MAX_GENES, 40000);
  assert.equal(MAX_CELLS, 200000);
  assert.equal(megabytes(WARN_BYTES), '500 MB');
  assert.equal(megabytes(MAX_BYTES), '2.0 GB');
  checkSize({ name: 'ok.csv', size: MAX_BYTES });
  assert.throws(() => checkSize({ name: 'huge.mtx', size: MAX_BYTES + 1 }), (error) => error instanceof ParseError && /^huge\.mtx: the file is 2\.0 GB, more than the 2\.0 GB/.test(error.message) && /Cut it down/.test(error.fix));
});

test('createGrowable keeps every value pushed, however many', () => {
  const growable = createGrowable(Int32Array, 2);
  for (let i = 0; i < 1000; i++) growable.push(i * 3);
  assert.equal(growable.length(), 1000);
  const taken = growable.take();
  assert.ok(taken instanceof Int32Array);
  assert.equal(taken.length, 1000);
  assert.equal(taken[999], 2997);
});


/**********************************************
 *             Matrix Market                  *
 **********************************************/

const BANNER = '%%MatrixMarket matrix coordinate integer general';
const mtx = (lines, name = 'matrix.mtx') => textFile(`${lines.join('\n')}\n`, name);

// The dense table (cells as rows) of what parseMatrixMarket returned.
function tableOf({ nRows, nCols, rows, cols, vals }) {
  const table = Array.from({ length: nRows }, () => new Array(nCols).fill(0));
  for (let at = 0; at < vals.length; at++) table[rows[at]][cols[at]] += vals[at];
  return table;
}

test('parseMatrixMarket reads entries, swaps rows and columns, and skips comments and blank lines', async () => {
  // 3 genes x 2 cells in the file:   cell1 cell2
  //                          gene1     5     .
  //                          gene2     .     7
  //                          gene3     2     1
  const file = mtx([BANNER, '%a comment', '%metadata_json: {"x": 1}', '', '3 2 4', '1 1 5', '3 1 2', '', '2 2 7', '3 2 1']);
  const result = await parseMatrixMarket(file);
  assert.equal(result.nRows, 2, 'cells are the rows of the result');
  assert.equal(result.nCols, 3);
  assert.equal(result.field, 'integer');
  assert.deepEqual(result.declared, { rows: 3, cols: 2, entries: 4 });
  assert.equal(result.kept, 4);
  assert.ok(result.rows instanceof Int32Array && result.cols instanceof Int32Array && result.vals instanceof Uint32Array);
  assert.deepEqual(tableOf(result), [[5, 0, 2], [0, 7, 1]]);
});

test('parseMatrixMarket reads real values, tabs, Windows line ends and upper-case banners', async () => {
  const file = textFile('%%MatrixMarket MATRIX Coordinate Real General\r\n2 2 3\r\n1\t1\t0.5\r\n2 1 1.5e1 \r\n2 2 -3\r\n', 'm.mtx');
  const result = await parseMatrixMarket(file);
  assert.equal(result.field, 'real');
  assert.ok(result.vals instanceof Float32Array);
  assert.deepEqual(tableOf(result), [[0.5, 15], [0, -3]]);
});

test('parseMatrixMarket on the fixture gives the matrix the file holds', async () => {
  const file = fixture('tiny_10x/matrix.mtx.gz');
  const result = await parseMatrixMarket(file);
  assert.equal(result.nRows, 300);
  assert.equal(result.nCols, reference.n_genes + reference.n_antibody_rows);

  // The same file, read the slow and obvious way.
  const lines = gunzipSync(readFileSync(fixturePath('tiny_10x/matrix.mtx.gz'))).toString('utf8').trim().split('\n').filter((line) => !line.startsWith('%'));
  const [nFeatures, nCells, nnz] = lines[0].split(' ').map(Number);
  assert.deepEqual(result.declared, { rows: nFeatures, cols: nCells, entries: nnz });
  assert.equal(result.kept, nnz);
  for (const at of [0, 1, 1000, nnz - 1]) {
    const [feature, cell, count] = lines[1 + at].split(' ').map(Number);
    assert.deepEqual([result.rows[at], result.cols[at], result.vals[at]], [cell - 1, feature - 1, count], `entry ${at}`);
  }
});

test('rowMap and colMap drop rows and cells while reading', async () => {
  const file = mtx([BANNER, '3 2 4', '1 1 5', '3 1 2', '2 2 7', '3 2 1']);
  // Keep genes 3 and 1 (as output genes 0 and 1), and only cell 2.
  const result = await parseMatrixMarket(file, { rowMap: Int32Array.from([1, -1, 0]), colMap: Int32Array.from([-1, 0]) });
  assert.equal(result.nRows, 1);
  assert.equal(result.nCols, 2);
  assert.equal(result.kept, 1, 'only the entry of gene 3 in cell 2 is stored');
  assert.deepEqual(tableOf(result), [[1, 0]]);
  assert.equal(result.declared.entries, 4, 'the dropped entries were still read and counted');

  await rejectsWith(parseMatrixMarket(file, { rowMap: new Int32Array(4) }), { file: 'matrix.mtx', line: 2, problem: /has 3 rows, but the features file lists 4/, fix: /not from the same run/ });
  await rejectsWith(parseMatrixMarket(file, { colMap: new Int32Array(5) }), { file: 'matrix.mtx', line: 2, problem: /has 2 columns, but the barcodes file lists 5/ });
});

test('parseMatrixMarket refuses formats it cannot read, and says what to export instead', async () => {
  const cases = [
    ['%%MatrixMarket matrix array real general', /"array" \(dense\) format/, /sparse Matrix Market file|CSV/],
    ['%%MatrixMarket matrix coordinate pattern general', /"pattern" matrix: it lists positions but no values/, /with its values/],
    ['%%MatrixMarket matrix coordinate complex general', /complex numbers/, /integer/],
    ['%%MatrixMarket matrix coordinate integer symmetric', /stored as "symmetric"/, /general/],
    ['%%MatrixMarket matrix coordinate real skew-symmetric', /stored as "skew-symmetric"/, /general/],
    ['%%MatrixMarket vector coordinate integer general', /describes a "vector"/, /matrix\.mtx/],
    ['gene,cell,count', /not a Matrix Market banner/, /matrix\.mtx/],
  ];
  for (const [banner, problem, fix] of cases) {
    await rejectsWith(parseMatrixMarket(mtx([banner, '2 2 1', '1 1 1'])), { file: 'matrix.mtx', line: 1, problem, fix });
  }
  await rejectsWith(parseMatrixMarket(textFile('', 'empty.mtx')), { file: 'empty.mtx', line: null, problem: /is empty/ });
});

test('a wrong number of entries is caught: too few (a cut-off file) and too many', async () => {
  await rejectsWith(parseMatrixMarket(mtx([BANNER, '3 2 4', '1 1 5', '3 1 2', '2 2 7'])),
    { file: 'matrix.mtx', line: 5, problem: /declares 4 entries, but the file has 3/, fix: /cut off.*get it again/ });
  await rejectsWith(parseMatrixMarket(mtx([BANNER, '3 2 2', '1 1 5', '3 1 2', '2 2 7'])),
    { file: 'matrix.mtx', line: 5, problem: /declares 2 entries, but the file has 3/, fix: /damaged/ });
  await rejectsWith(parseMatrixMarket(mtx([BANNER, '% only comments'])), { file: 'matrix.mtx', problem: /ends before its size line/ });
});

test('an index outside the declared size is caught, with its line', async () => {
  await rejectsWith(parseMatrixMarket(mtx([BANNER, '3 2 3', '1 1 5', '4 1 2', '2 2 7'])),
    { file: 'matrix.mtx', line: 4, problem: /row 4, column 1, outside the 3 x 2 matrix/, fix: /damaged|another matrix/ });
  await rejectsWith(parseMatrixMarket(mtx([BANNER, '3 2 3', '1 1 5', '3 3 2', '2 2 7'])), { file: 'matrix.mtx', line: 4, problem: /row 3, column 3/ });
  await rejectsWith(parseMatrixMarket(mtx([BANNER, '3 2 3', '0 1 5', '3 1 2', '2 2 7'])), { file: 'matrix.mtx', line: 3, problem: /row 0, column 1/ });
});

test('lines that are not entries, and values that are not counts, are caught', async () => {
  await rejectsWith(parseMatrixMarket(mtx([BANNER, '3 2 2', '1 1 5', '3 1'])), { file: 'matrix.mtx', line: 4, problem: /expected an entry \(row, column, value\), found "3 1"/ });
  await rejectsWith(parseMatrixMarket(mtx([BANNER, '3 2 2', '1 1 5', 'x y z'])), { file: 'matrix.mtx', line: 4, problem: /expected an entry/ });
  await rejectsWith(parseMatrixMarket(mtx([BANNER, '3 2 2', '1 1 5', '3 1 2.5'])), { file: 'matrix.mtx', line: 4, problem: /2\.5 is not a count/, fix: /CSV/ });
  await rejectsWith(parseMatrixMarket(mtx([BANNER, '3 2 2', '1 1 5', '3 1 -2'])), { file: 'matrix.mtx', line: 4, problem: /-2 is not a count/ });
  await rejectsWith(parseMatrixMarket(mtx([BANNER, 'three two 2', '1 1 5'])), { file: 'matrix.mtx', line: 2, problem: /expected the size line/ });
});

test('a matrix larger than the limits is refused from its size line, before the body is read', async () => {
  let entryLinesDelivered = 0;
  // A body that would fail if it were parsed: it never is.
  const file = mtx([BANNER, `${MAX_GENES + 1} 10 5`, 'not an entry']);
  await rejectsWith(parseMatrixMarket(file), { file: 'matrix.mtx', line: 2, problem: /40,001 features x 10 cells; this page reads at most 40,000 x 200,000/, fix: /filtered/ });
  await rejectsWith(parseMatrixMarket(mtx([BANNER, `100 ${MAX_CELLS + 1} 5`, 'not an entry'])), { file: 'matrix.mtx', line: 2, problem: /200,001 cells/ });
  assert.equal(entryLinesDelivered, 0);
  // Exactly at the limits is fine (an empty matrix of that size).
  const atLimit = await parseMatrixMarket(mtx([BANNER, `${MAX_GENES} ${MAX_CELLS} 0`]));
  assert.equal(atLimit.kept, 0);
  assert.equal(atLimit.nRows, MAX_CELLS);
});


/**********************************************
 *       features, barcodes, the trio         *
 **********************************************/

test('parseFeatures keeps Gene Expression rows and reports the rest', async () => {
  const features = await parseFeatures(fixture('tiny_10x/features.tsv.gz'));
  assert.equal(features.total, reference.n_genes + reference.n_antibody_rows);
  assert.equal(features.ids.length, reference.n_genes);
  assert.equal(features.symbols.length, reference.n_genes);
  assert.deepEqual(features.dropped, { total: 3, byType: { 'Antibody Capture': 3 } });
  assert.ok(features.rowMap instanceof Int32Array);
  assert.equal(features.rowMap.length, features.total);
  assert.equal(features.rowMap[0], 0);
  assert.equal(features.rowMap[reference.n_genes - 1], reference.n_genes - 1);
  assert.deepEqual(Array.from(features.rowMap.subarray(reference.n_genes)), [-1, -1, -1], 'the antibody rows are last, and dropped');
  assert.match(features.ids[0], /^ENSG\d+$/);
});

test('parseFeatures reads the old two-column genes.tsv, where every row is a gene', async () => {
  const features = await parseFeatures(textFile('ENSG01\tGeneA\nENSG02\tGeneB\nENSG03\tGeneC\n', 'genes.tsv'));
  assert.deepEqual(features.ids, ['ENSG01', 'ENSG02', 'ENSG03']);
  assert.deepEqual(features.symbols, ['GeneA', 'GeneB', 'GeneC']);
  assert.deepEqual(Array.from(features.rowMap), [0, 1, 2]);
  assert.deepEqual(features.dropped, { total: 0, byType: {} });
  // One column only: the ids stand in for the names.
  assert.deepEqual((await parseFeatures(textFile('A\nB\n', 'genes.tsv'))).symbols, ['A', 'B']);
});

test('parseFeatures and parseBarcodes refuse empty files and files with no gene rows', async () => {
  await rejectsWith(parseFeatures(textFile('', 'features.tsv')), { file: 'features.tsv', problem: /is empty/ });
  await rejectsWith(parseFeatures(textFile('AB1\tCD3\tAntibody Capture\nAB2\tCD4\tAntibody Capture\n', 'features.tsv')),
    { file: 'features.tsv', problem: /none of its 2 rows is of type "Gene Expression" \(found: Antibody Capture\)/, fix: /gene expression/ });
  await rejectsWith(parseBarcodes(textFile('\n', 'barcodes.tsv')), { file: 'barcodes.tsv', problem: /is empty/ });
});

test('parseBarcodes reads one barcode per line', async () => {
  const barcodes = await parseBarcodes(fixture('tiny_10x/barcodes.tsv.gz'));
  assert.equal(barcodes.length, 300);
  assert.equal(new Set(barcodes).size, 300);
  assert.deepEqual(await parseBarcodes(textFile('AAAC-1\tignored\r\nAAAG-1\n\n', 'barcodes.tsv')), ['AAAC-1', 'AAAG-1']);
});

test('find10x picks the three files by name: v3 and v2 names, with or without .gz or a prefix', () => {
  const named = (...names) => names.map((name) => ({ name, size: 10 }));
  const v3 = find10x(named('readme.txt', 'matrix.mtx.gz', 'features.tsv.gz', 'barcodes.tsv.gz', 'metadata.csv'));
  assert.equal(v3.matrix.name, 'matrix.mtx.gz');
  assert.equal(v3.features.name, 'features.tsv.gz');
  assert.equal(v3.barcodes.name, 'barcodes.tsv.gz');
  assert.deepEqual(v3.missing, []);
  assert.deepEqual(v3.others.map((file) => file.name), ['readme.txt', 'metadata.csv']);

  const v2 = find10x(named('genes.tsv', 'barcodes.tsv', 'matrix.mtx'));
  assert.equal(v2.features.name, 'genes.tsv');
  assert.deepEqual(v2.missing, []);

  const prefixed = find10x(named('GSM1_sample1_matrix.mtx.gz', 'GSM1_sample1_barcodes.tsv.gz', 'GSM1_sample1_features.tsv.gz'));
  assert.equal(prefixed.prefix, 'GSM1_sample1_');
  assert.deepEqual(prefixed.missing, []);

  // A dropped folder's files may carry their path.
  assert.deepEqual(find10x(named('run1/matrix.mtx', 'run1/barcodes.tsv', 'run1/genes.tsv')).missing, []);
});

test('find10x says what is missing, and refuses two matrices', () => {
  const named = (...names) => names.map((name) => ({ name, size: 10 }));
  const partial = find10x(named('matrix.mtx.gz', 'features.tsv.gz'));
  assert.equal(partial.barcodes, null);
  assert.deepEqual(partial.missing, ['barcodes.tsv or barcodes.tsv.gz (one line per cell)']);
  assert.equal(find10x(named('notes.txt')).missing.length, 3);
  // The barcodes of another sample do not complete this one.
  assert.equal(find10x(named('a_matrix.mtx', 'a_genes.tsv', 'b_barcodes.tsv')).barcodes, null);
  assert.throws(() => find10x(named('a_matrix.mtx', 'b_matrix.mtx')), (error) => error instanceof ParseError && /more than one matrix file/.test(error.problem) && /one sample/.test(error.fix));
});

const tinyFiles = () => [fixture('tiny_10x/matrix.mtx.gz'), fixture('tiny_10x/features.tsv.gz'), fixture('tiny_10x/barcodes.tsv.gz'), fixture('tiny_10x/metadata.csv')];

test('load10x reads the fixture folder: gene rows only, cells as rows', async () => {
  const loaded = await load10x(tinyFiles());
  assert.equal(loaded.nCells, 300);
  assert.equal(loaded.nGenes, reference.n_genes);
  assert.equal(loaded.barcodes.length, 300);
  assert.equal(loaded.geneSymbols.length, reference.n_genes);
  assert.equal(loaded.keptCells, null);
  assert.deepEqual(loaded.inFile, { cells: 300, features: reference.n_genes + 3, entries: loaded.inFile.entries });
  assert.deepEqual(loaded.droppedFeatures, { total: 3, byType: { 'Antibody Capture': 3 } });
  assert.deepEqual(loaded.names, { matrix: 'matrix.mtx.gz', barcodes: 'barcodes.tsv.gz', features: 'features.tsv.gz' });

  const counts = csrFromTriplets(loaded.nCells, loaded.nGenes, loaded.rows, loaded.cols, loaded.vals);
  assert.equal(counts.nnz, reference.nnz_genes, 'the antibody rows are not in the matrix');
  assert.deepEqual(Array.from({ length: 300 }, (_, i) => counts.indptr[i + 1] - counts.indptr[i]), reference.qc.genes_per_cell);
});

test('load10x with chooseCells stores only the chosen cells', async () => {
  const all = await load10x(tinyFiles());
  const full = csrFromTriplets(all.nCells, all.nGenes, all.rows, all.cols, all.vals);
  const keep = Int32Array.from([3, 10, 11, 250, 299]);
  let asked = null;
  const some = await load10x(tinyFiles(), { chooseCells: async (barcodes) => { asked = barcodes; return keep; } });
  assert.equal(asked.length, 300, 'chooseCells sees every barcode of the file');
  assert.equal(some.nCells, 5);
  assert.deepEqual(some.barcodes, Array.from(keep, (cell) => all.barcodes[cell]));
  assert.deepEqual(Array.from(some.keptCells), Array.from(keep));
  assert.equal(some.inFile.cells, 300);
  const part = csrFromTriplets(some.nCells, some.nGenes, some.rows, some.cols, some.vals);
  keep.forEach((cell, r) => {
    assert.deepEqual(Array.from(part.indices.subarray(part.indptr[r], part.indptr[r + 1])), Array.from(full.indices.subarray(full.indptr[cell], full.indptr[cell + 1])), `genes of cell ${cell}`);
    assert.deepEqual(Array.from(part.data.subarray(part.indptr[r], part.indptr[r + 1])), Array.from(full.data.subarray(full.indptr[cell], full.indptr[cell + 1])));
  });
  assert.equal(some.rows.length, part.nnz, 'no entry of another cell was stored');
});

test('load10x says which file is missing, and which two files disagree', async () => {
  const [matrix, features, barcodes] = tinyFiles();
  await rejectsWith(load10x([matrix, features]), { file: 'matrix.mtx.gz, features.tsv.gz', problem: /needs three files, and one is missing: barcodes\.tsv/, fix: /all three files together|whole folder/ });
  // Barcodes with one line fewer than the matrix has columns.
  const lines = gunzipSync(readFileSync(fixturePath('tiny_10x/barcodes.tsv.gz'))).toString('utf8').trim().split('\n');
  const short = new File([gzipSync(`${lines.slice(0, 299).join('\n')}\n`)], 'barcodes.tsv.gz');
  await rejectsWith(load10x([matrix, features, short]), { file: 'matrix.mtx.gz', problem: /has 300 columns, but the barcodes file lists 299/, fix: /not from the same run/ });
  const fewer = textFile('ENSG1\tA\tGene Expression\nENSG2\tB\tGene Expression\n', 'features.tsv');
  await rejectsWith(load10x([matrix, fewer, barcodes]), { file: 'matrix.mtx.gz', problem: /rows, but the features file lists 2/ });
});

// Write a positive whole number as ASCII digits into `out` from position
// `at`, and return the position after it.
function writeDigits(out, at, value) {
  let length = 1;
  for (let rest = value; rest >= 10; rest = Math.floor(rest / 10)) length += 1;
  for (let i = length - 1; i >= 0; i--) { out[at + i] = 48 + (value % 10); value = Math.floor(value / 10); }
  return at + length;
}

test('timing: a 5,000-cell x 20,000-gene matrix (5 million entries)', { timeout: 300000 }, async () => {
  // Built as bytes, cell by cell, the way Cell Ranger orders the file.
  const nCells = 5000, nGenes = 20000, perCell = 1000;
  const rng = mulberry32(17);
  const header = bytesOf(`${BANNER}\n${nGenes} ${nCells} ${nCells * perCell}\n`);
  const body = new Uint8Array(nCells * perCell * 16);
  let at = 0;
  let checksum = 0;
  for (let cell = 1; cell <= nCells; cell++) {
    // 1,000 different genes, rising: one from each block of 20.
    for (let block = 0; block < perCell; block++) {
      const gene = block * 20 + 1 + Math.floor(rng() * 20);
      const count = 1 + Math.floor(rng() * rng() * 30);
      at = writeDigits(body, at, gene); body[at++] = 32;
      at = writeDigits(body, at, cell); body[at++] = 32;
      at = writeDigits(body, at, count); body[at++] = 10;
      checksum += count;
    }
  }
  const file = new File([header, body.subarray(0, at)], 'matrix.mtx');
  const megabytesOfText = file.size / (1024 * 1024);

  const started = performance.now();
  const result = await parseMatrixMarket(file);
  const seconds = (performance.now() - started) / 1000;
  assert.equal(result.kept, nCells * perCell);
  assert.equal(result.nRows, nCells);
  let sum = 0;
  for (let i = 0; i < result.kept; i++) sum += result.vals[i];
  assert.equal(sum, checksum, 'every count arrived');

  // With a subsample: only 1,000 of the cells are stored.
  const colMap = new Int32Array(nCells).fill(-1);
  for (let r = 0; r < 1000; r++) colMap[r * 5] = r;
  const startedSome = performance.now();
  const some = await parseMatrixMarket(file, { colMap });
  const secondsSome = (performance.now() - startedSome) / 1000;
  assert.equal(some.kept, 1000 * perCell);

  const startedCsr = performance.now();
  const csr = csrFromTriplets(result.nRows, result.nCols, result.rows, result.cols, result.vals);
  const secondsCsr = (performance.now() - startedCsr) / 1000;
  assert.equal(csr.nnz, nCells * perCell);
  console.log(`Matrix Market, 5,000 cells x 20,000 genes, 5,000,000 entries, ${megabytesOfText.toFixed(1)} MB of text: parsed in ${seconds.toFixed(2)} s (${(megabytesOfText / seconds).toFixed(0)} MB/s); keeping 1,000 of the cells: ${secondsSome.toFixed(2)} s; triplets to CSR: ${secondsCsr.toFixed(2)} s`);
});


/**********************************************
 *                 files.js                   *
 **********************************************/

const named = (name, size = 1000) => ({ name, size });

test('recognizeFiles: a 10x folder with a metadata table next to it', () => {
  const result = recognizeFiles([named('web_summary.html'), named('matrix.mtx.gz'), named('barcodes.tsv.gz'), named('features.tsv.gz'), named('metadata.csv'), named('extra.csv')]);
  assert.equal(result.kind, '10x');
  assert.equal(result.matrix.name, 'matrix.mtx.gz');
  assert.equal(result.metadata.name, 'metadata.csv', 'the first table that is not one of the three');
  assert.deepEqual(result.ignored.map((file) => file.name), ['web_summary.html', 'extra.csv']);
  assert.deepEqual(result.problems, []);
  assert.equal(result.totalBytes, 4000, 'the ignored files are not counted');
});

test('recognizeFiles: an incomplete 10x folder says what is missing', () => {
  const result = recognizeFiles([named('matrix.mtx'), named('genes.tsv')]);
  assert.equal(result.kind, '10x');
  assert.equal(result.barcodes, null);
  assert.deepEqual(result.problems, ['Missing: barcodes.tsv or barcodes.tsv.gz (one line per cell).']);
  // A barcodes file is a .tsv, but it is never mistaken for a table upload.
  assert.equal(recognizeFiles([named('barcodes.tsv')]).kind, '10x');
  // A table whose name only ends like one of the 10x files is a table.
  for (const name of ['top_genes.tsv', 'pca_features.tsv', 'sorted_barcodes.tsv.gz']) {
    const table = recognizeFiles([named(name)]);
    assert.equal(table.kind, 'table', name);
    assert.deepEqual(table.problems, [], name);
  }
});

test('recognizeFiles: one table, several tables, and nothing usable', () => {
  const one = recognizeFiles([named('cells.csv.gz'), named('notes.docx')]);
  assert.equal(one.kind, 'table');
  assert.equal(one.table.name, 'cells.csv.gz');
  assert.deepEqual(one.ignored.map((file) => file.name), ['notes.docx']);
  assert.deepEqual(one.problems, []);

  const two = recognizeFiles([named('a.csv'), named('b.tsv')]);
  assert.equal(two.kind, 'none');
  assert.match(two.problems[0], /^2 tables were selected \(a\.csv, b\.tsv\)\. Select one CSV or TSV file/);

  const none = recognizeFiles([named('data.h5ad'), named('fig.png')]);
  assert.equal(none.kind, 'none');
  assert.match(none.problems[0], /None of the selected files is a CSV, TSV or 10x file \(data\.h5ad, fig\.png\)/);
  assert.deepEqual(recognizeFiles([]).problems, ['No file selected.']);
  assert.match(recognizeFiles([named('a_matrix.mtx'), named('b_matrix.mtx')]).problems[0], /more than one matrix file/);
});

test('recognizeFiles warns above 500 MB and refuses above 2 GB', () => {
  const big = recognizeFiles([named('matrix.mtx', WARN_BYTES + 1), named('barcodes.tsv'), named('genes.tsv')]);
  assert.deepEqual(big.problems, []);
  assert.match(big.warnings[0], /^The files are 500 MB together: reading them will take a while/);
  const huge = recognizeFiles([named('cells.csv', MAX_BYTES + 1)]);
  assert.match(huge.problems[0], /this page reads at most 2\.0 GB/);
  assert.deepEqual(recognizeFiles([named('cells.csv', 1000)]).warnings, []);
});

// Stand-ins for the browser's drag-and-drop entries.
const fileEntry = (name) => ({ isFile: true, isDirectory: false, file: (resolve) => resolve({ name, size: 1 }) });
function folderEntry(children, batch = 2) {
  return {
    isFile: false,
    isDirectory: true,
    createReader() {
      let at = 0;
      // Hands the contents over in batches and ends with an empty one, like a browser.
      return { readEntries: (resolve) => { const part = children.slice(at, at + batch); at += batch; resolve(part); } };
    },
  };
}
const dropOf = (entries) => ({ items: entries.map((entry) => ({ kind: 'file', webkitGetAsEntry: () => entry })), files: [] });

test('filesFromDataTransfer lists dropped files and the contents of dropped folders', async () => {
  const folder = folderEntry([fileEntry('matrix.mtx.gz'), fileEntry('barcodes.tsv.gz'), fileEntry('features.tsv.gz'), folderEntry([fileEntry('nested.csv')])]);
  const files = await filesFromDataTransfer(dropOf([folder, fileEntry('metadata.csv')]));
  assert.deepEqual(files.map((file) => file.name), ['matrix.mtx.gz', 'barcodes.tsv.gz', 'features.tsv.gz', 'nested.csv', 'metadata.csv']);
  assert.equal(recognizeFiles(files).kind, '10x');
});

test('filesFromDataTransfer falls back to the plain file list, and does not walk forever', async () => {
  const plain = { items: [{ kind: 'file' }], files: [{ name: 'cells.csv', size: 3 }] };
  assert.deepEqual((await filesFromDataTransfer(plain)).map((file) => file.name), ['cells.csv']);
  assert.deepEqual(await filesFromDataTransfer({ files: [] }), []);
  // Folders nested deeper than the limit are not opened.
  const deep = folderEntry([folderEntry([folderEntry([folderEntry([fileEntry('too-deep.csv')])]), fileEntry('level2.csv')])]);
  assert.deepEqual((await filesFromDataTransfer(dropOf([deep]))).map((file) => file.name), ['level2.csv']);
  // A folder with a thousand files stops at the cap.
  const many = folderEntry(Array.from({ length: 1000 }, (_, i) => fileEntry(`f${i}.txt`)), 100);
  assert.equal((await filesFromDataTransfer(dropOf([many]))).length, 200);
});
