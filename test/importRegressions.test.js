// Regression tests for the problems a review of the upload path found before
// the site was made public: files as pandas, R and spreadsheets write them,
// numbers too large to store, tiny or uniform data, and matching metadata.
// Each test is the smallest file that showed the problem.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { gzipSync } from 'node:zlib';
import { mulberry32, randn } from '../src/tsne.js';
import { checkDataset } from '../src/dataset.js';
import { defaultMinGenes } from '../src/preprocess.js';
import { sniff, columnNames, isNumberedHeader } from '../src/parsers/csv.js';
import { parseMatrixMarket } from '../src/parsers/mtx.js';
import { joinMetadata } from '../src/parsers/metadata.js';
import { isGzip, openText } from '../src/parsers/bytes.js';
import { ingest, inspect } from '../src/ingest.js';
import { rolesForOrientation, planFromForm, optionsFromForm } from '../src/uploadPlan.js';

const file = (name, text) => new File([text], name);

// What the upload panel does with files when nothing is touched: look,
// take the suggested plan and the first label (or k-means), load.
async function loadAsIs(files) {
  const inspection = await inspect(files);
  assert.deepEqual(inspection.problems, [], 'the look finds no problem');
  const { sniffed } = inspection;
  const roles = rolesForOrientation(sniffed, sniffed.orientation);
  const { plan, problems } = planFromForm({ delimiter: sniffed.delimiter, hasHeader: sniffed.hasHeader, orientation: sniffed.orientation, roles, missing: 'reject' });
  assert.deepEqual(problems, [], 'the suggested plan is complete');
  const options = optionsFromForm({ cap: 5000, seed: 42, sampling: 'uniform', labelChoice: '', kmeansK: 3 });
  return { sniffed, dataset: await ingest(files, plan, options, {}) };
}

// 60 cells x 6 principal components in three groups, as text.
const rng = mulberry32(9);
const PCS = Array.from({ length: 60 }, (_, i) => Array.from({ length: 6 }, (_, j) => ((j === i % 3 ? 4 : 0) + randn(rng)).toFixed(4)));
const BARCODES = PCS.map((_, i) => `AAACCTGAGC${String(i).padStart(4, '0')}-1`);

test('pandas: a header of column numbers is a header, and the index column is the id', async () => {
  // pd.DataFrame(pcs, index=barcodes).to_csv()
  const text = [',0,1,2,3,4,5', ...PCS.map((row, i) => `${BARCODES[i]},${row.join(',')}`)].join('\n') + '\n';
  const { sniffed, dataset } = await loadAsIs([file('pcs.csv', text)]);
  assert.equal(sniffed.hasHeader, true);
  assert.equal(dataset.n, 60, 'no extra cell made of the header');
  assert.equal(dataset.d, 6);
  assert.equal(dataset.cellIds[0], BARCODES[0]);
  // pd.DataFrame(pcs).to_csv(index=False)
  const bare = await loadAsIs([file('bare.csv', ['0,1,2,3,4,5', ...PCS.map((row) => row.join(','))].join('\n') + '\n')]);
  assert.equal(bare.dataset.n, 60);
  assert.equal(bare.dataset.d, 6);
});

test('pandas: a column that only numbers the rows is the id, not a measurement', async () => {
  const text = [',PC1,PC2,PC3,PC4,PC5,PC6', ...PCS.map((row, i) => `${i},${row.join(',')}`)].join('\n') + '\n';
  const { sniffed, dataset } = await loadAsIs([file('rangeindex.csv', text)]);
  assert.equal(sniffed.plan.idColumn, 0);
  assert.equal(dataset.d, 6);
  // Numeric ids that are not row numbers, under a name ids go by.
  const ids = await loadAsIs([file('ids.csv', ['cell,PC1,PC2,PC3,PC4,PC5,PC6', ...PCS.map((row, i) => `${1000 + 7 * i},${row.join(',')}`)].join('\n') + '\n')]);
  assert.equal(ids.dataset.d, 6);
  assert.equal(ids.dataset.cellIds[1], '1007');
});

test('a first line of plain numbers is still data, and its first column a measurement', async () => {
  const sniffed = await sniff(file('plain.csv', '1,2,3\n4,5,6\n7,8,9\n'));
  assert.equal(sniffed.hasHeader, false);
  assert.equal(sniffed.plan.idColumn, null);
  assert.equal(isNumberedHeader(['1', '2', '3'], [], Number), false);
  assert.equal(isNumberedHeader(['', '1', '2', '3'], [], Number), true);
  assert.equal(isNumberedHeader(['0', '1', '2'], [], Number), true);
  assert.equal(isNumberedHeader(['0', '1', '3'], [], Number), false);
  assert.equal(isNumberedHeader(['0', '1.5', '2'], [], Number), false);
});

test("R's write.table: a header with one name fewer than the lines", async () => {
  const text = ['PC1\tPC2\tPC3\tPC4\tPC5\tPC6', ...PCS.map((row, i) => `${BARCODES[i]}\t${row.join('\t')}`)].join('\n') + '\n';
  const { sniffed, dataset } = await loadAsIs([file('r.tsv', text)]);
  assert.deepEqual(sniffed.header, ['Column 1', 'PC1', 'PC2', 'PC3', 'PC4', 'PC5', 'PC6']);
  assert.equal(dataset.n, 60);
  assert.equal(dataset.d, 6);
  assert.equal(dataset.cellIds[0], BARCODES[0]);
  assert.deepEqual(columnNames(['a', '', 'c'], 3), ['a', 'Column 2', 'c']);
  assert.deepEqual(columnNames(null, 2), ['Column 1', 'Column 2']);
});

test('one stray non-number in a column of numbers stops the load at its line, instead of turning the column into labels', async () => {
  for (const stray of ['N/A', '-', 'inf']) {
    const text = ['cell,a,b,c,d', ...PCS.map((row, i) => `${BARCODES[i]},${row.slice(0, 4).map((v, j) => (i === 7 && j === 2 ? stray : v)).join(',')}`)].join('\n') + '\n';
    const sniffed = await sniff(file('stray.csv', text));
    assert.equal(sniffed.columns[3].type, 'numeric', `${stray}: column c is still numbers`);
    assert.deepEqual(sniffed.plan.labelColumns, [], `${stray}: no label column made of it`);
    const inspection = await inspect([file('stray.csv', text)]);
    const roles = rolesForOrientation(inspection.sniffed, 'cellsAsRows');
    const { plan } = planFromForm({ delimiter: ',', hasHeader: true, orientation: 'cellsAsRows', roles, missing: 'reject' });
    await assert.rejects(ingest([file('stray.csv', text)], plan, optionsFromForm({ cap: 5000, seed: 42, sampling: 'uniform', labelChoice: '', kmeansK: 3 }), {}),
      (error) => /stray\.csv, line 9/.test(error.message) && /column "c"/.test(error.message), stray);
  }
});

test('a label column whose header is blank gets a name, and loads', async () => {
  const text = ['cell,a,b,c,', ...PCS.map((row, i) => `${BARCODES[i]},${row.slice(0, 3).join(',')},t${i % 3}`)].join('\n') + '\n';
  const inspection = await inspect([file('blank.csv', text)]);
  const roles = rolesForOrientation(inspection.sniffed, 'cellsAsRows');
  const { plan } = planFromForm({ delimiter: ',', hasHeader: true, orientation: 'cellsAsRows', roles, missing: 'reject' });
  const dataset = await ingest([file('blank.csv', text)], plan, optionsFromForm({ cap: 5000, seed: 42, sampling: 'uniform', labelChoice: 'Column 5', kmeansK: 3 }), {});
  assert.equal(checkDataset(dataset), dataset);
  assert.deepEqual(dataset.labelColumns.map((column) => column.name), ['Column 5']);
});

test('a count larger than 32 bits can hold is refused, not wrapped around', async () => {
  const mtx = '%%MatrixMarket matrix coordinate integer general\n2 2 2\n1 1 5\n2 2 4294967296\n';
  await assert.rejects(parseMatrixMarket(file('matrix.mtx', mtx)), /larger than any count this page can hold/);
});

test('the gene threshold is at least 1, so no cell without counts reaches normalization', () => {
  assert.equal(defaultMinGenes(5), 1);
  assert.equal(defaultMinGenes(500), 50);
  assert.equal(defaultMinGenes(30000), 200);
});

test('a file named .gz that is not compressed is read as it is', async () => {
  const plain = file('table.csv.gz', 'a,b\n1,2\n');
  assert.equal(await isGzip(plain), false);
  const zipped = new File([gzipSync('a,b\n1,2\n')], 'table.csv');
  assert.equal(await isGzip(zipped), true);
  const { stream, gzip } = await openText(plain);
  assert.equal(gzip, false);
  const text = await new Response(stream).text();
  assert.equal(text, 'a,b\n1,2\n');
});

test("metadata: a cell's own barcode wins over the same sequence with another suffix", async () => {
  const barcodes = ['AAAC-1', 'CCCG-1', 'GGGT-1'];
  // The -2 lines come first; the data is well -1 only, and one sequence has no -1 line.
  const metadata = 'barcode,well\nAAAC-2,two\nCCCG-2,two\nAAAC-1,one\nCCCG-1,one\nGGGT-2,two\n';
  const join = await joinMetadata(barcodes, file('metadata.csv', metadata));
  const well = join.columns.find((column) => column.name === 'well');
  assert.deepEqual(Array.from(well.codes, (code) => well.categories[code]), ['one', 'one', 'two']);
  assert.equal(join.matched, 3);
});

test('data in which every cell is the same is refused with a reason', async () => {
  const text = ['cell,a,b,c', ...Array.from({ length: 40 }, (_, i) => `c${i},1,2,3`)].join('\n') + '\n';
  const inspection = await inspect([file('same.csv', text)]);
  const roles = rolesForOrientation(inspection.sniffed, 'cellsAsRows');
  const { plan } = planFromForm({ delimiter: ',', hasHeader: true, orientation: 'cellsAsRows', roles, missing: 'reject' });
  await assert.rejects(ingest([file('same.csv', text)], plan, optionsFromForm({ cap: 5000, seed: 42, sampling: 'uniform', labelChoice: '', kmeansK: 3 }), {}),
    /Every cell has the same values/);
});
