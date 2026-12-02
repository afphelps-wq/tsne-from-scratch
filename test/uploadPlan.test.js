// src/uploadPlan.js: the upload panel's controls as data, and the pure
// functions between the form and the pipeline. (The panel's DOM is checked in
// a real browser by the end-to-end tests.)

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, existsSync } from 'node:fs';
import { sniff, parseCsv, DELIMITERS } from '../src/parsers/csv.js';
import { PHASES, DEFAULT_OPTIONS, inspect } from '../src/ingest.js';
import {
  CAP, NO_LABELS, MANY_CATEGORIES, ROLES, PHASE_LABELS, TABLE_CONTROLS, SIZE_CONTROLS, SAMPLE_FILES,
  defaultCap, capText, capWarning, rolesFromPlan, rolesForOrientation, planFromForm, editableColumns, previewColumns,
  labelSummary, optionsFromForm,
} from '../src/uploadPlan.js';
import { describeDataset } from '../src/dataset.js';

const repoFile = (path) => new URL(`../${path}`, import.meta.url);
const fixture = (path, name = path.split('/').pop()) => new File([readFileSync(repoFile(`test/fixtures/${path}`))], name);
const isText = (value) => typeof value === 'string' && value.trim().length > 0;

test('the cap: 5,000 by default, 3,000 on a device with 4 GB or less', () => {
  assert.deepEqual(CAP, { min: 1000, max: 5000, step: 500, standard: 5000, lowMemory: 3000, lowMemoryGB: 4 });
  assert.equal(defaultCap(8), 5000);
  assert.equal(defaultCap(4), 3000);
  assert.equal(defaultCap(2), 3000);
  assert.equal(defaultCap(0.5), 3000);
  assert.equal(defaultCap(undefined), 5000, 'a browser that does not report its memory gets the standard cap');
  assert.equal(CAP.standard, DEFAULT_OPTIONS.cap, "the panel's default is the pipeline's");
});

test('capText says how many cells there are and how many will be kept', () => {
  assert.equal(capText(4912, 5000), '4,912 cells: under the 5,000 cap, all kept');
  assert.equal(capText(48300, 5000), '48,300 cells: will keep 5,000');
  assert.equal(capText(5000, 5000), '5,000 cells: exactly the 5,000 cap, all kept');
  assert.equal(capText(5001, 5000), '5,001 cells: will keep 5,000');
  assert.equal(capText(12000, 3000, false), 'About 12,000 cells: will keep 3,000');
  assert.equal(capText(300, 1000, false), 'About 300 cells: under the 1,000 cap, all kept');
  assert.equal(capText(1, 5000), '1 cell: under the 5,000 cap, all kept');
  assert.equal(capText(null, 5000), 'The number of cells is not known yet: at most 5,000 will be kept.');
});

test('capWarning: said in the size step when the chosen number of cells will not fit on the device', () => {
  assert.equal(capWarning(5000, 8), null, 'the standard budget fits 6,200 cells');
  assert.equal(capWarning(5000, undefined), null);
  assert.equal(capWarning(3000, 4), null, 'the cap a low-memory device starts with fits');
  assert.equal(capWarning(4000, 2), null);
  assert.equal(capWarning(4500, 2), 'This device reports little memory: with more than 4,400 cells the tabs will refuse to run. Keep at most 4,000.');
  assert.match(capWarning(5000, 4), /Keep at most 4,000\.$/);
});

test('the controls are declared as data: ids, labels, options and ranges that make sense', () => {
  for (const control of [...TABLE_CONTROLS, ...SIZE_CONTROLS]) {
    const where = `control "${control.id}"`;
    assert.ok(isText(control.id) && isText(control.label), `${where}: id and label`);
    assert.ok(['select', 'checkbox', 'choice', 'range', 'number'].includes(control.kind), `${where}: kind`);
    if (control.kind === 'select' || control.kind === 'choice') {
      assert.ok(control.options.length >= 2, `${where}: options`);
      assert.ok(control.options.every((option) => typeof option.value === 'string' && isText(option.label)), `${where}: option value and label`);
      assert.equal(new Set(control.options.map((option) => option.value)).size, control.options.length, `${where}: values differ`);
    }
    if (control.kind === 'range' || control.kind === 'number') {
      assert.ok(control.min < control.max && control.step > 0, `${where}: min, max and step`);
    }
    if ('hint' in control) assert.ok(isText(control.hint), `${where}: hint`);
  }
  const ids = [...TABLE_CONTROLS, ...SIZE_CONTROLS].map((control) => control.id);
  assert.equal(new Set(ids).size, ids.length, 'no id twice');
  assert.deepEqual(TABLE_CONTROLS.map((control) => control.id), ['delimiter', 'hasHeader', 'orientation', 'missing']);
  assert.deepEqual(SIZE_CONTROLS.map((control) => control.id), ['cap', 'sampling', 'seed']);
  // The delimiter choices are the parser's; the missing-value choices are the plan's.
  assert.deepEqual(TABLE_CONTROLS[0].options.map((option) => option.value), DELIMITERS.map((entry) => entry.value));
  assert.deepEqual(TABLE_CONTROLS[3].options.map((option) => option.value), ['reject', 'dropRows', 'zero']);
  assert.deepEqual(ROLES.map((role) => role.value), ['id', 'feature', 'label', 'ignore']);
  const cap = SIZE_CONTROLS[0];
  assert.deepEqual([cap.min, cap.max, cap.step], [1000, 5000, 500]);
});

test('every phase the pipeline can report has a label for its progress bar', () => {
  for (const phase of PHASES) assert.ok(isText(PHASE_LABELS[phase]), `no label for phase "${phase}"`);
  assert.deepEqual(Object.keys(PHASE_LABELS), PHASES);
});

test('the sample files the panel links to exist', () => {
  const urls = SAMPLE_FILES.flatMap((group) => group.files.map((file) => file.url));
  assert.ok(urls.includes('test/fixtures/tiny_10x/matrix.mtx.gz') && urls.includes('test/fixtures/tiny_counts.csv'));
  for (const group of SAMPLE_FILES) {
    assert.ok(isText(group.title));
    for (const file of group.files) {
      assert.ok(existsSync(repoFile(file.url)), `${file.url} does not exist`);
      assert.equal(file.url.split('/').pop(), file.name);
    }
  }
});

test('roles and plan are two views of the same thing', async () => {
  const sniffed = await sniff(fixture('tiny_numeric.csv'));
  const roles = rolesFromPlan(sniffed.plan, sniffed.nColumns);
  assert.equal(roles.length, 22);
  assert.equal(roles[0], 'id');
  assert.ok(roles.slice(1, 21).every((role) => role === 'feature'));
  assert.equal(roles[21], 'label');
  const { plan, problems } = planFromForm({ delimiter: sniffed.delimiter, hasHeader: sniffed.hasHeader, orientation: sniffed.orientation, roles, missing: 'reject' });
  assert.deepEqual(problems, []);
  assert.deepEqual(plan, sniffed.plan, 'unchanged roles give the suggested plan back');
});

test('planFromForm follows what the visitor changed, and the parser accepts the result', async () => {
  const file = fixture('tiny_numeric.csv');
  const sniffed = await sniff(file);
  const roles = rolesFromPlan(sniffed.plan, sniffed.nColumns);
  roles[5] = 'ignore';                        // leave PC5 out
  roles[20] = 'label';                        // make PC20 a label (silly, but allowed)
  roles[3] = 'id';                            // a second id: the first one stays the id
  const { plan, problems } = planFromForm({ delimiter: ',', hasHeader: true, orientation: 'cellsAsRows', roles, missing: 'zero' });
  assert.deepEqual(problems, []);
  assert.equal(plan.idColumn, 0);
  assert.equal(plan.featureColumns.length, 17);
  assert.ok(!plan.featureColumns.includes(5) && !plan.featureColumns.includes(3) && !plan.featureColumns.includes(20));
  assert.deepEqual(plan.labelColumns, [20, 21]);
  assert.equal(plan.missing, 'zero');
  const parsed = await parseCsv(file, plan);
  assert.equal(parsed.d, 17);
  assert.deepEqual(parsed.labels.map((label) => label.name), ['PC20', 'cell_type']);
});

test('planFromForm reports a form that cannot be loaded', () => {
  const base = { delimiter: ',', hasHeader: true, orientation: 'cellsAsRows', missing: 'reject' };
  assert.match(planFromForm({ ...base, roles: ['id', 'label', 'ignore'] }).problems[0], /No column is marked as Feature/);
  assert.match(planFromForm({ ...base, roles: ['id', 'feature', 'label'] }).problems[0], /Only one column is marked as Feature/);
  assert.deepEqual(planFromForm({ ...base, roles: ['id', 'feature', 'feature'] }).problems, []);
  // With cells as columns one "feature" column is one cell, which is too few
  // cells but not a problem of the plan; and labels do not apply.
  const byColumns = planFromForm({ ...base, orientation: 'cellsAsColumns', roles: ['id', 'feature', 'label', 'feature'] });
  assert.deepEqual(byColumns.problems, []);
  assert.deepEqual(byColumns.plan.labelColumns, []);
  assert.deepEqual(byColumns.plan.featureColumns, [1, 3]);
});

test('switching the layout gives the roles that layout suggests', async () => {
  const sniffed = await sniff(new File(['gene,c1,c2,c3\nA,1,2,3\nB,4,5,6\n'], 'small.csv'));
  assert.deepEqual(rolesForOrientation(sniffed, 'cellsAsRows'), ['id', 'feature', 'feature', 'feature']);
  assert.deepEqual(rolesForOrientation(sniffed, 'cellsAsColumns'), ['id', 'feature', 'feature', 'feature']);
  // A table with a label column: the label only exists with cells as rows.
  const labelled = await sniff(new File(['cell,x,y,kind\nc1,1,2,a\nc2,3,4,b\nc3,5,6,a\n'], 'l.csv'));
  assert.deepEqual(rolesForOrientation(labelled, 'cellsAsRows'), ['id', 'feature', 'feature', 'label']);
  assert.deepEqual(rolesForOrientation(labelled, 'cellsAsColumns'), ['id', 'feature', 'feature', 'feature']);
});

test('a narrow table lists every column for editing; a wide one only the columns that are not plain features', async () => {
  const narrow = await sniff(fixture('tiny_numeric.csv'));
  const narrowRoles = rolesFromPlan(narrow.plan, narrow.nColumns);
  assert.deepEqual(editableColumns(narrow, narrowRoles), { columns: Array.from({ length: 22 }, (_, c) => c), unlisted: 0 });

  const wide = await sniff(fixture('tiny_counts.csv'));
  const wideRoles = rolesFromPlan(wide.plan, wide.nColumns);
  assert.deepEqual(editableColumns(wide, wideRoles), { columns: [0, 501], unlisted: 500 }, 'the barcode and the cell type; 500 gene columns stay features');
  // A column the visitor set to Ignore shows up, so that it can be set back.
  wideRoles[7] = 'ignore';
  assert.deepEqual(editableColumns(wide, wideRoles).columns, [0, 7, 501]);
});

test('the preview table shows a wide table as its first and last columns', () => {
  assert.deepEqual(previewColumns(5), { shown: [0, 1, 2, 3, 4], hidden: 0 });
  assert.deepEqual(previewColumns(9), { shown: [0, 1, 2, 3, 4, 5, 6, 7, 8], hidden: 0 }, 'one hidden column would save nothing');
  assert.deepEqual(previewColumns(502), { shown: [0, 1, 2, 3, 4, 5, 500, 501], hidden: 494 });
  assert.deepEqual(previewColumns(20, 3, 1), { shown: [0, 1, 2, 19], hidden: 16 });
});

test('labelSummary: the categories of a candidate label column, and a warning for too many', async () => {
  const look = await inspect([fixture('tiny_10x/matrix.mtx.gz'), fixture('tiny_10x/features.tsv.gz'), fixture('tiny_10x/barcodes.tsv.gz'), fixture('tiny_10x/metadata.csv')]);
  const { text, warning } = labelSummary(look.labels[0]);
  assert.match(text, /^8 categories: [^,]+ \(\d+\), [^,]+ \(\d+\), [^,]+ \(\d+\), [^,]+ \(\d+\), [^,]+ \(\d+\), \.\.\.$/);
  assert.equal(warning, null);

  assert.deepEqual(labelSummary({ name: 'kind', categories: 2, largest: [{ name: 'a', count: 1200 }, { name: 'b', count: 3 }], sampled: true }),
    { text: '2 categories in the first lines: a (1,200), b (3)', warning: null });
  assert.equal(labelSummary({ name: 'one', categories: 1, largest: [{ name: 'x', count: 5 }], sampled: false }).text, '1 category: x (5)');
  const many = labelSummary({ name: 'barcode', categories: MANY_CATEGORIES + 1, largest: [{ name: 'AAAC', count: 1 }], sampled: false });
  assert.match(many.warning, /^More than 50 categories: this looks like a name or a measurement, not a grouping\. Only the 19 largest/);
  assert.equal(labelSummary({ name: 'ok', categories: MANY_CATEGORIES, largest: [], sampled: false }).warning, null);
});

test('optionsFromForm: the pipeline options, clamped to what the page allows', () => {
  assert.deepEqual(optionsFromForm({ cap: 3000, seed: 7, sampling: 'stratified', labelChoice: 'cell_type', kmeansK: 8 }),
    { cap: 3000, seed: 7, stratify: true, labelColumn: 'cell_type', cluster: false, kmeansK: 8 });
  assert.deepEqual(optionsFromForm({ cap: 5000, seed: 42, sampling: 'uniform', labelChoice: 'batch', kmeansK: 8 }),
    { cap: 5000, seed: 42, stratify: false, labelColumn: 'batch', cluster: false, kmeansK: 8 });
  // No labels: cluster instead, and there is nothing to stratify by.
  assert.deepEqual(optionsFromForm({ cap: 5000, seed: 42, sampling: 'stratified', labelChoice: NO_LABELS, kmeansK: 12 }),
    { cap: 5000, seed: 42, stratify: false, labelColumn: null, cluster: true, kmeansK: 12 });
  // Out of range, or not a number.
  const clamped = optionsFromForm({ cap: 90000, seed: -3, sampling: 'uniform', labelChoice: NO_LABELS, kmeansK: 500 });
  assert.deepEqual([clamped.cap, clamped.seed, clamped.kmeansK], [5000, 0, 20]);
  const blank = optionsFromForm({ cap: NaN, seed: NaN, sampling: 'uniform', labelChoice: NO_LABELS, kmeansK: NaN });
  assert.deepEqual([blank.cap, blank.seed, blank.kmeansK], [5000, 42, 8]);
  assert.equal(optionsFromForm({ cap: 200, seed: 1, sampling: 'uniform', labelChoice: 'x', kmeansK: 1 }).cap, 1000);
  // Every option it sets is one the pipeline knows.
  for (const key of Object.keys(clamped)) assert.ok(key in DEFAULT_OPTIONS, `ingest has no option "${key}"`);
});

test('describeDataset: the text of the dataset bar', () => {
  assert.deepEqual(describeDataset({ name: 'PBMC3k', n: 2638, source: 'builtin' }), { title: 'PBMC3k', detail: '(2,638 cells, built-in)' });
  assert.deepEqual(describeDataset({ name: 'tiny_counts', n: 300, source: 'upload' }), { title: 'tiny_counts', detail: '(300 cells, your data)' });
  // index.html starts with the built-in dataset's text, so the page does not jump when main.js fills it in.
  const html = readFileSync(repoFile('index.html'), 'utf8');
  assert.ok(html.includes('<strong class="dataset-title">PBMC3k</strong> <span class="dataset-detail">(2,638 cells, built-in)</span>'), 'the dataset bar in index.html must read "PBMC3k (2,638 cells, built-in)"');
});
