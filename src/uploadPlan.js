// The upload panel's logic without its DOM: what the form's controls are
// (declared as data, as the tabs' controls are in src/algorithms.js), and the
// pure functions that turn what the visitor chose into a plan for the parser
// and options for the pipeline, and numbers into the sentences the panel shows.
//
// src/upload.js builds the panel from these and calls them; nothing here
// touches the DOM, so everything is tested in Node (test/uploadPlan.test.js).

import { defaultPlan, DELIMITERS } from './parsers/csv.js';
import { memoryBudget, largestFit } from './limits.js';

/**********************************************
 *        Constants the panel shows           *
 **********************************************/

// How many cells are kept. The page's algorithms hold matrices of n x n
// numbers, so n is capped: 5,000 by default, 3,000 on a device that reports
// 4 GB of memory or less (navigator.deviceMemory, where the browser has it).
export const CAP = { min: 1000, max: 5000, step: 500, standard: 5000, lowMemory: 3000, lowMemoryGB: 4 };

// The value of the label picker's last option: no label column, cluster instead.
export const NO_LABELS = '';

// A label column with more categories than this gets a warning: it is
// probably an id or a measurement, and only 19 categories get their own color.
export const MANY_CATEGORIES = 50;

// What each column of a table can be.
export const ROLES = [
  { value: 'id', label: 'ID' },
  { value: 'feature', label: 'Feature' },
  { value: 'label', label: 'Label' },
  { value: 'ignore', label: 'Ignore' },
];

// The text next to each phase's progress bar (the phases are PHASES in src/ingest.js).
export const PHASE_LABELS = {
  reading: 'Reading the files',
  parsing: 'Parsing the numbers',
  subsampling: 'Keeping the chosen cells',
  qc: 'Removing empty cells and rare genes',
  normalizing: 'Normalizing',
  'selecting genes': 'Selecting variable genes',
  scaling: 'Scaling',
  pca: 'Principal components',
  clustering: 'Grouping cells (k-means)',
};

// The controls of the preview step, for a table. `kind` says how upload.js
// draws one: 'select' (a drop-down), 'checkbox', or 'choice' (radio buttons).
export const TABLE_CONTROLS = [
  { id: 'delimiter', kind: 'select', label: 'Delimiter', options: DELIMITERS.map(({ value, label }) => ({ value, label })) },
  { id: 'hasHeader', kind: 'checkbox', label: 'The first line holds the column names' },
  {
    id: 'orientation', kind: 'choice', label: 'Layout',
    options: [
      { value: 'cellsAsRows', label: 'Cells are rows' },
      { value: 'cellsAsColumns', label: 'Cells are columns' },
    ],
    hint: 'How to tell: a table with a line per cell usually has the cell names or barcodes down its first column, and a column per gene or measurement. A count matrix exported gene by gene is the other way round: gene names down the first column, barcodes across the top, and often about 20,000 lines.',
  },
  {
    id: 'missing', kind: 'select', label: 'A missing value in a number column',
    options: [
      { value: 'reject', label: 'Stop and tell me where' },
      { value: 'dropRows', label: 'Drop that line' },
      { value: 'zero', label: 'Read it as 0' },
    ],
  },
];

// The controls of the size step.
export const SIZE_CONTROLS = [
  { id: 'cap', kind: 'range', label: 'Keep at most this many cells', min: CAP.min, max: CAP.max, step: CAP.step },
  {
    id: 'sampling', kind: 'choice', label: 'If there are more, choose them',
    options: [
      { value: 'stratified', label: 'In proportion to the chosen label' },
      { value: 'uniform', label: 'Uniformly at random' },
    ],
  },
  { id: 'seed', kind: 'number', label: 'Seed (the same seed keeps the same cells)', min: 0, max: 99999, step: 1 },
];

// The files a visitor can download to try the upload with. Paths are
// relative to index.html.
export const SAMPLE_FILES = [
  {
    title: 'A 10x folder (300 cells): download all four, then choose them together',
    files: ['matrix.mtx.gz', 'features.tsv.gz', 'barcodes.tsv.gz', 'metadata.csv'].map((name) => ({ name, url: `test/fixtures/tiny_10x/${name}` })),
  },
  {
    title: 'One table',
    files: [
      { name: 'tiny_counts.csv', url: 'test/fixtures/tiny_counts.csv', note: 'counts of 500 genes' },
      { name: 'tiny_numeric.csv', url: 'test/fixtures/tiny_numeric.csv', note: '20 principal components' },
    ],
  },
];

const count = (value) => value.toLocaleString('en-US');

/**********************************************
 *                The cap                     *
 **********************************************/

// defaultCap(deviceMemory)
// What it is for: the cap the panel starts with.
// Input:  navigator.deviceMemory: the device's memory in GB, rounded by the
//         browser to 0.25, 0.5, 1, 2, 4 or 8; undefined in browsers that do
//         not report it (Firefox, Safari).
// Output: 3,000 for 4 GB or less, otherwise 5,000.
export function defaultCap(deviceMemory) {
  return typeof deviceMemory === 'number' && deviceMemory <= CAP.lowMemoryGB ? CAP.lowMemory : CAP.standard;
}

// capText(cells, cap, exact)
// What it is for: the sentence of the size step.
// Input:  cells = how many cells the files hold, or null if not known yet;
//         cap   = the most that will be kept;
//         exact = false if `cells` is an estimate (a table whose lines have
//                 not all been counted).
// Output: "4,912 cells: under the 5,000 cap, all kept"
//         "48,300 cells: will keep 5,000"
//         "About 12,000 cells: will keep 5,000"
export function capText(cells, cap, exact = true) {
  if (cells === null || cells === undefined) return `The number of cells is not known yet: at most ${count(cap)} will be kept.`;
  const many = `${exact ? '' : 'About '}${count(cells)} cell${cells === 1 ? '' : 's'}`;
  if (cells > cap) return `${many}: will keep ${count(cap)}`;
  return `${many}: ${cells === cap ? 'exactly' : 'under'} the ${count(cap)} cap, all kept`;
}


// capWarning(cap, deviceMemory)
// What it is for: says, before anything is loaded, that the chosen number of
//   cells will not fit in memory on this device (the tabs would each refuse
//   to run; see memoryProblem in src/limits.js).
// Output: null if runs on `cap` cells fit, else a sentence for the size step.
export function capWarning(cap, deviceMemory) {
  const fits = largestFit(memoryBudget(deviceMemory));
  if (cap <= fits) return null;
  return `This device reports little memory: with more than ${count(fits)} cells the tabs will refuse to run. Keep at most ${count(Math.floor(fits / CAP.step) * CAP.step)}.`;
}


/**********************************************
 *         Column roles and the plan          *
 **********************************************/

// rolesFromPlan(plan, nColumns)
// What it is for: a plan (src/parsers/csv.js) as one role per column, which
//   is how the preview shows it.
// Output: string[nColumns] of 'id' | 'feature' | 'label' | 'ignore'.
// Cost:   O(columns).
export function rolesFromPlan(plan, nColumns) {
  const roles = new Array(nColumns).fill('ignore');
  for (const column of plan.featureColumns) roles[column] = 'feature';
  for (const column of plan.labelColumns) roles[column] = 'label';
  if (plan.idColumn !== null && plan.idColumn !== undefined) roles[plan.idColumn] = 'id';
  return roles;
}

// rolesForOrientation(sniffed, orientation)
// What it is for: the roles the panel starts from when the visitor switches
//   between "cells are rows" and "cells are columns": what defaultPlan
//   suggests for that layout.
// Input:  sniffed = sniff()'s result; orientation = the layout chosen.
// Output: as rolesFromPlan.
export function rolesForOrientation(sniffed, orientation) {
  return rolesFromPlan(defaultPlan({ ...sniffed, orientation }), sniffed.nColumns);
}

// planFromForm({ delimiter, hasHeader, orientation, roles, missing })
// What it is for: the plan parseCsv follows, from what the form holds.
// Rules:  the first column marked ID is the id (any further ones are
//   ignored: a table has one name per line); with cells as columns there are
//   no label columns (a label belongs to a cell, which is a column there),
//   so columns marked Label are ignored too.
// Output: { plan, problems: string[] }. problems lists what stops the load
//   ("No column is marked as Feature"); the plan is returned either way.
// Cost:   O(columns).
export function planFromForm({ delimiter, hasHeader, orientation, roles, missing }) {
  const byColumns = orientation === 'cellsAsColumns';
  const featureColumns = [];
  const labelColumns = [];
  let idColumn = null;
  roles.forEach((role, column) => {
    if (role === 'feature') featureColumns.push(column);
    else if (role === 'label' && !byColumns) labelColumns.push(column);
    else if (role === 'id' && idColumn === null) idColumn = column;
  });
  const problems = [];
  if (featureColumns.length === 0) problems.push('No column is marked as Feature: at least one column must hold numbers.');
  else if (featureColumns.length < 2 && !byColumns) problems.push('Only one column is marked as Feature: a picture needs at least two columns of numbers.');
  return { plan: { delimiter, hasHeader, orientation, idColumn, featureColumns, labelColumns, missing }, problems };
}

// editableColumns(sniffed, roles, limit)
// What it is for: which columns get a role drop-down in the preview. A count
//   matrix has thousands of columns, and nearly all of them are plain
//   features: listing them one by one would help nobody.
// Rule:   a table with at most `limit` columns lists them all. A wider one
//   lists the columns that are not ordinary number columns: those whose role
//   is not 'feature', and those that hold text. At most `limit` are listed.
// Output: { columns: number[], unlisted: number } where unlisted counts the
//   columns that are not listed (all of them features left as they are).
export function editableColumns(sniffed, roles, limit = 24) {
  const all = sniffed.columns.map((column) => column.index);
  if (all.length <= limit) return { columns: all, unlisted: 0 };
  const special = all.filter((index) => roles[index] !== 'feature' || sniffed.columns[index].type === 'text').slice(0, limit);
  return { columns: special, unlisted: all.length - special.length };
}

// previewColumns(nColumns, head, tail)
// What it is for: which columns the preview table shows. A wide table shows
//   its first few and its last few, with a gap between them.
// Output: { shown: number[], hidden: number }.
export function previewColumns(nColumns, head = 6, tail = 2) {
  if (nColumns <= head + tail + 1) return { shown: Array.from({ length: nColumns }, (_, c) => c), hidden: 0 };
  const shown = [];
  for (let c = 0; c < head; c++) shown.push(c);
  for (let c = nColumns - tail; c < nColumns; c++) shown.push(c);
  return { shown, hidden: nColumns - head - tail };
}


/**********************************************
 *                 Labels                     *
 **********************************************/

// labelSummary(label)
// What it is for: one line of the label picker.
// Input:  one entry of inspect()'s `labels` (src/ingest.js):
//         { name, categories, largest: [{ name, count }], sampled }.
// Output: { text, warning }.
//         text:    "8 categories: CD4 T cells (96), CD14+ Monocytes (54), ..."
//                  (for a table: "... in the first 10 lines")
//         warning: null, or what is wrong with using this column (too many categories).
export function labelSummary(label) {
  const largest = label.largest.map((entry) => `${entry.name} (${count(entry.count)})`).join(', ');
  const more = label.categories > label.largest.length ? ', ...' : '';
  const where = label.sampled ? ' in the first lines' : '';
  const text = `${count(label.categories)} categor${label.categories === 1 ? 'y' : 'ies'}${where}: ${largest}${more}`;
  const warning = label.categories > MANY_CATEGORIES
    ? `More than ${MANY_CATEGORIES} categories: this looks like a name or a measurement, not a grouping. Only the 19 largest would get a color of their own.`
    : null;
  return { text, warning };
}

// optionsFromForm({ cap, seed, sampling, labelChoice, kmeansK })
// What it is for: the options of ingest() (src/ingest.js) from the form.
// Input:  labelChoice = the name of the label column to color by, or
//           NO_LABELS to group the cells with k-means instead;
//         sampling = 'stratified' | 'uniform'.
// Output: { cap, seed, stratify, labelColumn, cluster, kmeansK }.
//         Stratifying needs a label column, so it is off when there is none.
export function optionsFromForm({ cap, seed, sampling, labelChoice, kmeansK }) {
  const clamp = (value, low, high, fallback) => (Number.isFinite(value) ? Math.min(high, Math.max(low, Math.round(value))) : fallback);
  const cluster = labelChoice === NO_LABELS;
  return {
    cap: clamp(cap, CAP.min, CAP.max, CAP.standard),
    seed: clamp(seed, 0, 0xffffffff, 42),
    stratify: sampling === 'stratified' && !cluster,
    labelColumn: cluster ? null : labelChoice,
    cluster,
    kmeansK: clamp(kmeansK, 2, 20, 8),
  };
}
