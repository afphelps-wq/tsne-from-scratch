// From a visitor's files to a Dataset (src/dataset.js): the whole pipeline,
// as one async function with no DOM and no worker in it, so that it runs in
// src/ingestWorker.js on the page and directly in Node for the tests
// (test/ingest.test.js).
//
//   const dataset = await ingest(files, plan, options, { status, checkpoint, signal });
//
// The phases, in the order they are reported:
//
//   'reading'          the small files of a 10x folder and its metadata, or the
//                      first pass over a table (count the lines, read the labels)
//   'parsing'          the matrix, or the second pass over a table (the numbers)
//   'subsampling'      the kept cells' matrix is assembled
//   'qc'               cells with too few genes and genes in too few cells are removed
//   'normalizing'      counts per 10,000, then log(1 + x)
//   'selecting genes'  the 2,000 most variable genes
//   'scaling'          mean 0, variance 1, clipped at 10
//   'pca'              50 principal components
//   'clustering'       only when the data came with no labels: k-means on the components
//
// A table of numbers that are not counts skips 'qc' to 'scaling' (there is
// nothing to normalize) and goes straight to 'pca'.
//
// Which cells are kept is decided BEFORE the big file is parsed, as soon as
// the number of cells (and their labels, if any) is known: the entries of
// cells outside the subsample are then never stored. 'subsampling' is the
// phase after parsing in which that choice is recorded in the notes and the
// kept cells' matrix is put together.
//
// What the Dataset holds for the tabs:
//   pca     the principal components (or, for a numeric table with at most 50
//           columns, its own columns, centered);
//   counts  on the counts path, the RAW counts of the selected genes only,
//           most variable first, with genes = { genes, librarySize, hvgRank:
//           0 .. G - 1 }: exactly what data/counts2000.bin and
//           data/genes2000.json are for the built-in data, so ZIFA reads an
//           upload the way it reads PBMC3k. A numeric table has no counts,
//           and the ZIFA tab says so.
//   notes   everything that was done to the data, in sentences.

import { checkDataset } from './dataset.js';
import { foldCategories } from './palette.js';
import {
  csrFromTriplets, csrFromDense, csrSelectColumns, qcFilter, defaultMinGenes, normalizeLog1p, selectGenes,
  scaleDense, createRandomizedPCA, choosePowerIters, centerColumns, looksLikeCounts, subsample, describeSubsample,
  countCategories, kmeans, MAX_COLUMNS,
} from './preprocess.js';
import { ParseError, nameOf } from './parsers/bytes.js';
import { load10x, parseBarcodes, parseFeatures } from './parsers/mtx.js';
import { sniff, parseCsv } from './parsers/csv.js';
import { joinMetadata, describeJoin } from './parsers/metadata.js';
import { recognizeFiles } from './parsers/files.js';

// The phases a load can report, in order. The upload panel draws one
// progress bar for each (src/main.js).
export const PHASES = ['reading', 'parsing', 'subsampling', 'qc', 'normalizing', 'selecting genes', 'scaling', 'pca', 'clustering'];

// What a load does when the visitor changes nothing.
export const DEFAULT_OPTIONS = {
  cap: 5000,              // the most cells kept
  seed: 42,               // for subsampling, PCA and k-means
  stratify: true,         // subsample in proportion to the chosen label column, when there is one
  labelColumn: null,      // the name of the label column to color (and stratify) by; null = the first
  cluster: false,         // true = group the cells by k-means even if the data has labels, and color by that
  kmeansK: 8,             // groups to make when the data has no labels, or when `cluster` is set
  nTopGenes: 2000,        // highly variable genes kept
  nComponents: MAX_COLUMNS,   // principal components kept (50)
  minGenesPerCell: null,  // null = defaultMinGenes(number of genes): 200 for a whole transcriptome
  minCellsPerGene: 3,
  name: null,             // the dataset's name; null = made from the file name
};

// The page needs at least this many cells: fewer cannot fill the smallest
// neighborhood the tabs work with (a t-SNE perplexity of 5 needs 16 cells,
// scoring at k = 10 needs 22).
export const MIN_CELLS = 30;

// Thrown inside ingest() to unwind when the load was cancelled. Never leaves it.
class Cancelled extends Error {}

/**********************************************
 *                 inspect                    *
 **********************************************/

// inspect(files)
// What it is for: a quick look at a selection BEFORE loading it, for the
//   upload panel: what was recognized, how big it is, and which columns
//   could color the cells. Reads only small things: the names, the start of
//   a table, and for a 10x folder the barcodes, features and metadata files
//   (never the matrix).
// Input:  files = array of File.
//         overrides = { delimiter, hasHeader } for a table, when the visitor
//           corrected the guess (passed on to sniff()).
// Output: a promise of
//   { kind: '10x' | 'table' | 'none',
//     problems: string[],        why this cannot be loaded as it is (empty if it can)
//     warnings: string[],
//     files: [{ name, text }],   one line per file: what it was recognized as
//     cells,                     number of cells (for a table: an estimate, or null)
//     cellsExact,                false if `cells` is an estimate
//     sniffed,                   sniff()'s result, for a table (else null)
//     labels: [{ name, categories, largest: [{ name, count }], sampled }],
//                                the candidate label columns: how many
//                                categories each has and its 5 largest.
//                                sampled = true if counted on the sniffed rows only
//     metadata }                 { barcodeColumn, matched, unmatched, skipped } for a 10x folder with one
//   It does not throw for a file it cannot read: the message goes in `problems`.
// Cost:   the small files once; at most 16 MB of a table.
export async function inspect(files, overrides = {}) {
  const found = recognizeFiles(files);
  const result = {
    kind: found.kind, problems: found.problems.slice(), warnings: found.warnings.slice(), files: [],
    cells: null, cellsExact: false, sniffed: null, labels: [], metadata: null,
  };
  const count = (value) => value.toLocaleString('en-US');
  try {
    if (found.kind === '10x') {
      if (found.matrix) result.files.push({ name: found.matrix.name, text: '10x counts' });
      let barcodes = null;
      if (found.barcodes) {
        barcodes = await parseBarcodes(found.barcodes);
        result.cells = barcodes.length;
        result.cellsExact = true;
        result.files.push({ name: found.barcodes.name, text: `${count(barcodes.length)} cells` });
      }
      if (found.features) {
        const features = await parseFeatures(found.features);
        const left = features.dropped.total > 0 ? ` (and ${count(features.dropped.total)} other features, left out)` : '';
        result.files.push({ name: found.features.name, text: `${count(features.ids.length)} genes${left}` });
      }
      if (found.metadata && barcodes) {
        const join = await joinMetadata(barcodes, found.metadata);
        result.metadata = { barcodeColumn: join.barcodeColumn, matched: join.matched, unmatched: join.unmatched, skipped: join.skipped };
        result.files.push({ name: found.metadata.name, text: `will be joined on "${join.barcodeColumn}" (${count(join.matched)} of ${count(barcodes.length)} cells matched)` });
        result.labels = join.columns.map((column) => summarizeLabel(column.name, column.codes, column.categories, false));
      } else if (found.metadata) {
        result.files.push({ name: found.metadata.name, text: 'metadata (needs the barcodes file to be joined)' });
      }
    } else if (found.kind === 'table') {
      const sniffed = await sniff(found.table, overrides);
      result.sniffed = sniffed;
      const byColumns = sniffed.orientation === 'cellsAsColumns';
      result.cells = byColumns ? sniffed.plan.featureColumns.length : sniffed.estimatedRows;
      result.cellsExact = byColumns || sniffed.complete;
      result.files.push({ name: found.table.name, text: `a table with ${count(sniffed.nColumns)} columns` });
      result.labels = labelsOfSniff(sniffed, sniffed.plan.labelColumns);
    }
    for (const file of found.ignored) result.files.push({ name: file.name, text: 'not used' });
  } catch (error) {
    if (!(error instanceof ParseError)) throw error;
    result.problems.push(error.message);
  }
  return result;
}

// What the label picker shows for one candidate column.
function summarizeLabel(name, codes, categories, sampled) {
  const sizes = new Int32Array(categories.length);
  for (let i = 0; i < codes.length; i++) sizes[codes[i]] += 1;
  const order = Array.from(categories, (_, c) => c).filter((c) => sizes[c] > 0).sort((a, b) => sizes[b] - sizes[a]);
  return { name, categories: order.length, largest: order.slice(0, 5).map((c) => ({ name: categories[c], count: sizes[c] })), sampled };
}

// labelsOfSniff(sniffed, columns)
// What it is for: the same summary for columns of a table, counted on the
//   rows the sniffer sampled (the whole table has not been read yet).
// Input:  sniffed = sniff()'s result; columns = the column indexes to summarize.
// Output: as the `labels` of inspect().
export function labelsOfSniff(sniffed, columns) {
  return columns.map((index) => {
    const seen = new Map();
    const codes = new Int32Array(sniffed.rows.length);
    sniffed.rows.forEach((row, r) => {
      if (!seen.has(row[index])) seen.set(row[index], seen.size);
      codes[r] = seen.get(row[index]);
    });
    const summary = summarizeLabel(sniffed.header[index], codes, Array.from(seen.keys()), true);
    summary.categories = sniffed.columns[index].distinct;        // over every sampled row, not only the ten previewed
    return summary;
  });
}


/**********************************************
 *                  ingest                    *
 **********************************************/

// ingest(files, plan, options, hooks)
// What it is for: reads a selection of files and returns the Dataset the
//   tabs work on. See the top of this file for the steps.
// Input:  files   = array of File: the three 10x files (plus, optionally, a
//                   metadata table), or one table.
//         plan    = for a table: the plan parseCsv follows (sniff().plan,
//                   possibly edited). For a 10x folder: ignored (pass null).
//         options = any of DEFAULT_OPTIONS; what is left out takes the default.
//         hooks   = { status(phase, progress), checkpoint(), signal }, all optional.
//                   status is called at the start of every phase (progress
//                   null) and during the long ones (progress 0..1).
//                   checkpoint is awaited between steps; resolving to false
//                   cancels the load. signal is an AbortSignal that cancels
//                   it while a file is being read.
// Output: a promise of the Dataset (checked by checkDataset), or of null if
//   the load was cancelled. Nothing is kept anywhere else: a cancelled load
//   leaves no state behind.
//   Rejects with a ParseError (a problem in a file) or an Error (a problem
//   with the data, such as too few cells) whose message is for the visitor.
// Cost:   reading the files (see the parsers), then O(nnz + n g) for the
//   counts steps and O(n g l q) for the PCA: about 7 s after parsing for
//   5,000 cells. Peak memory is estimated and reported in the notes.
export async function ingest(files, plan = null, options = {}, hooks = {}) {
  const settings = { ...DEFAULT_OPTIONS, ...options };
  const context = {
    settings,
    notes: [],
    fallbacks: [],                       // functions that are stubs (again) and whose stand-in was used
    memory: createMemoryMeter(),
    status: (phase, progress = null) => { if (hooks.status) hooks.status(phase, progress); },
    signal: hooks.signal || null,
    // Between steps: let the caller cancel.
    alive: async () => {
      if (hooks.signal && hooks.signal.aborted) throw new Cancelled();
      if (hooks.checkpoint && !(await hooks.checkpoint())) throw new Cancelled();
    },
  };
  try {
    const found = recognizeFiles(files);
    if (found.problems.length > 0) throw new Error(found.problems.join(' '));
    const loaded = found.kind === '10x' ? await read10x(found, context) : await readTable(found.table, plan, context);
    await context.alive();
    const reduced = loaded.counts ? await countsToPca(loaded, context) : await numericToScores(loaded, context);
    if (!reduced.scores.some((value) => value !== 0)) {
      throw new Error('Every cell has the same values: there is nothing to tell the cells apart, so no picture can be drawn. Check that the right columns are marked as features.');
    }
    const labelColumns = await buildLabels(loaded, reduced, context);

    if (context.fallbacks.length > 0) {
      context.notes.push(`Stand-ins were used for functions that are not written yet: ${context.fallbacks.join(', ')}.`);
    }
    context.notes.push(`Peak memory while loading: about ${megabytes(context.memory.peak())} (estimated from the sizes of the arrays).`);

    // Color by k-means if that was asked for (it is the last column), else by
    // the column named, else by the first.
    const wanted = settings.cluster ? labelColumns.length - 1 : labelColumns.findIndex((column) => column.source === settings.labelColumn);
    const dataset = {
      id: 'upload',
      name: settings.name || loaded.name,
      source: 'upload',
      n: reduced.n,
      d: reduced.d,
      pca: reduced.scores,
      labelColumns: labelColumns.map(({ name, codes, categories, colors }) => ({ name, codes, categories, colors })),
      activeLabel: wanted >= 0 ? wanted : 0,
      cellIds: reduced.cellIds,
      counts: reduced.counts,
      genes: reduced.genes,
      notes: context.notes,
      loadCounts: null,
    };
    return checkDataset(dataset);
  } catch (error) {
    if (error instanceof Cancelled || (error && error.name === 'AbortError')) return null;
    throw error;
  }
}

// The strata to subsample by: the codes of the chosen label column (or of
// the first one), if stratifying is wanted and there is a column.
function strataOf(labels, settings) {
  if (!settings.stratify || labels.length === 0) return null;
  return labels.find((column) => column.name === settings.labelColumn) || labels[0];
}

// chooseCells(n, labels, context)
// What it is for: which cells to keep, decided as soon as their number (and
//   labels) are known. Writes the subsampling note.
// Output: Int32Array of kept cell numbers, rising, or null if all are kept.
function chooseCells(n, labels, context) {
  const { cap, seed } = context.settings;
  if (n <= cap) return null;
  const strata = context.settings.cluster ? null : strataOf(labels, context.settings);   // clustering comes later: nothing to stratify by yet
  const kept = subsample(n, cap, { seed, strataCodes: strata ? strata.codes : null });
  context.subsampledFrom = n;
  const described = describeSubsample(n, kept.length, {
    seed, stratifiedBy: strata ? strata.name : null, categories: strata ? countCategories(strata.codes) : null,
  });
  context.notes.push(described.note);
  if (described.fallback) context.fallbacks.push('stratifiedSubsample (uniform sampling instead)');
  return kept;
}

// A label column cut down to the kept cells.
const keepRows = (column, kept) => (kept ? { ...column, codes: Int32Array.from(kept, (cell) => column.codes[cell]) } : column);

// read10x(found, context)
// What it is for: phases 'reading', 'parsing' and 'subsampling' for a 10x folder.
// Output: { name, counts: CSR (cells as rows), cellIds, geneNames, labels }.
async function read10x(found, context) {
  const count = (value) => value.toLocaleString('en-US');
  context.status('reading');
  let labels = [];
  let join = null;
  const loaded = await load10x([found.matrix, found.barcodes, found.features], {
    signal: context.signal,
    onProgress: (done, total) => context.status('parsing', total > 0 ? done / total : null),
    // Called once the two small files are read, before the matrix is.
    chooseCells: async (barcodes) => {
      if (found.metadata) {
        join = await joinMetadata(barcodes, found.metadata);
        labels = join.columns;
        context.notes.push(describeJoin(join, barcodes.length));
      }
      await context.alive();
      const kept = chooseCells(barcodes.length, labels, context);
      context.status('parsing', 0);
      return kept;
    },
  });
  context.memory.hold('triplets', loaded.rows.byteLength + loaded.cols.byteLength + loaded.vals.byteLength);
  await context.alive();

  context.status('subsampling');
  const other = loaded.droppedFeatures.total > 0
    ? ` ${count(loaded.droppedFeatures.total)} features that are not genes were left out (${Object.entries(loaded.droppedFeatures.byType).map(([type, times]) => `${count(times)} ${type}`).join(', ')}).`
    : '';
  context.notes.unshift(`Read a 10x folder: ${count(loaded.inFile.cells)} cells x ${count(loaded.nGenes)} genes, ${count(loaded.inFile.entries)} counts above 0 (${loaded.names.matrix}).${other}`);

  // A "real" matrix is fine if its values are whole numbers; otherwise it is
  // not raw counts and the counts path would be wrong for it.
  let vals = loaded.vals;
  if (loaded.field === 'real') {
    for (let at = 0; at < vals.length; at++) {
      if (vals[at] < 0 || vals[at] !== Math.floor(vals[at])) {
        throw new ParseError(loaded.names.matrix, null, 'the matrix holds values that are not counts (negative or fractional numbers).',
          'This page needs the raw counts of a 10x run. For data that is already normalized, upload a CSV of its principal components instead.');
      }
    }
    vals = Uint32Array.from(vals);
  }
  context.memory.hold('sorting', 4 * vals.length);                       // csrFromTriplets' list of entry numbers
  const counts = csrFromTriplets(loaded.nCells, loaded.nGenes, loaded.rows, loaded.cols, vals);
  context.memory.hold('counts', csrBytes(counts));
  context.memory.release('triplets');
  context.memory.release('sorting');
  return {
    name: datasetName(loaded.names.matrix.replace(/_?matrix\.mtx(\.gz)?$/i, '')) || '10x data',
    counts,
    cellIds: loaded.barcodes,
    geneNames: loaded.geneSymbols,
    labels: labels.map((column) => keepRows(column, loaded.keptCells)),
  };
}

// readTable(file, plan, context)
// What it is for: phases 'reading', 'parsing' and 'subsampling' for a table.
// Output: { name, counts: CSR | null, values: Float32Array | null, n, d,
//           cellIds, geneNames, labels }: counts for a table of counts,
//           values for any other numbers.
async function readTable(file, plan, context) {
  const count = (value) => value.toLocaleString('en-US');
  context.status('reading');
  const usedPlan = plan || (await sniff(file)).plan;
  const parsed = await parseCsv(file, usedPlan, {
    signal: context.signal,
    // parseCsv counts its first pass as 30% of the work: that pass is 'reading'.
    onProgress: (done, total) => {
      const share = total > 0 ? done / total : 0;
      if (share < 0.3) context.status('reading', share / 0.3);
      else context.status('parsing', (share - 0.3) / 0.7);
    },
    chooseCells: async ({ n, labels }) => { await context.alive(); return chooseCells(n, labels, context); },
  });
  await context.alive();

  context.status('subsampling');
  const shape = usedPlan.orientation === 'cellsAsColumns' ? 'a column per cell' : 'a line per cell';
  context.notes.unshift(`Read a table: ${count(parsed.inFile.cells)} cells x ${count(parsed.d)} columns of numbers (${nameOf(file)}, ${shape}).`);
  if (parsed.droppedLines > 0) context.notes.push(`Left out ${count(parsed.droppedLines)} lines with a missing value.`);

  let counts = parsed.counts;
  if (!counts && looksLikeCounts(parsed.values, parsed.d)) {
    counts = csrFromDense(parsed.values, parsed.n, parsed.d);          // a count table too full to be read sparsely
    context.memory.hold('dense table', parsed.values.byteLength);
  }
  if (counts) context.memory.hold('counts', csrBytes(counts));
  else context.memory.hold('table', parsed.values.byteLength);
  return {
    name: datasetName(nameOf(file).replace(/\.(csv|tsv|txt|tab)(\.gz)?$/i, '')) || 'Uploaded table',
    counts,
    values: counts ? null : parsed.values,
    n: parsed.n,
    d: parsed.d,
    cellIds: parsed.ids,
    geneNames: parsed.featureNames,
    labels: parsed.labels,
  };
}

// A dataset name from a file name: its last path part, shortened.
function datasetName(text) {
  const base = String(text).split('/').pop().trim();
  return base.length > 40 ? `${base.slice(0, 39)}...` : base;
}

// countsToPca(loaded, context)
// What it is for: phases 'qc' to 'pca' for raw counts: scanpy's standard
//   workflow, with the functions of src/preprocess.js (the scanpy call each
//   one stands for, and every difference, is listed at the top of that file).
// Output: { n, d, scores, cellIds, counts, genes, keptCells }.
async function countsToPca(loaded, context) {
  const { settings, notes, memory } = context;
  const count = (value) => value.toLocaleString('en-US');

  // --- qc
  context.status('qc');
  const minGenes = settings.minGenesPerCell === null ? defaultMinGenes(loaded.counts.nCols) : settings.minGenesPerCell;
  const qc = qcFilter(loaded.counts, { minGenesPerCell: minGenes, minCellsPerGene: settings.minCellsPerGene });
  const removedCells = loaded.counts.nRows - qc.counts.nRows;
  const removedGenes = loaded.counts.nCols - qc.counts.nCols;
  if (qc.counts.nRows < MIN_CELLS) {
    throw new Error(`Only ${count(qc.counts.nRows)} of ${count(loaded.counts.nRows)} cells have at least ${count(minGenes)} genes with a count above 0, and this page needs at least ${MIN_CELLS} cells.${context.subsampledFrom ? ` These ${count(loaded.counts.nRows)} were sampled from ${count(context.subsampledFrom)}: keeping more cells (step 04) may leave enough.` : ''} If this is not a table of raw counts, the orientation or the column roles in the preview may be wrong.`);
  }
  if (qc.counts.nCols < 2) throw new Error(`Only ${qc.counts.nCols} genes are found in at least ${settings.minCellsPerGene} cells: there is nothing to reduce.`);
  const lowered = minGenes < 200 && settings.minGenesPerCell === null ? ` (the usual 200, lowered because the data has only ${count(loaded.counts.nCols)} genes)` : '';
  notes.push(removedCells > 0
    ? `Removed ${count(removedCells)} cells with fewer than ${count(minGenes)} genes${lowered}; ${count(qc.counts.nRows)} are left.`
    : `Every cell has at least ${count(minGenes)} genes${lowered}: none removed.`);
  if (removedGenes > 0) notes.push(`Removed ${count(removedGenes)} genes found in fewer than ${settings.minCellsPerGene} cells; ${count(qc.counts.nCols)} are left.`);
  memory.hold('filtered counts', csrBytes(qc.counts));
  memory.release('counts');
  memory.release('dense table');
  await context.alive();

  // --- normalizing
  context.status('normalizing');
  const log = normalizeLog1p(qc.counts, qc.librarySize);
  memory.hold('log values', log.data.byteLength);
  notes.push('Normalized each cell to 10,000 counts (using its total over all genes, before genes were removed) and took log(1 + x).');
  await context.alive();

  // --- selecting genes
  context.status('selecting genes');
  const selection = selectGenes(log, Math.min(settings.nTopGenes, log.nCols));
  notes.push(selection.note);
  if (selection.fallback) context.fallbacks.push('highlyVariableGenes (variance ranking instead)');
  const genes = selection.genes;
  if (genes.length < 2) throw new Error('Fewer than 2 genes vary between the cells: there is nothing to reduce.');
  await context.alive();

  // --- scaling
  context.status('scaling');
  const n = log.nRows;
  const scaled = scaleDense(log, genes);
  memory.hold('scaled genes', scaled.byteLength);
  notes.push('Scaled each selected gene to mean 0 and variance 1, clipped at 10 standard deviations.');
  await context.alive();

  // --- pca
  const powerIters = choosePowerIters(n, genes.length, settings.nComponents);
  const pca = createRandomizedPCA(scaled, n, genes.length, settings.nComponents, { powerIters, seed: settings.seed });
  memory.hold('pca work', 8 * Math.min(settings.nComponents + 10, n, genes.length) * (n + genes.length));
  context.status('pca', 0);
  await runSteps(pca, context);
  const { scores, k, varianceRatio } = pca.result();
  let explained = 0;
  for (let c = 0; c < k; c++) explained += varianceRatio[c];
  notes.push(`PCA: ${k} components of the ${count(genes.length)} scaled genes, holding ${(100 * explained).toFixed(0)}% of their variance (randomized, ${powerIters} power iterations, seed ${settings.seed}).`);
  memory.release('scaled genes');
  memory.release('pca work');
  memory.release('log values');

  // --- what ZIFA reads: the raw counts of the selected genes, most variable first
  const selected = csrSelectColumns(qc.counts, genes);
  memory.hold('dataset', csrBytes(selected) + scores.byteLength);
  const hvgRank = new Int32Array(genes.length);
  for (let j = 0; j < genes.length; j++) hvgRank[j] = j;                 // the columns are already in rank order
  return {
    n,
    d: k,
    scores,
    cellIds: loaded.cellIds ? Array.from(qc.keptCells, (cell) => loaded.cellIds[cell]) : null,
    counts: selected,
    genes: { genes: Array.from(genes, (gene) => String(loaded.geneNames[qc.keptGenes[gene]] || `Gene ${gene + 1}`)), librarySize: qc.librarySize, hvgRank },
    keptCells: qc.keptCells,
  };
}

// Run a stepped PCA (createRandomizedPCA) to its end, reporting progress
// after every step and letting the caller cancel between steps.
async function runSteps(pca, context) {
  for (let step = 1; ; step++) {
    const more = pca.step();
    context.status('pca', step / pca.steps);
    await context.alive();
    if (!more) return;
  }
}

// numericToScores(loaded, context)
// What it is for: phase 'pca' for a table that is not counts: numericToPca
//   of src/preprocess.js, done in steps so that it can be cancelled.
// Output: as countsToPca, with counts: null and genes: null.
async function numericToScores(loaded, context) {
  const { settings, notes, memory } = context;
  const { n, d, values } = loaded;
  const count = (value) => value.toLocaleString('en-US');
  if (n < MIN_CELLS) throw new Error(`The table has ${count(n)} cells, and this page needs at least ${MIN_CELLS}. If its columns are the cells, switch the orientation in the preview.`);
  if (d < 2) throw new Error(`The table has ${d} column of numbers, and a picture needs at least 2. Check the column roles in the preview.`);
  for (let at = 0; at < values.length; at++) {
    if (!Number.isFinite(values[at])) throw new Error('The table holds a number too large to work with (it does not fit in single precision).');
  }

  let scores = values;
  let k = d;
  if (d <= settings.nComponents) {
    context.status('pca', 0);
    centerColumns(values, n, d);
    notes.push(`The values are not counts, so nothing was normalized: the ${d} columns are used as they are, each centered on 0.`);
  } else {
    centerColumns(values, n, d, true);
    const powerIters = choosePowerIters(n, d, settings.nComponents);
    const pca = createRandomizedPCA(values, n, d, settings.nComponents, { powerIters, seed: settings.seed });
    memory.hold('pca work', 8 * Math.min(settings.nComponents + 10, n, d) * (n + d));
    context.status('pca', 0);
    await runSteps(pca, context);
    const result = pca.result();
    scores = result.scores;
    k = result.k;
    let explained = 0;
    for (let c = 0; c < k; c++) explained += result.varianceRatio[c];
    notes.push(`The values are not counts, so nothing was normalized: each of the ${count(d)} columns was scaled to mean 0 and variance 1, and PCA reduced them to ${k} components holding ${(100 * explained).toFixed(0)}% of the variance (randomized, ${powerIters} power iterations, seed ${settings.seed}).`);
    memory.release('pca work');
  }
  memory.hold('dataset', scores.byteLength);
  return { n, d: k, scores, cellIds: loaded.cellIds, counts: null, genes: null, keptCells: null };
}

// buildLabels(loaded, reduced, context)
// What it is for: the dataset's label columns: every column that came with
//   the data, cut down to the cells that passed the quality filter and given
//   colors (foldCategories: largest category first, at most 20 colors);
//   and, if there is none or options.cluster is set, phase 'clustering':
//   k-means on the components, added as one more column.
// Output: [{ name, source, codes, categories, colors }]. `source` is the
//   column's name in the file, which is how options.labelColumn refers to it.
async function buildLabels(loaded, reduced, context) {
  const { settings, notes } = context;
  const columns = loaded.labels.map((column) => {
    const kept = keepRows(column, reduced.keptCells);
    const folded = foldCategories(kept.codes, kept.categories);
    if (folded.folded > 0) notes.push(`"${column.name}" has more categories than there are colors: its ${folded.folded} smallest are shown together as "${folded.categories[folded.categories.length - 1]}".`);
    return { name: column.name, source: column.name, codes: folded.codes, categories: folded.categories, colors: folded.colors };
  });
  if (columns.length > 0 && !settings.cluster) return columns;

  context.status('clustering');
  await context.alive();
  const k = Math.min(settings.kmeansK, reduced.n);
  const codes = kmeans(reduced.scores, reduced.n, reduced.d, k, { seed: settings.seed });
  let groups = 0;
  for (let i = 0; i < codes.length; i++) if (codes[i] + 1 > groups) groups = codes[i] + 1;
  const folded = foldCategories(codes, Array.from({ length: groups }, (_, c) => `Cluster ${c + 1}`));
  const why = columns.length > 0 ? 'As asked,' : 'The data came with no labels, so';
  notes.push(`${why} the cells were grouped by k-means (k = ${k}, seed ${settings.seed}) on the ${reduced.d} components. The groups are a first guess, not cell types.`);
  columns.push({ name: `k-means (k = ${k})`, source: null, codes: folded.codes, categories: folded.categories, colors: folded.colors });
  return columns;
}


/**********************************************
 *                  Helpers                   *
 **********************************************/

// createMemoryMeter()
// What it is for: a rough account of how much memory the load holds at its
//   worst moment, from the byte sizes of the big arrays. Each array (or group
//   of arrays) is "held" under a name when it is made and "released" when
//   the pipeline lets go of it; the peak is the largest total ever held.
//   It is an estimate: small arrays and the JavaScript engine's own overhead
//   are not counted, and a released array is only really freed when the
//   garbage collector gets to it.
// Output: { hold(name, bytes), release(name), peak() }.
export function createMemoryMeter() {
  const held = new Map();
  let total = 0;
  let most = 0;
  return {
    hold(name, bytes) {
      total += bytes - (held.get(name) || 0);
      held.set(name, bytes);
      if (total > most) most = total;
    },
    release(name) {
      total -= held.get(name) || 0;
      held.delete(name);
    },
    peak: () => most,
  };
}

// Bytes of the three arrays of a CSR matrix.
function csrBytes({ indptr, indices, data }) {
  return indptr.byteLength + indices.byteLength + data.byteLength;
}

// "85 MB", "1.2 GB"; at least 1 MB.
function megabytes(bytes) {
  const mb = Math.max(1, Math.round(bytes / (1024 * 1024)));
  return mb >= 1024 ? `${(mb / 1024).toFixed(1)} GB` : `${mb.toLocaleString('en-US')} MB`;
}

// datasetTransferList(ds)
// What it is for: the buffers of a Dataset's typed arrays, for postMessage's
//   transfer list: handing them over moves them to the page without copying
//   (the worker loses them, which is fine: it is done with them).
// Input:  ds = a Dataset.
// Output: an array of ArrayBuffers, each once (two arrays may share a buffer,
//   and listing a buffer twice makes postMessage throw).
// Cost:   O(label columns).
export function datasetTransferList(ds) {
  const buffers = new Set([ds.pca.buffer]);
  for (const column of ds.labelColumns) buffers.add(column.codes.buffer);
  if (ds.counts) for (const array of [ds.counts.indptr, ds.counts.indices, ds.counts.data]) buffers.add(array.buffer);
  if (ds.genes) for (const array of [ds.genes.librarySize, ds.genes.hvgRank]) if (ArrayBuffer.isView(array)) buffers.add(array.buffer);
  return Array.from(buffers);
}
