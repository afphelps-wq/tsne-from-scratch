// Working out what a visitor has selected or dropped: a 10x folder (with or
// without a metadata table next to it), or one table.
//
// This is decided from the file NAMES only, before anything is read, so the
// page can say at once what it recognized and what is missing.
//
// recognizeFiles is a pure function, tested in Node (test/parsers.test.js).
// filesFromDataTransfer uses the browser's drag-and-drop entries
// (DataTransferItem.webkitGetAsEntry, which every current browser has under
// that name); it is tested with stand-ins for those entries.

import { find10x } from './mtx.js';
import { WARN_BYTES, MAX_BYTES, megabytes } from './bytes.js';

// Files that can be a table: .csv, .tsv, .txt, .tab, each also as .gz.
const TABLE_NAME = /\.(csv|tsv|txt|tab)(\.gz)?$/i;

// A dropped folder is searched this deep, and the search stops at this many
// files: a 10x folder is flat and has three, so anything much larger is a
// mistake (someone dropped their whole project).
const MAX_DEPTH = 3;
const MAX_FILES = 200;

// recognizeFiles(files)
// What it is for: sorts a selection into what the page can load.
// Rules:
//   - If any file is named like one of the 10x three (see find10x in
//     mtx.js), the selection is a 10x folder. Of the other files, the first
//     table (.csv, .tsv, .txt) is its metadata; the rest are ignored.
//   - Otherwise, exactly one table is a table upload.
//   - Anything else cannot be loaded, and `problems` says why.
// Input:  files = array of File (anything with `name` and `size`).
// Output: { kind: '10x' | 'table' | 'none',
//           matrix, barcodes, features,   the 10x files (null where missing)
//           metadata,                     the metadata table of a 10x folder, or null
//           table,                        the one table, for kind 'table'
//           ignored: File[],
//           totalBytes,
//           problems: string[],           why "Load" must stay disabled; empty if it can go ahead
//           warnings: string[] }          things worth saying that do not stop the load
// Cost:   O(files).
export function recognizeFiles(files) {
  const result = {
    kind: 'none', matrix: null, barcodes: null, features: null, metadata: null, table: null,
    ignored: [], totalBytes: 0, problems: [], warnings: [],
  };
  if (files.length === 0) {
    result.problems.push('No file selected.');
    return result;
  }
  const isTable = (file) => TABLE_NAME.test(file.name);

  let tenx;
  try {
    tenx = find10x(files);
  } catch (error) {
    result.problems.push(error.message);              // more than one matrix file
    return result;
  }
  // A single file whose name merely ENDS in "genes.tsv", "features.tsv" or
  // "barcodes.tsv" (top_genes.tsv, pca_features.tsv) is a table. Under its
  // exact 10x name it is part of a 10x folder whose other files are missing,
  // and the visitor is told which.
  const lone = !tenx.matrix && !(tenx.barcodes && tenx.features) ? (tenx.barcodes || tenx.features) : null;
  if (lone && files.length === 1 && !/^(barcodes|features|genes)\.tsv(\.gz)?$/i.test(lone.name)) {
    result.kind = 'table';
    result.table = lone;
    return result;
  }
  if (tenx.matrix || tenx.barcodes || tenx.features) {
    result.kind = '10x';
    result.matrix = tenx.matrix;
    result.barcodes = tenx.barcodes;
    result.features = tenx.features;
    result.metadata = tenx.others.find(isTable) || null;
    result.ignored = tenx.others.filter((file) => file !== result.metadata);
    if (tenx.missing.length > 0) result.problems.push(`Missing: ${tenx.missing.join('; ')}.`);
  } else {
    const tables = files.filter(isTable);
    if (tables.length === 1) {
      result.kind = 'table';
      result.table = tables[0];
      result.ignored = files.filter((file) => file !== tables[0]);
    } else if (tables.length > 1) {
      result.problems.push(`${tables.length} tables were selected (${tables.map((file) => file.name).join(', ')}). Select one CSV or TSV file, or the three files of a 10x folder.`);
      result.ignored = files.filter((file) => !isTable(file));
    } else {
      result.problems.push(`None of the selected files is a CSV, TSV or 10x file (${files.slice(0, 4).map((file) => file.name).join(', ')}${files.length > 4 ? ', ...' : ''}).`);
      result.ignored = files.slice();
    }
  }

  const used = [result.matrix, result.barcodes, result.features, result.metadata, result.table].filter(Boolean);
  result.totalBytes = used.reduce((sum, file) => sum + file.size, 0);
  if (result.totalBytes > MAX_BYTES) {
    result.problems.push(`The files are ${megabytes(result.totalBytes)} together; this page reads at most ${megabytes(MAX_BYTES)}.`);
  } else if (result.totalBytes > WARN_BYTES) {
    result.warnings.push(`The files are ${megabytes(result.totalBytes)} together: reading them will take a while and needs a few gigabytes of free memory.`);
  }
  return result;
}

// filesFromDataTransfer(dataTransfer)
// What it is for: the files of a drop, including the contents of dropped
//   folders. A dropped folder shows up in dataTransfer.files as one useless
//   entry; its files have to be listed through the entries API.
// Input:  dataTransfer = the `dataTransfer` of a drop event.
// Output: a promise of File[]: every dropped file, and every file inside
//   every dropped folder (at most MAX_DEPTH folders deep, at most MAX_FILES).
// Cost:   one asynchronous call per folder and per file.
export async function filesFromDataTransfer(dataTransfer) {
  const items = Array.from(dataTransfer.items || []);
  // The entries must be taken before the first await: the browser empties
  // the drop's item list as soon as the event handler returns.
  const entries = items.map((item) => (item.kind === 'file' && typeof item.webkitGetAsEntry === 'function' ? item.webkitGetAsEntry() : null));
  if (entries.every((entry) => entry === null)) return Array.from(dataTransfer.files || []);
  const files = [];
  for (const entry of entries) if (entry) await collect(entry, 0, files);
  return files;
}

// Add the file behind `entry`, or every file in the folder behind it, to `files`.
async function collect(entry, depth, files) {
  if (files.length >= MAX_FILES) return;
  if (entry.isFile) {
    files.push(await new Promise((resolve, reject) => entry.file(resolve, reject)));
    return;
  }
  if (!entry.isDirectory || depth >= MAX_DEPTH) return;
  const reader = entry.createReader();
  // readEntries hands a folder's contents over in batches (100 at a time in
  // Chrome) and signals the end with an empty batch.
  for (;;) {
    const batch = await new Promise((resolve, reject) => reader.readEntries(resolve, reject));
    if (batch.length === 0) break;
    for (const child of batch) await collect(child, depth + 1, files);
  }
}
