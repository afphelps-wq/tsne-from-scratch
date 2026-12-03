// Joining a metadata table to the cells of a 10x folder.
//
// A 10x folder has counts but says nothing about the cells: no cell types, no
// batches. Those usually live in a separate CSV with one line per cell and a
// column of barcodes. joinMetadata finds that column, lines the table up
// with the cells, and returns every column that can be used to color them.
//
// Nothing here touches the DOM. Tested in Node (test/parsers.test.js).

import { ParseError, nameOf } from './bytes.js';
import { sniff, readTable } from './csv.js';

// The category of a cell that the metadata file has no line for, and of a
// cell whose line leaves a column empty.
export const NO_METADATA = '(no metadata)';
export const MISSING_VALUE = '(missing)';

// A whole-number column with more different values than this is taken for a
// measurement (a count, an age) and not offered as a label.
export const MAX_INTEGER_CATEGORIES = 50;

const MISSING_TOKENS = new Set(['', 'na', 'nan', 'null']);

// barcodeKey(barcode)
// What it is for: a barcode without the "-1" that Cell Ranger appends (the
//   number of the GEM well). Tools disagree about keeping it: Seurat and
//   scanpy keep it, many exported tables drop it. Comparing keys instead of
//   barcodes makes "AAACATACAACCAC-1" and "AAACATACAACCAC" the same cell.
// Output: the barcode with one trailing "-<digits>" removed, if it has one.
export function barcodeKey(barcode) {
  return barcode.replace(/-\d+$/, '');
}

// joinMetadata(barcodes, file)
// What it is for: reads a metadata CSV/TSV and lines it up with the cells.
// How:
//   1. sniff() the file for its delimiter and header, and read it whole (a
//      line per cell: small).
//   2. Find the barcode column: the column with the most values that match a
//      cell's barcode. A value matches exactly, or, failing that, after the
//      "-1" suffix is ignored on both sides (barcodeKey), provided that still
//      identifies one cell. The first column wins a tie.
//   3. Every other column is lined up with the cells by that match. A cell
//      with no line gets the category "(no metadata)"; an empty field,
//      "(missing)". If two lines name the same cell, the first is used.
//   4. A column becomes a label column if it holds text, or whole numbers
//      with at most 50 different values (cluster numbers). Other numeric
//      columns (n_counts, percent_mito) are measurements, not groupings:
//      they are listed in `skipped` with the reason.
// Input:  barcodes = string[]: the cells, in the order of the dataset.
//         file     = the metadata Blob or File.
// Output: a promise of
//   { file,                             its name
//     barcodeColumn,                    the name of the column that matched
//     matched,                          cells that have a line
//     unmatched,                        cells that do not
//     unusedLines,                      lines whose barcode is no cell of the dataset
//     suffixIgnored,                    true if matching needed the "-1" to be ignored
//     columns: [{ name, codes: Int32Array(cells), categories: string[] }],
//                                       categories in order of first appearance among the cells
//     skipped: [{ name, reason }] }
//   Throws a ParseError if no column matches any barcode.
// Cost:   O(lines x columns) time and memory.
export async function joinMetadata(barcodes, file) {
  const name = nameOf(file);
  const sniffed = await sniff(file);
  const { header, rows } = await readTable(file, sniffed);
  const nCells = barcodes.length;

  // barcode -> cell, and suffix-free key -> cell (-2 if two cells share the key).
  const exact = new Map();
  const loose = new Map();
  barcodes.forEach((barcode, cell) => {
    exact.set(barcode, cell);
    const key = barcodeKey(barcode);
    loose.set(key, loose.has(key) ? -2 : cell);
  });
  const cellOfLoose = (text) => { const cell = loose.get(barcodeKey(text)); return cell === undefined || cell === -2 ? -1 : cell; };

  // The barcode column: most matches wins.
  let best = { column: -1, matches: 0, useLoose: false };
  for (let c = 0; c < header.length; c++) {
    let exactMatches = 0, looseMatches = 0;
    for (const row of rows) {
      if (exact.has(row[c])) exactMatches += 1;
      if (cellOfLoose(row[c]) >= 0) looseMatches += 1;
    }
    const useLoose = looseMatches > exactMatches;
    const matches = Math.max(exactMatches, looseMatches);
    if (matches > best.matches) best = { column: c, matches, useLoose };
  }
  if (best.column < 0) {
    throw new ParseError(name, null,
      `none of its columns (${header.slice(0, 6).join(', ')}${header.length > 6 ? ', ...' : ''}) holds the cells' barcodes.`,
      `It needs a column with the same barcodes as barcodes.tsv, for example ${barcodes[0]}.`);
  }

  // Which line of the table belongs to each cell (-1: none).
  const lineOf = new Int32Array(nCells).fill(-1);
  let unusedLines = 0;
  // Exact matches first, then (if the suffix has to be ignored) the others:
  // a cell whose own barcode has a line keeps that line, even if a line for
  // the same sequence with another suffix comes earlier.
  const used = new Uint8Array(rows.length);
  rows.forEach((row, r) => {
    const text = row[best.column];
    const cell = exact.has(text) ? exact.get(text) : -1;
    if (cell >= 0 && lineOf[cell] < 0) { lineOf[cell] = r; used[r] = 1; }   // a repeated barcode: the first line is used
  });
  if (best.useLoose) {
    rows.forEach((row, r) => {
      if (used[r]) return;
      const cell = cellOfLoose(row[best.column]);
      if (cell >= 0 && lineOf[cell] < 0) { lineOf[cell] = r; used[r] = 1; }
    });
  }
  for (let r = 0; r < rows.length; r++) {
    if (used[r]) continue;
    const text = rows[r][best.column];
    if (!exact.has(text) && cellOfLoose(text) < 0) unusedLines += 1;   // a line for no cell at all
  }
  let matched = 0;
  for (let cell = 0; cell < nCells; cell++) if (lineOf[cell] >= 0) matched += 1;

  // Every other column, lined up with the cells.
  const columns = [];
  const skipped = [];
  for (let c = 0; c < header.length; c++) {
    if (c === best.column) continue;
    const seen = new Map();                           // category text -> code
    const codes = new Int32Array(nCells);
    let integer = true, numeric = true;
    const values = new Set();                         // the different real values, for the "measurement or grouping?" test
    for (let cell = 0; cell < nCells; cell++) {
      let text;
      if (lineOf[cell] < 0) text = NO_METADATA;
      else {
        const raw = rows[lineOf[cell]][c].trim();
        if (MISSING_TOKENS.has(raw.toLowerCase())) text = MISSING_VALUE;
        else {
          text = raw;
          values.add(raw);
          if (numeric) {
            const value = Number(raw);
            if (Number.isNaN(value)) { numeric = false; integer = false; } else if (!Number.isInteger(value)) integer = false;
          }
        }
      }
      let code = seen.get(text);
      if (code === undefined) { code = seen.size; seen.set(text, code); }
      codes[cell] = code;
    }
    if (values.size === 0) {
      skipped.push({ name: header[c], reason: 'it is empty for every cell' });
    } else if (numeric && !integer) {
      skipped.push({ name: header[c], reason: 'it holds decimal numbers: a measurement, not a grouping' });
    } else if (integer && values.size > MAX_INTEGER_CATEGORIES) {
      skipped.push({ name: header[c], reason: `it holds whole numbers with ${values.size.toLocaleString('en-US')} different values: a measurement, not a grouping` });
    } else {
      columns.push({ name: header[c], codes, categories: Array.from(seen.keys()) });
    }
  }

  return {
    file: name,
    barcodeColumn: header[best.column],
    matched,
    unmatched: nCells - matched,
    unusedLines,
    suffixIgnored: best.useLoose,
    columns,
    skipped,
  };
}

// describeJoin(join, nCells)
// What it is for: what the join did, in a sentence for the dataset's notes.
// Output: e.g. 'metadata.csv: matched 300 of 300 cells on column "barcode";
//   label columns: cell_type; not used: n_counts (it holds whole numbers
//   with 289 different values: a measurement, not a grouping).'
export function describeJoin(join, nCells) {
  const count = (value) => value.toLocaleString('en-US');
  let text = `${join.file}: matched ${count(join.matched)} of ${count(nCells)} cells on column "${join.barcodeColumn}"`;
  if (join.suffixIgnored) text += ' (ignoring the "-1" suffix)';
  text += join.columns.length > 0 ? `; label columns: ${join.columns.map((column) => column.name).join(', ')}` : '; it has no column that can be used as labels';
  if (join.skipped.length > 0) text += `; not used: ${join.skipped.map((column) => `${column.name} (${column.reason})`).join(', ')}`;
  if (join.unusedLines > 0) text += `; ${count(join.unusedLines)} of its lines are for cells that are not in the data`;
  return `${text}.`;
}
