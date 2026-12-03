// Reading a 10x Genomics folder: matrix.mtx(.gz), features.tsv(.gz) (called
// genes.tsv before Cell Ranger 3) and barcodes.tsv(.gz).
//
// matrix.mtx is a Matrix Market file (Boisvert, Pozo & Remington 1996, "The
// Matrix Market exchange formats: initial design", NISTIR 5935):
//
//     %%MatrixMarket matrix coordinate integer general     <- the banner
//     %metadata_json: {...}                                <- comments start with %
//     33538 4912 9432210                                   <- rows, columns, entries
//     33509 1 1                                            <- row, column, value: one entry
//     33506 1 4                                               per line, counted from 1
//     ...
//
// 10x writes one ROW per feature (gene) and one COLUMN per cell. The page
// holds matrices the other way round (a row per cell), so every entry is
// handed back with the two swapped: rows = cells, cols = genes.
//
// The entries are parsed straight from the bytes (see bytes.js for why): no
// string is made per line, and no call to split or parseFloat.
//
// Nothing here touches the DOM. Tested in Node (test/parsers.test.js).

import { ParseError, MAX_GENES, MAX_CELLS, nameOf, readLines, textOf, excerpt } from './bytes.js';

const SPACE = 32;
const TAB = 9;
const PERCENT = 37;
const ZERO = 48;
const NINE = 57;

/**********************************************
 *              Matrix Market                 *
 **********************************************/

// parseMatrixMarket(file, { onProgress, signal, rowMap, colMap })
// What it is for: reads matrix.mtx or matrix.mtx.gz into (row, column, value)
//   triplets, cells as rows, ready for csrFromTriplets in src/preprocess.js.
// What it accepts: "coordinate" format (a list of entries), "integer" or
//   "real" values, "general" symmetry (every entry written out). It refuses,
//   with a message that says what to do instead:
//     array     a dense table, which a 10x pipeline never writes;
//     pattern   positions without values: there are no counts to read;
//     complex   complex numbers;
//     symmetric / skew-symmetric / hermitian   half-stored square matrices.
// What it checks: the size line against the limits (MAX_GENES x MAX_CELLS)
//   BEFORE reading the body; every entry's row and column against the size
//   line; and, at the end, the number of entries read against the number the
//   size line declared (a truncated download is found this way).
// Reading only part of the matrix: rowMap and colMap say what to keep.
//   rowMap[r] is the output gene of the file's row r (0-based), or -1 to drop
//   it (antibody rows, for example); colMap[c] is the output cell of the
//   file's column c, or -1 to drop it (cells outside the subsample). Dropped
//   entries are still parsed and checked, but never stored, so a file with
//   200,000 cells of which 5,000 are kept needs memory for the 5,000 only.
// Input:  file = a Blob or File.
//         onProgress(done, total), signal: as readChunks in bytes.js.
//         rowMap, colMap = Int32Array or null (keep all, in file order).
// Output: a promise of
//         { nRows,  cells kept (the largest colMap value + 1, or all)
//           nCols,  genes kept (the largest rowMap value + 1, or all)
//           rows: Int32Array, cols: Int32Array,   one pair per kept entry
//           vals: Uint32Array ('integer') or Float32Array ('real'),
//           field: 'integer' | 'real',
//           declared: { rows, cols, entries },    the size line, as in the file
//           kept: number of entries stored }
// Cost:   O(file size) time, about 12 bytes per kept entry of memory (twice
//         that for a moment whenever the arrays grow).
export async function parseMatrixMarket(file, { onProgress = null, signal = null, rowMap = null, colMap = null } = {}) {
  const name = nameOf(file);
  let field = null;                    // 'integer' or 'real', from the banner
  let size = null;                     // { rows, cols, entries }, from the size line
  let entries = 0;                     // entries read so far, kept or not
  let kept = 0;
  let nRows = 0, nCols = 0;            // of the output

  // Output arrays. Their final length is only known up front when nothing is
  // dropped, so they start small and double when full.
  let capacity = 0;
  let rows = null, cols = null, vals = null;
  function grow() {
    capacity = Math.max(1024, 2 * capacity);
    const moreRows = new Int32Array(capacity), moreCols = new Int32Array(capacity);
    const moreVals = field === 'integer' ? new Uint32Array(capacity) : new Float32Array(capacity);
    if (rows) { moreRows.set(rows.subarray(0, kept)); moreCols.set(cols.subarray(0, kept)); moreVals.set(vals.subarray(0, kept)); }
    rows = moreRows; cols = moreCols; vals = moreVals;
  }

  function banner(bytes, start, end) {
    const words = textOf(bytes, start, end).trim().split(/\s+/);
    if (words[0] !== '%%MatrixMarket') {
      throw new ParseError(name, 1, `the first line is "${excerpt(bytes, start, end)}", not a Matrix Market banner ("%%MatrixMarket matrix coordinate integer general").`,
        'This does not look like a matrix.mtx file. Select the matrix.mtx or matrix.mtx.gz from the 10x output folder.');
    }
    const [, object = '', format = '', kind = '', symmetry = ''] = words.map((word) => word.toLowerCase());
    if (object !== 'matrix') throw new ParseError(name, 1, `the banner describes a "${object}", not a matrix.`, 'Select the matrix.mtx file from the 10x output folder.');
    if (format === 'array') {
      throw new ParseError(name, 1, 'the matrix is in "array" (dense) format; only "coordinate" (sparse) is read.',
        'Export it as a sparse Matrix Market file (scipy.io.mmwrite of a sparse matrix, or Matrix::writeMM in R), or as a CSV.');
    }
    if (format !== 'coordinate') throw new ParseError(name, 1, `the banner names the format "${format}"; expected "coordinate".`, 'Check that the file is a complete Matrix Market file.');
    if (kind === 'pattern') {
      throw new ParseError(name, 1, 'the matrix is a "pattern" matrix: it lists positions but no values, so there are no counts to read.',
        'Export the matrix with its values ("integer" or "real").');
    }
    if (kind === 'complex') throw new ParseError(name, 1, 'the matrix holds complex numbers.', 'Counts are whole numbers: export an "integer" or "real" matrix.');
    if (kind !== 'integer' && kind !== 'real') throw new ParseError(name, 1, `the banner names the value type "${kind}"; expected "integer" or "real".`, 'Check that the file is a complete Matrix Market file.');
    if (symmetry !== 'general') {
      throw new ParseError(name, 1, `the matrix is stored as "${symmetry}"; only "general" (every entry written out) is read.`,
        'A gene-by-cell matrix is not symmetric: this is probably not the count matrix. If it is, export it as "general".');
    }
    field = kind;
  }

  function sizeLine(bytes, start, end, line) {
    const numbers = textOf(bytes, start, end).trim().split(/\s+/).map(Number);
    if (numbers.length !== 3 || !numbers.every((value) => Number.isInteger(value) && value >= 0)) {
      throw new ParseError(name, line, `expected the size line (rows, columns, entries: three whole numbers), found "${excerpt(bytes, start, end)}".`,
        'The file may be damaged: get it again.');
    }
    size = { rows: numbers[0], cols: numbers[1], entries: numbers[2] };
    if (size.rows > MAX_GENES || size.cols > MAX_CELLS) {
      throw new ParseError(name, line,
        `the matrix is ${size.rows.toLocaleString('en-US')} features x ${size.cols.toLocaleString('en-US')} cells; this page reads at most ${MAX_GENES.toLocaleString('en-US')} x ${MAX_CELLS.toLocaleString('en-US')}.`,
        'Use the filtered matrix (filtered_feature_bc_matrix), not the raw one, or cut the data down first.');
    }
    if (rowMap && rowMap.length !== size.rows) {
      throw new ParseError(name, line, `the matrix has ${size.rows.toLocaleString('en-US')} rows, but the features file lists ${rowMap.length.toLocaleString('en-US')}.`,
        'These files are not from the same run: select the matrix, features and barcodes files of one folder.');
    }
    if (colMap && colMap.length !== size.cols) {
      throw new ParseError(name, line, `the matrix has ${size.cols.toLocaleString('en-US')} columns, but the barcodes file lists ${colMap.length.toLocaleString('en-US')}.`,
        'These files are not from the same run: select the matrix, features and barcodes files of one folder.');
    }
    nCols = rowMap ? largest(rowMap) + 1 : size.rows;
    nRows = colMap ? largest(colMap) + 1 : size.cols;
    capacity = rowMap || colMap ? 0 : size.entries;      // nothing dropped: the final size is known
    if (capacity > 0) { capacity = Math.ceil(capacity / 2); grow(); }   // grow() doubles: this allocates exactly `entries`
  }

  // One entry line: "row column value". Parsed byte by byte.
  function entry(bytes, start, end, line) {
    let at = start;
    while (at < end && (bytes[at] === SPACE || bytes[at] === TAB)) at++;
    if (at === end) return;                              // a blank line

    // Row and column: plain digits.
    let row = 0;
    const rowAt = at;
    while (at < end && bytes[at] >= ZERO && bytes[at] <= NINE) { row = row * 10 + (bytes[at] - ZERO); at++; }
    const rowDigits = at - rowAt;
    while (at < end && (bytes[at] === SPACE || bytes[at] === TAB)) at++;
    let col = 0;
    const colAt = at;
    while (at < end && bytes[at] >= ZERO && bytes[at] <= NINE) { col = col * 10 + (bytes[at] - ZERO); at++; }
    const colDigits = at - colAt;
    while (at < end && (bytes[at] === SPACE || bytes[at] === TAB)) at++;

    // The value: plain digits in nearly every 10x file. Anything else (a
    // sign, a decimal point, an exponent) takes the slow road through Number().
    let value = 0;
    const valueAt = at;
    while (at < end && bytes[at] >= ZERO && bytes[at] <= NINE) { value = value * 10 + (bytes[at] - ZERO); at++; }
    let valueEnd = end;
    while (valueEnd > valueAt && (bytes[valueEnd - 1] === SPACE || bytes[valueEnd - 1] === TAB)) valueEnd--;
    if (at !== valueEnd) value = Number(textOf(bytes, valueAt, valueEnd));   // NaN if it is not a number at all

    if (rowDigits === 0 || colDigits === 0 || valueEnd === valueAt || !Number.isFinite(value)) {
      throw new ParseError(name, line, `expected an entry (row, column, value), found "${excerpt(bytes, start, end)}".`,
        'The file may be damaged or cut off: get it again.');
    }
    if (row < 1 || row > size.rows || col < 1 || col > size.cols) {
      throw new ParseError(name, line,
        `the entry is at row ${row.toLocaleString('en-US')}, column ${col.toLocaleString('en-US')}, outside the ${size.rows.toLocaleString('en-US')} x ${size.cols.toLocaleString('en-US')} matrix its size line declares.`,
        'The file is damaged, or its size line belongs to another matrix: get it again.');
    }
    if (field === 'integer' && value > MAX_COUNT) {
      throw new ParseError(name, line, `the count ${excerpt(bytes, valueAt, valueEnd)} is larger than any count this page can hold (${MAX_COUNT.toLocaleString('en-US')}).`,
        'A single count this large is almost certainly an error in the file: check how it was written.');
    }
    if (field === 'integer' && (value < 0 || value !== Math.floor(value))) {
      throw new ParseError(name, line, `the value ${excerpt(bytes, valueAt, valueEnd)} is not a count (a whole number that is not negative), but the banner says "integer".`,
        'Counts cannot be negative or fractional. If this is normalized data, export it as a CSV instead.');
    }
    entries += 1;

    // 10x: the file's row is the gene, its column the cell. Swap, and apply the maps.
    const gene = rowMap ? rowMap[row - 1] : row - 1;
    const cell = colMap ? colMap[col - 1] : col - 1;
    if (gene < 0 || cell < 0) return;                    // dropped
    if (kept === capacity) grow();
    rows[kept] = cell;
    cols[kept] = gene;
    vals[kept] = value;
    kept += 1;
  }

  const lineCount = await readLines(file, (bytes, start, end, line) => {
    if (line === 1) { banner(bytes, start, end); return; }
    if (size === null) {
      if (start === end || bytes[start] === PERCENT) return;     // a comment, or a blank line before the size line
      sizeLine(bytes, start, end, line);
      return;
    }
    entry(bytes, start, end, line);
  }, { onProgress, signal });

  if (field === null) throw new ParseError(name, null, 'the file is empty.', 'Select the matrix.mtx or matrix.mtx.gz from the 10x output folder.');
  if (size === null) throw new ParseError(name, lineCount, 'the file ends before its size line (rows, columns, entries).', 'It was probably cut off: get it again.');
  if (entries !== size.entries) {
    throw new ParseError(name, lineCount,
      `the size line declares ${size.entries.toLocaleString('en-US')} entries, but the file has ${entries.toLocaleString('en-US')}.`,
      entries < size.entries ? 'The file was probably cut off while it was copied or downloaded: get it again.' : 'The file is damaged, or two files were joined: get it again.');
  }
  if (!rows) grow();                                      // a matrix with no kept entry still returns arrays
  return {
    nRows, nCols, field,
    rows: rows.subarray(0, kept), cols: cols.subarray(0, kept), vals: vals.subarray(0, kept),
    declared: size, kept,
  };
}

// The largest value of a map (-1 if every entry is dropped).
function largest(map) {
  let most = -1;
  for (let i = 0; i < map.length; i++) if (map[i] > most) most = map[i];
  return most;
}


/**********************************************
 *          features.tsv, barcodes.tsv        *
 **********************************************/

// parseFeatures(file)
// What it is for: reads features.tsv(.gz) (Cell Ranger 3 and later: id,
//   name, feature type, tab-separated) or the older genes.tsv (id, name): one
//   line per ROW of the matrix, in order.
// Feature types: a run with antibodies or CRISPR guides has rows that are not
//   genes ("Antibody Capture", "CRISPR Guide Capture", ...). When the file
//   has a type column, only "Gene Expression" rows are kept, as
//   sc.read_10x_mtx(gex_only=True) does, and the result says how many rows
//   of which other types were left out. Without a type column (genes.tsv)
//   every row is a gene.
// Input:  file = a Blob or File.
// Output: a promise of
//         { ids: string[], symbols: string[],     of the kept (gene) rows, in order
//           rowMap: Int32Array(rows in the file),  row -> gene number, or -1
//           total: rows in the file,
//           dropped: { total, byType: { 'Antibody Capture': 3, ... } } }
//         A file with a single column gives symbols equal to the ids.
// Cost:   O(file size) time and memory (a few MB for 33,000 genes).
export async function parseFeatures(file) {
  const name = nameOf(file);
  const ids = [], symbols = [];
  const map = [];
  const byType = {};
  let droppedTotal = 0;
  let hasTypes = null;                  // decided by the first line
  await readLines(file, (bytes, start, end, line) => {
    if (start === end) return;          // a blank line (usually the last)
    const fields = textOf(bytes, start, end).split('\t');
    if (hasTypes === null) hasTypes = fields.length >= 3;
    if (!fields[0]) throw new ParseError(name, line, 'the line has no feature id.', 'Every line needs an id in its first column: check the file.');
    const type = hasTypes ? (fields[2] || '').trim() : 'Gene Expression';
    if (type === 'Gene Expression') {
      map.push(ids.length);
      ids.push(fields[0]);
      symbols.push(fields[1] || fields[0]);
    } else {
      map.push(-1);
      droppedTotal += 1;
      byType[type || '(no type)'] = (byType[type || '(no type)'] || 0) + 1;
    }
  });
  if (map.length === 0) throw new ParseError(name, null, 'the file is empty.', 'Select the features.tsv(.gz) or genes.tsv from the 10x output folder.');
  if (ids.length === 0) {
    throw new ParseError(name, null, `none of its ${map.length.toLocaleString('en-US')} rows is of type "Gene Expression" (found: ${Object.keys(byType).join(', ')}).`,
      'This page needs gene counts: use a run that includes gene expression.');
  }
  return { ids, symbols, rowMap: Int32Array.from(map), total: map.length, dropped: { total: droppedTotal, byType } };
}

// parseBarcodes(file)
// What it is for: reads barcodes.tsv(.gz): one cell barcode per line, one
//   line per COLUMN of the matrix, in order.
// Output: a promise of string[]. Only the first tab-separated field of each
//   line is used; blank lines are skipped.
// Cost:   O(file size) time and memory.
export async function parseBarcodes(file) {
  const barcodes = [];
  await readLines(file, (bytes, start, end) => {
    if (start === end) return;
    const text = textOf(bytes, start, end);
    const tab = text.indexOf('\t');
    barcodes.push((tab < 0 ? text : text.slice(0, tab)).trim());
  });
  if (barcodes.length === 0) throw new ParseError(nameOf(file), null, 'the file is empty.', 'Select the barcodes.tsv(.gz) from the 10x output folder.');
  return barcodes;
}


/**********************************************
 *              The three files               *
 **********************************************/

// The largest count a Uint32Array holds: counts are stored as 32-bit whole numbers.
const MAX_COUNT = 4294967295;

// The names 10x gives the three files, with or without .gz, and with an
// optional prefix such as "sample1_" or "GSM123456_" (public archives add one).
const MATRIX_NAME = /^(.*?)matrix\.mtx(\.gz)?$/i;
const BARCODES_NAME = /^(.*?)barcodes\.tsv(\.gz)?$/i;
const FEATURES_NAME = /^(.*?)(features|genes)\.tsv(\.gz)?$/i;

// find10x(files)
// What it is for: picks the three 10x files out of whatever the visitor
//   selected or dropped (a folder's contents, or loose files), by name.
// Rules:  matrix.mtx, barcodes.tsv and features.tsv (or genes.tsv, the name
//   before Cell Ranger 3), each with or without .gz, each with an optional
//   prefix. If several matrices were selected, the trio must share a prefix
//   and there must be exactly one complete trio.
// Input:  files = an array of File (anything with a `name`).
// Output: { matrix, barcodes, features, prefix, missing: string[], others: File[] }
//         matrix/barcodes/features are null where no file was found, and
//         `missing` lists what to ask the visitor for, in words. `others` is
//         every file that is not part of the trio (a metadata CSV, a readme).
//         Throws a ParseError only when the selection is ambiguous.
// Cost:   O(files).
export function find10x(files) {
  const base = (file) => String(file.name).split('/').pop();     // a dropped folder's files may carry a path
  const matches = (pattern) => files.map((file) => ({ file, match: pattern.exec(base(file)) })).filter((entry) => entry.match);
  const matrices = matches(MATRIX_NAME);
  if (matrices.length > 1) {
    throw new ParseError(matrices.map((entry) => base(entry.file)).join(', '), null,
      'more than one matrix file was selected.', 'Select the files of one sample only.');
  }
  const prefix = matrices.length === 1 ? matrices[0].match[1] : null;
  // With a matrix in hand its prefix decides; without one, take what there is.
  const pick = (pattern) => {
    const found = matches(pattern);
    const same = prefix === null ? found : found.filter((entry) => entry.match[1] === prefix);
    return same.length > 0 ? same[0].file : null;
  };
  const matrix = matrices.length === 1 ? matrices[0].file : null;
  const barcodes = pick(BARCODES_NAME);
  const features = pick(FEATURES_NAME);
  const missing = [];
  if (!matrix) missing.push('matrix.mtx or matrix.mtx.gz (the counts)');
  if (!barcodes) missing.push('barcodes.tsv or barcodes.tsv.gz (one line per cell)');
  if (!features) missing.push('features.tsv, features.tsv.gz or genes.tsv (one line per gene)');
  const trio = new Set([matrix, barcodes, features]);
  return { matrix, barcodes, features, prefix: prefix || '', missing, others: files.filter((file) => !trio.has(file)) };
}

// load10x(files, { chooseCells, onProgress, signal })
// What it is for: reads a 10x folder: finds the three files, reads the two
//   small ones, lets the caller decide which cells to keep, and then reads
//   the matrix, storing only the entries of kept cells and gene rows.
// Why the cells are chosen BEFORE the matrix is read: the matrix is the big
//   file. A run with 100,000 cells has hundreds of millions of entries; the
//   page keeps at most 5,000 cells, and only their entries ever need memory.
//   The barcodes file says how many cells there are, and that (with a
//   metadata file, if any) is all that choosing needs.
// Input:  files = array of File: the folder's contents, in any order; other
//                 files are ignored (see find10x).
//         chooseCells(barcodes) = optional; given every barcode in file
//                 order, returns (or resolves to) an Int32Array of the cell
//                 numbers to keep, rising, or null to keep all.
//         onProgress(done, total), signal: for the matrix file, as readChunks.
// Output: a promise of
//         { nCells, nGenes,                       kept cells, gene rows
//           rows, cols, vals,                     triplets, cells as rows (see parseMatrixMarket)
//           barcodes: string[nCells],             of the kept cells
//           geneIds: string[nGenes], geneSymbols: string[nGenes],
//           keptCells: Int32Array | null,         what chooseCells returned
//           inFile: { cells, features, entries },
//           droppedFeatures: { total, byType },
//           names: { matrix, barcodes, features } }
//         Throws a ParseError that names what is missing or which two files disagree.
// Cost:   as parseMatrixMarket, plus the two small files.
export async function load10x(files, { chooseCells = null, onProgress = null, signal = null } = {}) {
  const found = find10x(files);
  if (found.missing.length > 0) {
    throw new ParseError(files.map((file) => file.name).join(', ') || 'the selection', null,
      `a 10x folder needs three files, and ${found.missing.length === 1 ? 'one is' : `${found.missing.length} are`} missing: ${found.missing.join('; ')}.`,
      'Select all three files together, or drop the whole folder.');
  }
  const features = await parseFeatures(found.features);
  const allBarcodes = await parseBarcodes(found.barcodes);
  const keptCells = chooseCells ? await chooseCells(allBarcodes) : null;

  let colMap = null;
  if (keptCells) {
    colMap = new Int32Array(allBarcodes.length).fill(-1);
    for (let r = 0; r < keptCells.length; r++) colMap[keptCells[r]] = r;
  } else {
    // No subsampling, but the length is still checked against the matrix.
    colMap = new Int32Array(allBarcodes.length);
    for (let c = 0; c < colMap.length; c++) colMap[c] = c;
  }
  const matrix = await parseMatrixMarket(found.matrix, { onProgress, signal, rowMap: features.rowMap, colMap });
  return {
    nCells: keptCells ? keptCells.length : allBarcodes.length,
    nGenes: features.ids.length,
    rows: matrix.rows, cols: matrix.cols, vals: matrix.vals, field: matrix.field,
    barcodes: keptCells ? Array.from(keptCells, (cell) => allBarcodes[cell]) : allBarcodes,
    geneIds: features.ids,
    geneSymbols: features.symbols,
    keptCells,
    inFile: { cells: allBarcodes.length, features: features.total, entries: matrix.declared.entries },
    droppedFeatures: features.dropped,
    names: { matrix: nameOf(found.matrix), barcodes: nameOf(found.barcodes), features: nameOf(found.features) },
  };
}
