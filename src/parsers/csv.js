// Reading a table of text: CSV, TSV or semicolon-separated, plain or gzipped.
//
// Two steps, because a table has to be understood before it can be read:
//   sniff(file)           looks at the start of the file and guesses its
//                         delimiter, whether it has a header, and what each
//                         column holds. The page shows the guess to the
//                         visitor, who can correct it.
//   parseCsv(file, plan)  reads the whole file the way the confirmed plan says.
//
// The format is RFC 4180 ("Common format and MIME type for comma-separated
// values (CSV) files", Shafranovich 2005): fields separated by a delimiter,
// records by line breaks, a field may be wrapped in double quotes, and inside
// quotes a delimiter or line break is ordinary text and a quote is written
// twice (""). Like every real CSV reader this one is more forgiving than the
// RFC: it takes \n as well as \r\n, tabs and semicolons as delimiters, and a
// byte order mark at the start.
//
// Numbers are parsed from the bytes (see bytes.js for why); strings are only
// made for names and labels.
//
// Nothing here touches the DOM. Tested in Node (test/parsers.test.js).

import { ParseError, nameOf, readHead, readLines, createLineSplitter, textOf, createGrowable, MAX_CELLS, MAX_GENES } from './bytes.js';
import { csrFromTriplets, MIN_COUNT_COLUMNS } from '../preprocess.js';

const QUOTE = 34;       // "
const SPACE = 32;
const TAB = 9;
const ZERO = 48;
const NINE = 57;
const MINUS = 45;
const PLUS = 43;
const DOT = 46;

// The delimiters that are tried, and what to call them.
export const DELIMITERS = [
  { value: ',', label: 'comma' },
  { value: '\t', label: 'tab' },
  { value: ';', label: 'semicolon' },
];

// What counts as "no value here", compared without regard to case.
const MISSING_TOKENS = new Set(['', 'na', 'nan', 'null', 'n/a', '#n/a']);   // compared in lower case

// A count table that is emptier than this is returned sparse (CSR): at 30%
// filled, 8 bytes per stored entry is still less than 4 bytes for every cell.
export const SPARSE_DENSITY = 0.3;

// A dense table may not need more memory than this. 5,000 cells x 20,000
// columns of 4-byte numbers is 400 MB; beyond that a tab can run out.
const MAX_DENSE_BYTES = 512 * 1024 * 1024;

// How much of the file sniff() reads: first this much, then more if that did
// not hold enough complete lines (a table with 20,000 columns has lines of
// 100 KB and more).
const SNIFF_BYTES = [64 * 1024, 1024 * 1024, 16 * 1024 * 1024];
const SNIFF_MIN_RECORDS = 6;
const PREVIEW_ROWS = 10;

// A 10x cell barcode: 12 or more of A, C, G, T, N, and usually "-1" after it.
const BARCODE = /^[ACGTN]{12,}(-\d+)?$/;

// Names that mark a whole-number column as a grouping and not a measurement.
const LABEL_NAME = /cluster|label|louvain|leiden|group|batch|type|class|sample|condition|donor|patient|stage|annotation/i;

/**********************************************
 *            Records and fields              *
 **********************************************/

// createFields()
// What it is for: the reusable workspace for cutting one record into fields:
//   three arrays that say, for field f, where it starts and ends in the
//   record's bytes and whether it was quoted. Reused for every record so that
//   reading a file allocates nothing per line.
// Output: { starts, ends, quoted, count }. quoted[f] is 0 (not quoted), 1
//   (quoted) or 2 (quoted, and it contains "" that must be turned into ").
function createFields(capacity = 64) {
  return { starts: new Int32Array(capacity), ends: new Int32Array(capacity), quoted: new Uint8Array(capacity), count: 0 };
}

// splitRecord(bytes, start, end, delimiter, fields)
// What it is for: finds the fields of one record, RFC 4180 style.
//   An unquoted field runs to the next delimiter; spaces around it are left
//   off. A field that starts with a double quote runs to the closing quote,
//   delimiters and all; a doubled quote inside it is one quote of text.
// Input:  bytes[start .. end) = the record, without its line end.
//         delimiter = its character code. fields = from createFields().
// Output: fields, filled in (fields.count is the number of fields). The
//   arrays are replaced by larger ones if the record has more fields than fit.
// Cost:   O(end - start) time, no allocation (unless the arrays must grow).
function splitRecord(bytes, start, end, delimiter, fields) {
  let count = 0;
  let at = start;
  for (;;) {
    if (count === fields.starts.length) {
      for (const key of ['starts', 'ends']) { const bigger = new Int32Array(2 * count); bigger.set(fields[key]); fields[key] = bigger; }
      const flags = new Uint8Array(2 * count); flags.set(fields.quoted); fields.quoted = flags;
    }
    let from = at;
    while (from < end && bytes[from] === SPACE) from++;          // leading spaces (a tab may be the delimiter: not skipped)
    if (from < end && bytes[from] === QUOTE) {
      // A quoted field: up to the quote that is not followed by another.
      let to = from + 1;
      let flag = 1;
      while (to < end) {
        if (bytes[to] === QUOTE) {
          if (to + 1 < end && bytes[to + 1] === QUOTE) { flag = 2; to += 2; continue; }   // "" = one quote of text
          break;
        }
        to++;
      }
      fields.starts[count] = from + 1;
      fields.ends[count] = to;
      fields.quoted[count] = flag;
      at = to + 1;
      while (at < end && bytes[at] !== delimiter) at++;           // anything between the closing quote and the delimiter is ignored
    } else {
      let to = from;
      while (to < end && bytes[to] !== delimiter) to++;
      at = to;
      while (to > from && bytes[to - 1] === SPACE) to--;          // trailing spaces
      fields.starts[count] = from;
      fields.ends[count] = to;
      fields.quoted[count] = 0;
    }
    count += 1;
    if (at >= end) break;
    at += 1;                                                       // step over the delimiter
    if (at === end) {                                              // the record ends with a delimiter: one more, empty, field
      if (count === fields.starts.length) continue;               // (grow first, at the top of the loop)
      fields.starts[count] = end; fields.ends[count] = end; fields.quoted[count] = 0;
      count += 1;
      break;
    }
  }
  fields.count = count;
  return fields;
}

// The text of field f of the record last split.
function fieldText(bytes, fields, f) {
  const text = textOf(bytes, fields.starts[f], fields.ends[f]);
  return fields.quoted[f] === 2 ? text.replaceAll('""', '"') : text;
}

// Is the field one of the tokens that mean "no value" (empty, NA, NaN, null)?
// Checked on the bytes for the two common cases, on the text otherwise.
function isMissing(bytes, start, end) {
  const length = end - start;
  if (length === 0) return true;
  if (length > 4) return false;
  return MISSING_TOKENS.has(textOf(bytes, start, end).toLowerCase());
}

// parseNumber(bytes, start, end)
// What it is for: the number written in bytes[start .. end), read digit by
//   digit. Handles what count tables and most measurement tables contain: an
//   optional sign, digits, an optional decimal part. Anything else that
//   might still be a number (an exponent such as 1.5e-3) goes through
//   Number(); what Number() does not take either comes back as NaN.
// Output: the number, or NaN if the field is not one ("Infinity" counts as
//         not). The fast path adds up decimal digits one by one, which can be
//         off in the 16th significant digit; the values end up in a
//         Float32Array, which keeps 7.
// Cost:   O(length), no allocation on the fast path.
export function parseNumber(bytes, start, end) {
  let at = start;
  if (at === end) return NaN;
  let negative = false;
  if (bytes[at] === MINUS) { negative = true; at++; } else if (bytes[at] === PLUS) at++;
  let value = 0;
  let digits = 0;
  while (at < end && bytes[at] >= ZERO && bytes[at] <= NINE) { value = value * 10 + (bytes[at] - ZERO); at++; digits++; }
  if (at < end && bytes[at] === DOT) {
    at++;
    let scale = 0.1;
    while (at < end && bytes[at] >= ZERO && bytes[at] <= NINE) { value += (bytes[at] - ZERO) * scale; scale *= 0.1; at++; digits++; }
  }
  if (at === end && digits > 0 && digits <= 15) return negative ? -value : value;   // 15 digits: all a double holds exactly
  // The slow road: exponents, very long numbers, and things that are not numbers.
  const text = textOf(bytes, start, end);
  if (!/^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$/.test(text)) return NaN;
  return Number(text);
}


/**********************************************
 *                  sniff                     *
 **********************************************/

// sniff(file)
// What it is for: a first look at a table, so the page can show the visitor
//   what it thinks the file is before reading all of it.
// How:    reads the first 64 KB (more if the lines are very long), cuts it
//   into records, and
//     - picks the delimiter (comma, tab or semicolon) that splits the most
//       records into the same number of fields, more than one;
//     - says there is a header if the first record holds no number, or if
//       its numbers are column NUMBERS (0, 1, 2, ... or 1, 2, 3, ...: what
//       pandas writes for a table whose columns have no names). A header
//       with one name fewer than the lines have fields is R's write.table,
//       which writes nothing over the row names: the names then belong to
//       the columns after the first (columnNames);
//     - types each column from the sampled rows: 'integer' (whole numbers
//       only), 'numeric', 'text', or 'empty' (nothing but missing values:
//       empty, NA, NaN, null, N/A). A column of numbers stays a column of
//       numbers if a few of its values are something else ("-", "inf", a
//       typo): at most STRAY_SHARE of them. The load then stops at that
//       value and names its line, where calling the whole column text
//       would silently turn a measurement into a label;
//     - notes a first column that just numbers the rows (rowNumbers: 0, 1,
//       2, ... or 1, 2, 3, ...), which is an id and not a measurement;
//     - guesses the orientation: if the header's names look like cell
//       barcodes (ACGT...-1), the cells are the columns.
// Input:  file = a Blob or File.
//         overrides = { delimiter, hasHeader }, both optional: what the
//           visitor said the file is, where the guess was wrong. A value
//           given here is used as it is, and the rest is worked out from it.
// Output: a promise of
//   { name, size, delimiter, hasHeader, quoted,
//     nColumns,
//     header: string[],                 the column names (or "Column 1", ...)
//     rows: string[][],                 the first 10 data rows, as text
//     sampledRows,                      how many data rows the guess is based on
//     complete,                         true if that was the whole file
//     estimatedRows,                    data rows in the whole file (exact if complete; null if unknown)
//     columns: [{ index, name, type, distinct, examples: string[], missing, rowNumbers }],
//                                       distinct = different values among the sampled rows;
//                                       rowNumbers = the column just counts the rows
//     orientation: 'cellsAsRows' | 'cellsAsColumns',
//     plan }                            defaultPlan(...) of all the above
//   Throws a ParseError for an empty file.
// Cost:   O(bytes sampled) time and memory, at most 16 MB.
export async function sniff(file, overrides = {}) {
  const name = nameOf(file);
  let sample = null;
  let records = null;
  for (const bytes of SNIFF_BYTES) {
    sample = await readHead(file, bytes);
    records = sampleRecords(sample);
    if (sample.complete || records.length >= SNIFF_MIN_RECORDS) break;
  }
  if (records.length === 0) {
    throw new ParseError(name, null, 'the file is empty.', 'Choose a CSV or TSV file with one line per cell (or per gene) and a header line.');
  }

  // --- delimiter: the candidate with the most records agreeing on a field count above 1
  const fields = createFields();
  let delimiter = ',';
  let best = -1;
  let nColumns = 1;
  const forced = typeof overrides.delimiter === 'string' && overrides.delimiter.length === 1;
  for (const candidate of forced ? [{ value: overrides.delimiter }] : DELIMITERS) {
    const code = candidate.value.charCodeAt(0);
    const tally = new Map();                             // field count -> how many records have it
    for (const record of records) {
      const count = splitRecord(record, 0, record.length, code, fields).count;
      tally.set(count, (tally.get(count) || 0) + 1);
    }
    let modal = 1, agreeing = 0;
    for (const [count, times] of tally) if (times > agreeing || (times === agreeing && count > modal)) { modal = count; agreeing = times; }
    const score = modal > 1 || forced ? agreeing * 1000 + Math.min(modal, 999) : 0;   // agreement first, then width
    if (score > best) { best = score; delimiter = candidate.value; nColumns = modal; }
  }
  const code = delimiter.charCodeAt(0);

  // --- the records as text, keeping only those with the modal number of fields for typing
  const table = records.map((record) => {
    splitRecord(record, 0, record.length, code, fields);
    return Array.from({ length: fields.count }, (_, f) => fieldText(record, fields, f));
  });
  const numberOf = (text) => { const bytes = encoder.encode(text); return parseNumber(bytes, 0, bytes.length); };
  const missing = (text) => MISSING_TOKENS.has(text.trim().toLowerCase());

  // --- header: the first record holds no number, or only column numbers.
  // (A table of text only is taken to have one as well: a file without
  // column names is the rarer case, and the visitor can untick "has a
  // header" in the preview.)
  const hasHeader = typeof overrides.hasHeader === 'boolean'
    ? overrides.hasHeader
    : !table[0].some((text) => !missing(text) && !Number.isNaN(numberOf(text))) || isNumberedHeader(table[0], table.slice(1), numberOf);
  const dataRows = (hasHeader ? table.slice(1) : table).filter((row) => row.length === nColumns);
  const header = columnNames(hasHeader ? table[0] : null, nColumns);

  // --- columns
  const columns = header.map((columnName, index) => {
    let integer = true, numbers = 0, others = 0, missingCount = 0;
    let rowNumbers = dataRows.length >= 3;             // 0, 1, 2, ... or 1, 2, 3, ... down the sampled rows?
    let firstNumber = NaN;
    const seen = new Set();
    for (let r = 0; r < dataRows.length; r++) {
      const text = dataRows[r][index];
      if (missing(text)) { missingCount += 1; rowNumbers = false; continue; }
      seen.add(text);
      const value = numberOf(text);
      if (Number.isNaN(value)) { others += 1; rowNumbers = false; continue; }
      numbers += 1;
      if (value !== Math.floor(value)) integer = false;
      if (r === 0) firstNumber = value;
      if (value !== firstNumber + r) rowNumbers = false;
    }
    // Numbers, even if a few values are something else (see STRAY_SHARE).
    const numeric = numbers > 0 && others <= STRAY_SHARE * (numbers + others);
    let type = 'text';
    if (seen.size === 0) type = 'empty';
    else if (numeric && integer) type = 'integer';
    else if (numeric) type = 'numeric';
    rowNumbers = rowNumbers && type === 'integer' && (firstNumber === 0 || firstNumber === 1);
    return { index, name: columnName, type, distinct: seen.size, examples: Array.from(seen).slice(0, 3), missing: missingCount, rowNumbers };
  });

  // --- orientation: barcodes across the top mean one column per cell
  const barcodeNames = header.slice(1).filter((text) => BARCODE.test(text)).length;
  const orientation = hasHeader && nColumns > 2 && barcodeNames >= (nColumns - 1) / 2 ? 'cellsAsColumns' : 'cellsAsRows';

  // --- how many data rows the whole file has
  let estimatedRows = null;
  if (sample.complete) estimatedRows = dataRows.length;
  else if (!/\.gz$/i.test(name) && records.length > 1) {
    const bytesPerRecord = records.reduce((sum, record) => sum + record.length + 1, 0) / records.length;
    estimatedRows = Math.max(dataRows.length, Math.round(file.size / bytesPerRecord) - (hasHeader ? 1 : 0));
  }

  const result = {
    name, size: file.size, delimiter, hasHeader,
    quoted: sample.bytes.includes(QUOTE),
    nColumns, header,
    rows: dataRows.slice(0, PREVIEW_ROWS),
    sampledRows: dataRows.length,
    complete: sample.complete,
    estimatedRows, columns, orientation,
  };
  result.plan = defaultPlan(result);
  return result;
}

const encoder = new TextEncoder();

// The share of a column's sampled values that may be something other than a
// number while the column still counts as numbers. One "N/A" or "-" in a
// thousand measurements is a slip to be reported, not a reason to treat the
// measurements as names.
const STRAY_SHARE = 0.1;

// A first column of whole numbers with one of these names is an id, not a
// measurement. "Column 1" is the name given to a column whose header field
// is empty, which is how pandas writes an index that has no name.
const ID_NAME = /^(column 1|unnamed.*|ids?|cells?|cell[_ .]?(ids?|names?)|index|barcodes?|obs[_ .]?names?|names?|row[_ .]?names?)$/i;

// columnNames(headerFields, nColumns)
// What it is for: the name of every column, the same way everywhere a table
//   is read (the preview, the full parse, a metadata table), so that what the
//   preview calls a column is what an error message and a label column call it.
// Rules:  no header at all (null): "Column 1", "Column 2", ...
//         an empty name: "Column N" for that column.
//         one name fewer than there are columns: R's write.table, which
//         writes no name over the row names. The names belong to the columns
//         after the first, and the first is "Column 1".
// Input:  headerFields = the fields of the header line as text, or null;
//         nColumns = fields per data line.
// Output: string[nColumns].
// Cost:   O(nColumns).
export function columnNames(headerFields, nColumns) {
  const shift = headerFields && headerFields.length === nColumns - 1 ? 1 : 0;
  return Array.from({ length: nColumns }, (_, c) => {
    const text = headerFields && c >= shift ? headerFields[c - shift] : undefined;
    return text !== undefined && text.trim() !== '' ? text : `Column ${c + 1}`;
  });
}

// isNumberedHeader(first, rows, numberOf)
// What it is for: tells a header whose names are numbers from a first line
//   of data. pandas names the columns of a table without column names 0, 1,
//   2, ..., and R writes V1, V2 or 1, 2, 3: `pd.DataFrame(pcs).to_csv()`
//   starts with ",0,1,2,...,49". Read as data, that line would become a cell
//   far away from all the others.
// Rule:   every number in the first record is a whole number written with
//   digits only, and in order they count up by one, and either they start
//   at 0 (pandas) or another field of the record is not a number (the
//   index's name, or its empty place: ",1,2,3" or "cell,1,2,3"). A first
//   line "1,2,3" on its own is taken as data. With only two numbers, a
//   value with a decimal point further down is needed as well.
// Input:  first = the first record's fields as text; rows = the records
//         after it; numberOf(text) = the number a field holds, or NaN.
// Output: boolean.
// Cost:   O(fields), plus O(sampled values) in the two-number case.
export function isNumberedHeader(first, rows, numberOf) {
  const counted = [];
  let others = 0;
  for (const field of first) {
    const text = field.trim();
    if (/^\d+$/.test(text)) counted.push(Number(text));
    else if (text !== '' && !Number.isNaN(numberOf(text))) return false;   // 1.5, -2, 1e3: a measurement, so this is data
    else others += 1;                                                    // text, or empty
  }
  if (counted.length < 2 || counted[0] > 1) return false;
  for (let i = 1; i < counted.length; i++) if (counted[i] !== counted[0] + i) return false;
  if (counted[0] === 1 && others === 0) return false;              // "1,2,3": as likely a line of data
  if (counted.length >= 3) return true;
  return rows.some((row) => row.some((text) => { const value = numberOf(text); return !Number.isNaN(value) && value !== Math.floor(value); }));
}

// The complete records at the start of a file, each as its own Uint8Array.
// If the sample is not the whole file, its last record may be cut off and is
// left out. Blank lines are left out too.
function sampleRecords({ bytes, complete }) {
  const records = [];
  const splitter = createLineSplitter((line, start, end) => { if (end > start) records.push(line.slice(start, end)); }, { quoted: true });
  splitter.push(bytes);
  if (complete) splitter.end();
  return records;
}

// defaultPlan(sniffed)
// What it is for: the plan parseCsv would follow if the visitor changed
//   nothing: every column gets a role from what the sniffer saw.
// Rules, for a table with one row per cell (cellsAsRows):
//   id       the first text column whose sampled values are all different
//            (barcodes, cell names);
//   label    every other text column, and every whole-number column with at
//            most 30 different values whose name sounds like a grouping
//            (cluster, batch, type, ...). In a table that looks like a count
//            matrix (200 or more whole-number columns) no number column is
//            ever a label: every gene has few different values;
//   feature  every other 'integer' or 'numeric' column;
//   ignored  'empty' columns.
// For a table with one column per cell (cellsAsColumns): the first column is
//   the id (gene names), every other column is a feature (a cell), and there
//   are no labels (a label is a property of a cell, which is a column here).
// Input:  what sniff() found (before its own `plan` field is set).
// Output: { delimiter, hasHeader, orientation, idColumn (index or null),
//           featureColumns: number[], labelColumns: number[],
//           missing: 'reject' }
// Cost:   O(columns).
export function defaultPlan({ delimiter, hasHeader, orientation, columns, sampledRows }) {
  if (orientation === 'cellsAsColumns') {
    return {
      delimiter, hasHeader, orientation,
      idColumn: columns.length > 0 && columns[0].type === 'text' ? 0 : null,
      featureColumns: columns.filter((column) => column.index > 0 || column.type !== 'text').filter((column) => column.type !== 'empty').map((column) => column.index),
      labelColumns: [],
      missing: 'reject',
    };
  }
  let idColumn = columns.find((column) => column.type === 'text' && column.distinct === sampledRows - column.missing && column.distinct > 1);
  // No column of names: a first column of whole numbers, all different, that
  // counts the rows (pandas' default index) or is called what an id is
  // called, is the id. Used as a measurement it would be by far the largest
  // one, and the picture would be a picture of the row number.
  const first = columns[0];
  if (!idColumn && first && first.type === 'integer' && first.missing === 0 && first.distinct === sampledRows && sampledRows > 1
      && (first.rowNumbers || (hasHeader && ID_NAME.test(first.name)))) idColumn = first;   // without a header every first column is "Column 1"
  const wholeNumberColumns = columns.filter((column) => column.type === 'integer').length;
  const countsLike = wholeNumberColumns >= MIN_COUNT_COLUMNS;
  const featureColumns = [], labelColumns = [];
  for (const column of columns) {
    if (column === idColumn || column.type === 'empty') continue;
    if (column.type === 'text') labelColumns.push(column.index);
    else if (column.type === 'integer' && !countsLike && column.distinct <= 30 && LABEL_NAME.test(column.name)) labelColumns.push(column.index);
    else featureColumns.push(column.index);
  }
  return { delimiter, hasHeader, orientation, idColumn: idColumn ? idColumn.index : null, featureColumns, labelColumns, missing: 'reject' };
}


/**********************************************
 *                 parseCsv                   *
 **********************************************/

// parseCsv(file, plan, { onProgress, signal, chooseCells })
// What it is for: reads a whole table the way a confirmed plan says, into
//   typed arrays with one row per cell.
// The plan (from sniff().plan, possibly edited by the visitor):
//   { delimiter,                        ',' | '\t' | ';'
//     hasHeader,
//     orientation,                      'cellsAsRows': a line per cell, a column per measurement;
//                                       'cellsAsColumns': a line per gene, a column per cell
//                                       (common for count matrices; the header then holds the barcodes)
//     idColumn,                         column index of the row names, or null
//     featureColumns: number[],         the columns holding numbers
//     labelColumns: number[],           the columns holding categories (cellsAsRows only)
//     missing }                         a missing value (empty, NA, NaN, null) in a feature column:
//                                       'reject' = stop with an error; 'dropRows' = leave out that
//                                       line of the file; 'zero' = read it as 0
// How:    two passes over the file.
//   Pass 1 only cuts records into fields. It counts the lines, checks that
//   every line has as many fields as the first, reads the label columns, and
//   (for 'dropRows') notes which lines have a missing value. After it, the
//   number of cells is known, so chooseCells can pick which to keep.
//   Pass 2 parses the numbers, for the kept cells only. Non-zero values are
//   collected sparsely; at the end they become
//     - a CSR matrix of counts, if every value is a whole number that is not
//       negative, there are at least 200 feature columns, and fewer than 30%
//       of the cells of the table are filled (memory: a count matrix is
//       mostly zeros);
//     - a dense Float32Array otherwise.
//   Reading twice costs about a third more time than reading once, and buys
//   exact subsampling (also by category) with memory for the kept cells only.
//   A cellsAsColumns table is transposed while it streams: each line adds one
//   gene's values to the cells.
// Input:  file = a Blob or File; plan as above.
//         chooseCells({ n, labels }) = optional; given the number of cells
//           and their label columns ([{ name, codes: Int32Array(n),
//           categories }]), returns (or resolves to) an Int32Array of cell
//           numbers to keep, rising, or null to keep all.
//         onProgress(done, total), signal: as readChunks; `done` covers both
//           passes (pass 1 is counted as 30% of the work).
// Output: a promise of
//   { n, d,                             cells kept, feature columns
//     values: Float32Array(n * d) | null,       dense, row after row ...
//     counts: CSR | null,                       ... or sparse counts: exactly one of the two is set
//     integerCounts,                    true if every value is a whole number >= 0
//     featureNames: string[d],
//     ids: string[n] | null,
//     labels: [{ name, codes: Int32Array(n), categories: string[] }],
//     inFile: { cells, lines },         cells before choosing; lines of the file read
//     droppedLines,                     lines left out because of missing values
//     keptCells: Int32Array | null }
//   Throws a ParseError naming the file, the line and the fix for: a line
//   with the wrong number of fields, a value in a feature column that is not
//   a number, a missing value under 'reject', a file with a header and
//   nothing else, a plan that names no feature column, a table too large.
// Cost:   O(file size) time, twice. Memory: 8 bytes per kept non-zero value
//   (12 while a cellsAsColumns table streams), plus the result.
export async function parseCsv(file, plan, { onProgress = null, signal = null, chooseCells = null } = {}) {
  const name = nameOf(file);
  const delimiter = plan.delimiter.charCodeAt(0);
  const byColumns = plan.orientation === 'cellsAsColumns';
  if (!plan.featureColumns || plan.featureColumns.length === 0) {
    throw new ParseError(name, null, 'no column is marked as holding numbers.', 'In the preview, give at least one column the role "feature".');
  }
  const d0 = plan.featureColumns.length;
  const progress = (share) => (done, total) => { if (onProgress) onProgress(Math.round(total * share(done / Math.max(1, total))), total); };

  // ----------------------------------------------------------------- pass 1
  const fields = createFields();
  let nColumns = -1;                      // fields per line, fixed by the first data line
  let headerFields = null;                // the header line's fields, as text
  let header = null;                      // column names (columnNames), once nColumns is known
  let lines = 0;                          // data lines seen
  let droppedLines = 0;
  const dropped = plan.missing === 'dropRows' ? createGrowable(Uint8Array) : null;   // per data line: 1 = has a missing value
  const labelColumns = byColumns ? [] : plan.labelColumns || [];
  const labelCodes = labelColumns.map(() => createGrowable(Int32Array));
  const labelNames = labelColumns.map(() => new Map());                              // category text -> code
  let maxColumn = plan.idColumn === null || plan.idColumn === undefined ? 0 : plan.idColumn;   // the last column the plan names
  for (const column of plan.featureColumns) if (column > maxColumn) maxColumn = column;
  for (const column of labelColumns) if (column > maxColumn) maxColumn = column;

  await readLines(file, (bytes, start, end, line) => {
    if (start === end) return;                                   // blank lines are skipped
    splitRecord(bytes, start, end, delimiter, fields);
    if (plan.hasHeader && headerFields === null) {               // the header: the first line that is not blank
      headerFields = Array.from({ length: fields.count }, (_, c) => fieldText(bytes, fields, c));
      return;
    }
    if (nColumns < 0) {
      nColumns = fields.count;
      // A header with one name fewer than this is R's write.table (columnNames); any other difference is a fault.
      if (headerFields && headerFields.length !== nColumns && headerFields.length !== nColumns - 1) {
        throw new ParseError(name, line, `this line has ${nColumns.toLocaleString('en-US')} fields, but the first line has ${headerFields.length.toLocaleString('en-US')}.`,
          'Look at that line for a missing or extra delimiter, or a double quote that is never closed.');
      }
      if (maxColumn >= nColumns) {
        throw new ParseError(name, line, `the plan refers to column ${maxColumn + 1}, but this line has only ${nColumns} fields.`,
          'The delimiter is probably wrong: pick another one in the preview.');
      }
    } else if (fields.count !== nColumns) {
      throw new ParseError(name, line, `this line has ${fields.count.toLocaleString('en-US')} fields, but the first line has ${(headerFields ? headerFields.length : nColumns).toLocaleString('en-US')}${headerFields && headerFields.length !== nColumns ? ` names and the lines after it ${nColumns.toLocaleString('en-US')} fields` : ''}.`,
        'Look at that line for a missing or extra delimiter, or a double quote that is never closed.');
    }
    let hasMissing = false;
    if (dropped) {
      for (let c = 0; c < d0 && !hasMissing; c++) {
        const f = plan.featureColumns[c];
        if (isMissing(bytes, fields.starts[f], fields.ends[f])) hasMissing = true;
      }
      dropped.push(hasMissing ? 1 : 0);
      if (hasMissing) droppedLines += 1;
    }
    if (!hasMissing) {
      for (let l = 0; l < labelColumns.length; l++) {
        const f = labelColumns[l];
        const text = isMissing(bytes, fields.starts[f], fields.ends[f]) ? '(missing)' : fieldText(bytes, fields, f);
        let code = labelNames[l].get(text);
        if (code === undefined) { code = labelNames[l].size; labelNames[l].set(text, code); }
        labelCodes[l].push(code);
      }
    }
    lines += 1;
  }, { onProgress: progress((share) => 0.3 * share), signal, quoted: true });

  if (nColumns < 0 && headerFields === null) throw new ParseError(name, null, 'the file is empty.', 'Choose a CSV or TSV file with one line per cell (or per gene).');
  if (lines === 0) {
    throw new ParseError(name, null, 'the file has a header line but no data lines.',
      'Check that the export finished: after the header there should be one line per cell (or per gene).');
  }
  header = columnNames(headerFields, nColumns);
  const keptLines = lines - droppedLines;
  if (keptLines === 0) {
    throw new ParseError(name, null, 'every line has a missing value in a feature column, so none is left.',
      'Choose "treat missing values as 0" instead of "drop rows", or mark the column that is mostly empty as "ignore".');
  }

  // How many cells and features the file has, and which cells to keep.
  const cellsInFile = byColumns ? d0 : keptLines;
  const featuresInFile = byColumns ? keptLines : d0;
  if (cellsInFile > MAX_CELLS || featuresInFile > MAX_GENES) {
    throw new ParseError(name, null,
      `the table has ${cellsInFile.toLocaleString('en-US')} cells x ${featuresInFile.toLocaleString('en-US')} columns; this page reads at most ${MAX_CELLS.toLocaleString('en-US')} x ${MAX_GENES.toLocaleString('en-US')}.`,
      byColumns ? 'If the lines are cells and not genes, switch the orientation in the preview. Otherwise cut the table down first.' : 'If the columns are cells and not measurements, switch the orientation in the preview. Otherwise cut the table down first.');
  }
  const droppedFlags = dropped ? dropped.take() : null;         // per data line: 1 = left out
  const allLabels = labelColumns.map((f, l) => ({ name: header[f], codes: labelCodes[l].take(), categories: Array.from(labelNames[l].keys()) }));
  const keptCells = chooseCells ? await chooseCells({ n: cellsInFile, labels: allLabels }) : null;
  const n = keptCells ? keptCells.length : cellsInFile;
  const d = featuresInFile;

  // cellSlot[c] = where cell c of the file goes in the result, or -1.
  const cellSlot = new Int32Array(cellsInFile);
  if (keptCells) { cellSlot.fill(-1); for (let r = 0; r < n; r++) cellSlot[keptCells[r]] = r; } else { for (let c = 0; c < cellsInFile; c++) cellSlot[c] = c; }

  // ----------------------------------------------------------------- pass 2
  // Non-zero values as (cell, feature, value). For cellsAsRows they arrive
  // cell by cell and feature by feature, which is already CSR order.
  const cellOf = byColumns ? createGrowable(Int32Array, 1 << 16) : null;
  const featureOf = createGrowable(d <= 65536 ? Uint16Array : Uint32Array, 1 << 16);
  const valueOf = createGrowable(Float32Array, 1 << 16);
  const indptr = byColumns ? null : new Uint32Array(n + 1);
  const ids = plan.idColumn === null || plan.idColumn === undefined ? null : new Array(byColumns ? d : n);
  const zeroMissing = plan.missing === 'zero';
  let integerCounts = true;
  let dataLine = 0;                       // data lines seen, dropped ones included
  let keptLine = 0;                       // data lines seen that were not dropped
  let seenHeader = !plan.hasHeader;

  await readLines(file, (bytes, start, end, line) => {
    if (start === end) return;
    if (!seenHeader) { seenHeader = true; return; }
    const lineIndex = dataLine++;
    if (droppedFlags && droppedFlags[lineIndex] === 1) return;
    const row = keptLine++;                                         // this line's number among the kept lines
    const slot = byColumns ? row : cellSlot[row];                   // cellsAsRows: the cell's place in the result
    if (slot < 0) return;                                           // a cell outside the subsample: skip the whole line
    splitRecord(bytes, start, end, delimiter, fields);
    if (ids) ids[slot] = fieldText(bytes, fields, plan.idColumn);

    for (let c = 0; c < d0; c++) {
      const f = plan.featureColumns[c];
      const from = fields.starts[f], to = fields.ends[f];
      if (to - from === 1 && bytes[from] === ZERO) continue;        // "0": by far the most common field of a count table
      const target = byColumns ? cellSlot[c] : slot;                // cellsAsColumns: column c is cell c
      if (target < 0) continue;
      let value = parseNumber(bytes, from, to);
      if (Number.isNaN(value)) {
        const columnName = header[f];
        if (isMissing(bytes, from, to)) {
          if (!zeroMissing) {
            throw new ParseError(name, line, `the value in column "${columnName}" is missing (${to === from ? 'empty' : `"${textOf(bytes, from, to)}"`}).`,
              'In the preview, choose "drop rows with missing values" or "treat missing values as 0", or fill the value in.');
          }
          value = 0;
        } else {
          throw new ParseError(name, line, `"${textOf(bytes, from, Math.min(to, from + 40))}" in column "${columnName}" is not a number.`,
            byColumns ? 'If this column is not a cell, give it the role "ignore" (or "id") in the preview; otherwise correct the value.'
              : 'In the preview, give that column the role "label" or "ignore", or correct the value.');
        }
      }
      if (value === 0) continue;
      // Not counts if negative, fractional, or too large for the 32-bit store of counts.
      if (integerCounts && (value < 0 || value !== Math.floor(value) || value > 4294967295)) integerCounts = false;
      if (byColumns) cellOf.push(target);
      featureOf.push(byColumns ? row : c);
      valueOf.push(value);
    }
    if (!byColumns) indptr[slot + 1] = valueOf.length();
  }, { onProgress: progress((share) => 0.3 + 0.7 * share), signal, quoted: true });

  // ------------------------------------------------------------- the result
  const nnz = valueOf.length();
  const sparse = integerCounts && d >= MIN_COUNT_COLUMNS && nnz < SPARSE_DENSITY * n * d;
  let values = null, counts = null;
  if (sparse) {
    const data = Uint32Array.from(valueOf.take());
    counts = byColumns
      ? csrFromTriplets(n, d, cellOf.take(), featureOf.take(), data)
      : { nRows: n, nCols: d, nnz, indptr, indices: featureOf.take(), data };
  } else {
    if (n * d * 4 > MAX_DENSE_BYTES) {
      throw new ParseError(name, null,
        `the table is ${n.toLocaleString('en-US')} cells x ${d.toLocaleString('en-US')} columns of numbers that are not sparse counts: too large to hold in memory here.`,
        'Reduce the number of columns first (for example to principal components), or lower the number of cells to keep.');
    }
    values = new Float32Array(n * d);
    const featureIndex = featureOf.take(), value = valueOf.take();
    if (byColumns) {
      const cell = cellOf.take();
      for (let at = 0; at < nnz; at++) values[cell[at] * d + featureIndex[at]] = value[at];
    } else {
      for (let i = 0; i < n; i++) for (let at = indptr[i]; at < indptr[i + 1]; at++) values[i * d + featureIndex[at]] = value[at];
    }
  }

  // Names and labels of the kept cells.
  let featureNames, cellIds;
  if (byColumns) {
    featureNames = ids || Array.from({ length: d }, (_, j) => `Row ${j + 1}`);
    const all = plan.featureColumns.map((f) => header[f]);
    cellIds = keptCells ? Array.from(keptCells, (c) => all[c]) : all;
  } else {
    featureNames = plan.featureColumns.map((f) => header[f]);
    cellIds = ids;
  }
  const labels = allLabels.map(({ name: labelName, codes, categories }) => ({
    name: labelName,
    codes: keptCells ? Int32Array.from(keptCells, (c) => codes[c]) : Int32Array.from(codes),
    categories,
  }));

  return {
    n, d, values, counts, integerCounts, featureNames, ids: cellIds, labels,
    inFile: { cells: cellsInFile, lines },
    droppedLines, keptCells,
  };
}

// readTable(file, { delimiter, hasHeader })
// What it is for: a small table read whole, as text: a metadata file with a
//   line per cell. (Not for the count matrix: every field becomes a string.)
// Input:  delimiter and hasHeader as sniff() found them.
// Output: a promise of { header: string[], rows: string[][], lines: number[] }
//   where lines[r] is the line of the file row r came from (for messages).
//   Throws a ParseError for a line with the wrong number of fields.
// Cost:   O(file size) time, several times the file size in memory.
export async function readTable(file, { delimiter, hasHeader }) {
  const name = nameOf(file);
  const code = delimiter.charCodeAt(0);
  const fields = createFields();
  const rows = [], lines = [];
  let headerFields = null;
  let nColumns = -1;
  await readLines(file, (bytes, start, end, line) => {
    if (start === end) return;
    splitRecord(bytes, start, end, code, fields);
    const row = Array.from({ length: fields.count }, (_, f) => fieldText(bytes, fields, f));
    if (hasHeader && headerFields === null) { headerFields = row; return; }
    // The header may have one name fewer than the lines have fields (R's write.table: see columnNames).
    const expected = nColumns >= 0 ? nColumns : headerFields ? headerFields.length : fields.count;
    if (nColumns < 0 && headerFields && fields.count === headerFields.length + 1) nColumns = fields.count;
    else if (fields.count !== expected) {
      throw new ParseError(name, line, `this line has ${fields.count} fields, but the first line has ${headerFields ? headerFields.length : expected}.`,
        'Look at that line for a missing or extra delimiter, or a double quote that is never closed.');
    } else nColumns = fields.count;
    rows.push(row);
    lines.push(line);
  }, { quoted: true });
  if (nColumns < 0 && headerFields === null) throw new ParseError(name, null, 'the file is empty.', 'Choose a CSV or TSV file with a header line and one line per cell.');
  if (nColumns < 0) nColumns = headerFields.length;            // a header and no lines
  return { header: columnNames(headerFields, nColumns), rows, lines };
}
