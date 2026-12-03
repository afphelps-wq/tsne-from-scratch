// Preprocessing: from raw counts, or from any table of numbers, to the (up to)
// 50 numbers per cell that the tabs work on.
//
// Everything here is a pure function: typed arrays in, typed arrays out, no
// DOM, no worker, no randomness that is not seeded. src/ingest.js strings the
// functions together; test/preprocess.test.js checks each one against small
// examples worked out by hand and against scanpy's results on
// test/fixtures/tiny_10x (test/fixtures/reference.json).
//
// The counts path follows scanpy's standard workflow (Wolf, Angerer & Theis
// 2018, "SCANPY: large-scale single-cell gene expression data analysis",
// Genome Biology 19:15), which is also the classic Seurat workflow:
//
//   scanpy                                      here
//   sc.pp.filter_cells(min_genes=200)           qcFilter
//   sc.pp.filter_genes(min_cells=3)             qcFilter
//   sc.pp.normalize_total(target_sum=1e4)       normalizeLog1p
//   sc.pp.log1p                                 normalizeLog1p
//   sc.pp.highly_variable_genes(flavor='seurat', n_top_genes=2000)
//                                               highlyVariableGenes
//   sc.pp.scale(max_value=10)                   scaleDense
//   sc.tl.pca(n_comps=50)                       randomizedPCA
//
// Where this file differs from scanpy, on purpose:
//   1. Library size. scanpy's tutorial calls normalize_total AFTER filter_genes,
//      so each cell's total leaves out the counts of the genes that were just
//      removed. Here the total is taken over ALL genes, before genes are
//      filtered (qcFilter returns it), because that is what "library size"
//      means in data/genes2000.json and what ZIFA is given. Genes seen in fewer
//      than 3 cells hold very few counts, so the two totals differ by a
//      handful of counts out of thousands.
//   2. PCA solver. scanpy uses ARPACK (an exact, iterative eigensolver).
//      randomizedPCA is the randomized subspace iteration of Halko, Martinsson
//      & Tropp 2011, which is approximate: how close it gets depends on how
//      fast the data's singular values fall off and on the number of power
//      iterations. Small noisy data has a nearly flat spectrum and needs more
//      of them; choosePowerIters picks the number so that small data gets
//      more passes (they are cheap there). On the 277-cell fixture, 10 passes
//      reach a cosine above 0.9999 with scanpy for each of the first five
//      components; the default 4 reach 0.999 for the first two only.
//   3. Sign of the components. An eigenvector is only defined up to its sign.
//      scanpy flips each one so that its largest loading in absolute value is
//      positive (sklearn's svd_flip); randomizedPCA does the same.
//   4. Highly variable genes: exactly nTop are returned, where scanpy
//      returns more when values tie at the cutoff (highlyVariableGenes lists
//      this and one difference in rounding).
//
// The matrix types used throughout:
//   CSR ("compressed sparse row"), cells as rows, genes as columns:
//     { nRows, nCols, nnz, indptr, indices, data }
//     Row i owns the entries from indptr[i] up to (not including) indptr[i + 1];
//     indices[at] is the column of entry `at` and data[at] its value. Within a
//     row the columns are in rising order and no zero is stored. This is the
//     layout parseCsr in data.js returns for data/counts2000.bin.
//   Dense: a Float32Array of n * d numbers, row after row (cell i's value in
//     column j is X[i * d + j]).

import { mulberry32, randn } from './tsne.js';

// The message of the Error a function that is still to be written throws.
// Callers compare against it to tell "not written yet" from a real failure.
const NOT_WRITTEN = 'TODO: implement';

/**********************************************
 *        1. Sparse matrix building           *
 **********************************************/

// csrFromTriplets(nRows, nCols, rows, cols, vals)
// What it is for: a file of counts usually arrives as a list of
//   (row, column, value) triplets in no useful order ("COO", coordinate
//   format; a Matrix Market file is exactly this). This builds the CSR matrix
//   the rest of the page reads.
// How: two counting sorts, which is a radix sort with the column as the low
//   digit and the row as the high digit. Pass 1 puts the entries in column
//   order. Pass 2 distributes them over the rows, taking them in that column
//   order; a counting sort keeps equal keys in the order it met them, so each
//   row ends up with its columns rising. Pass 3 walks every row once, adds up
//   entries that name the same cell of the matrix, and drops any that are
//   (or add up to) zero.
// Input:  nRows, nCols = the matrix size.
//         rows, cols   = typed arrays of nnz row and column numbers, 0-based.
//         vals         = typed array of nnz values (Uint32Array for counts,
//                        Float32Array for anything else).
// Output: CSR. indptr is a Uint32Array(nRows + 1); indices is a Uint16Array
//         when nCols fits (at most 65,536 columns), else a Uint32Array; data
//         has the same type as vals. nnz is the number of entries left after
//         merging and dropping.
//         Throws a RangeError naming the first triplet that is outside the matrix.
// Cost:   O(nnz + nRows + nCols) time. Memory: the output, plus one Uint32Array
//         of nnz entry numbers and one Uint32Array of nCols + 1 while it runs.
export function csrFromTriplets(nRows, nCols, rows, cols, vals) {
  const total = vals.length;
  if (rows.length !== total || cols.length !== total) {
    throw new RangeError(`rows, cols and vals must have the same length, got ${rows.length}, ${cols.length} and ${total}`);
  }

  // Pass 1: entry numbers in column order. columnStart[j] = how many entries
  // have a column below j, which is where column j's entries begin.
  const columnStart = new Uint32Array(nCols + 1);
  const indptr = new Uint32Array(nRows + 1);
  for (let t = 0; t < total; t++) {
    const r = rows[t], c = cols[t];
    if (!(r >= 0 && r < nRows && c >= 0 && c < nCols)) {
      throw new RangeError(`entry ${t} is at row ${r}, column ${c}, outside a ${nRows} x ${nCols} matrix`);
    }
    columnStart[c + 1] += 1;
    indptr[r + 1] += 1;                              // counted here too, for pass 2
  }
  for (let j = 0; j < nCols; j++) columnStart[j + 1] += columnStart[j];
  for (let i = 0; i < nRows; i++) indptr[i + 1] += indptr[i];
  const byColumn = new Uint32Array(total);
  for (let t = 0; t < total; t++) byColumn[columnStart[cols[t]]++] = t;   // columnStart[j] ends up as the END of column j

  // Pass 2: distribute over the rows, in column order. next[i] is the next
  // free slot of row i; it reuses columnStart's memory when that is big enough.
  const next = nCols + 1 >= nRows ? columnStart.subarray(0, nRows) : new Uint32Array(nRows);
  for (let i = 0; i < nRows; i++) next[i] = indptr[i];
  const Indices = nCols <= 65536 ? Uint16Array : Uint32Array;
  const indices = new Indices(total);
  const data = new vals.constructor(total);
  for (let s = 0; s < total; s++) {
    const t = byColumn[s];
    const at = next[rows[t]]++;
    indices[at] = cols[t];
    data[at] = vals[t];
  }

  // Pass 3: merge duplicates and drop zeros, compacting toward the front.
  // `write` never overtakes `read`, so this is safe in place.
  let write = 0;
  let read = 0;
  for (let i = 0; i < nRows; i++) {
    const end = indptr[i + 1];
    indptr[i] = write;                               // row i now starts here
    while (read < end) {
      const column = indices[read];
      let sum = data[read];
      read += 1;
      while (read < end && indices[read] === column) { sum += data[read]; read += 1; }   // the same cell again: add
      if (sum !== 0) { indices[write] = column; data[write] = sum; write += 1; }
    }
  }
  indptr[nRows] = write;
  // subarray: a view of the front part, no copy. (The unused tail stays
  // allocated until the matrix is dropped; it is only there if the input had
  // duplicates or zeros.)
  return { nRows, nCols, nnz: write, indptr, indices: indices.subarray(0, write), data: data.subarray(0, write) };
}

// csrTranspose(csr)
// What it is for: turns rows into columns: the entry at (i, j) moves to
//   (j, i). A matrix stored gene by gene becomes one stored cell by cell.
// How: one counting sort by column. Rows are visited in order, so each new
//   row (old column) receives its entries with rising column numbers.
// Input:  CSR, nRows x nCols.
// Output: CSR, nCols x nRows, columns rising within each row. indices is a
//         Uint16Array when nRows fits, else a Uint32Array; data keeps its type.
// Cost:   O(nnz + nRows + nCols) time; the output's memory.
export function csrTranspose({ nRows, nCols, nnz, indptr, indices, data }) {
  const outPtr = new Uint32Array(nCols + 1);
  for (let at = 0; at < nnz; at++) outPtr[indices[at] + 1] += 1;
  for (let j = 0; j < nCols; j++) outPtr[j + 1] += outPtr[j];
  const next = outPtr.slice(0, nCols);               // next free slot of each new row
  const Indices = nRows <= 65536 ? Uint16Array : Uint32Array;
  const outIndices = new Indices(nnz);
  const outData = new data.constructor(nnz);
  for (let i = 0; i < nRows; i++) {
    for (let at = indptr[i]; at < indptr[i + 1]; at++) {
      const to = next[indices[at]]++;
      outIndices[to] = i;
      outData[to] = data[at];
    }
  }
  return { nRows: nCols, nCols: nRows, nnz, indptr: outPtr, indices: outIndices, data: outData };
}

// csrSelectRows(csr, rows)
// What it is for: keeps some cells (subsampling), in the order given.
// Input:  CSR; rows = Int32Array of row numbers to keep.
// Output: a new CSR with rows.length rows and the same columns.
// Cost:   O(rows + entries kept) time and memory.
export function csrSelectRows({ nCols, indptr, indices, data }, rows) {
  const outPtr = new Uint32Array(rows.length + 1);
  for (let r = 0; r < rows.length; r++) outPtr[r + 1] = outPtr[r] + (indptr[rows[r] + 1] - indptr[rows[r]]);
  const nnz = outPtr[rows.length];
  const outIndices = new indices.constructor(nnz);
  const outData = new data.constructor(nnz);
  for (let r = 0; r < rows.length; r++) {
    const from = indptr[rows[r]];
    const to = indptr[rows[r] + 1];
    outIndices.set(indices.subarray(from, to), outPtr[r]);   // a row's entries are contiguous: copy them in one go
    outData.set(data.subarray(from, to), outPtr[r]);
  }
  return { nRows: rows.length, nCols, nnz, indptr: outPtr, indices: outIndices, data: outData };
}

// csrSelectColumns(csr, columns)
// What it is for: keeps some genes and puts them in a new order: column j of
//   the result is column columns[j] of the input. This is how the counts are
//   cut down to the highly variable genes, most variable first, so that "the
//   first G columns" are "the G most variable genes" (which is how zifa.js
//   takes them).
// How: the new order is not rising, so a row's kept entries come out
//   unsorted. Two transposes sort them (each is a counting sort): the entries
//   are first written gene by gene in the new gene order, then cell by cell.
// Input:  CSR; columns = Int32Array of distinct column numbers.
// Output: a new CSR with the same rows and columns.length columns, columns
//         rising within each row.
// Cost:   O(nnz + nRows + nCols) time; twice the output's memory while it runs.
export function csrSelectColumns({ nRows, nCols, nnz, indptr, indices, data }, columns) {
  const position = new Int32Array(nCols).fill(-1);   // old column -> new column, or -1 = dropped
  for (let j = 0; j < columns.length; j++) {
    if (!(columns[j] >= 0 && columns[j] < nCols) || position[columns[j]] !== -1) {
      throw new RangeError(`columns must be distinct column numbers below ${nCols}; entry ${j} is ${columns[j]}`);
    }
    position[columns[j]] = j;
  }
  // Gene by gene (the transpose), in the new gene order: a counting sort by new column.
  const g = columns.length;
  const genePtr = new Uint32Array(g + 1);
  for (let at = 0; at < nnz; at++) {
    const to = position[indices[at]];
    if (to >= 0) genePtr[to + 1] += 1;
  }
  for (let j = 0; j < g; j++) genePtr[j + 1] += genePtr[j];
  const kept = genePtr[g];
  const next = genePtr.slice(0, g);
  const Cells = nRows <= 65536 ? Uint16Array : Uint32Array;
  const cellOf = new Cells(kept);
  const valueOf = new data.constructor(kept);
  for (let i = 0; i < nRows; i++) {
    for (let at = indptr[i]; at < indptr[i + 1]; at++) {
      const to = position[indices[at]];
      if (to < 0) continue;
      const slot = next[to]++;
      cellOf[slot] = i;
      valueOf[slot] = data[at];
    }
  }
  // Back to cell by cell.
  return csrTranspose({ nRows: g, nCols: nRows, nnz: kept, indptr: genePtr, indices: cellOf, data: valueOf });
}

// csrFromDense(values, n, d)
// What it is for: a dense table of counts (a CSV with a column per gene that
//   was too full to be read sparsely) as the CSR matrix the counts path works on.
// Input:  values = typed array of n * d whole numbers that are not negative,
//         row after row.
// Output: CSR, n x d, with data: Uint32Array and no zero stored.
// Cost:   O(n d) time; memory of the result.
export function csrFromDense(values, n, d) {
  if (values.length !== n * d) throw new RangeError(`expected n x d = ${n} x ${d} values, got ${values.length}`);
  const indptr = new Uint32Array(n + 1);
  for (let i = 0; i < n; i++) {
    let filled = 0;
    for (let j = 0; j < d; j++) if (values[i * d + j] !== 0) filled += 1;
    indptr[i + 1] = indptr[i] + filled;
  }
  const nnz = indptr[n];
  const indices = new (d <= 65536 ? Uint16Array : Uint32Array)(nnz);
  const data = new Uint32Array(nnz);
  for (let i = 0, at = 0; i < n; i++) {
    for (let j = 0; j < d; j++) {
      const value = values[i * d + j];
      if (value === 0) continue;
      indices[at] = j;
      data[at] = value;
      at += 1;
    }
  }
  return { nRows: n, nCols: d, nnz, indptr, indices, data };
}

// librarySizes(csr)
// What it is for: each cell's total count: the sum of its row.
// Output: Float64Array(nRows).
// Cost:   O(nnz) time, O(nRows) memory.
export function librarySizes({ nRows, indptr, data }) {
  const sizes = new Float64Array(nRows);
  for (let i = 0; i < nRows; i++) {
    let sum = 0;
    for (let at = indptr[i]; at < indptr[i + 1]; at++) sum += data[at];
    sizes[i] = sum;
  }
  return sizes;
}


/**********************************************
 *          2. Quality filter                 *
 **********************************************/

// qcFilter(counts, { minGenesPerCell, minCellsPerGene })
// What it is for: removes cells in which almost nothing was measured (empty
//   droplets, dead cells) and genes that almost no cell has. The same two
//   rules, in the same order, as scanpy:
//     sc.pp.filter_cells(adata, min_genes=200)  keep a cell if at least 200
//                                               genes have a count above 0;
//     sc.pp.filter_genes(adata, min_cells=3)    then keep a gene if at least
//                                               3 of the KEPT cells have it.
// Deviation from scanpy: none in the rules. One addition: the library size
//   (each kept cell's total count) is returned, computed over ALL genes,
//   before genes are filtered. See point 1 at the top of this file.
// Input:  counts = CSR of raw counts, cells as rows.
// Output: { counts:      CSR of the kept cells x kept genes (new arrays),
//           keptCells:   Int32Array, the kept rows of the input, rising,
//           keptGenes:   Int32Array, the kept columns of the input, rising,
//           librarySize: Float64Array, one total per kept cell, over all genes }
//         If nothing passes, the result is an empty matrix; the caller says so.
// Cost:   O(nnz + nRows + nCols) time and memory.
export function qcFilter(counts, { minGenesPerCell = 200, minCellsPerGene = 3 } = {}) {
  const { nRows, nCols, indptr, indices, data } = counts;

  // Cells: the number of stored entries of a row is its number of genes (no zero is stored).
  let cellCount = 0;
  for (let i = 0; i < nRows; i++) if (indptr[i + 1] - indptr[i] >= minGenesPerCell) cellCount += 1;
  const keptCells = new Int32Array(cellCount);
  const librarySize = new Float64Array(cellCount);
  const cellsPerGene = new Int32Array(nCols);
  for (let i = 0, kept = 0; i < nRows; i++) {
    if (indptr[i + 1] - indptr[i] < minGenesPerCell) continue;
    keptCells[kept] = i;
    let total = 0;
    for (let at = indptr[i]; at < indptr[i + 1]; at++) {
      total += data[at];                              // over every gene, kept or not
      cellsPerGene[indices[at]] += 1;                 // counted over kept cells only
    }
    librarySize[kept] = total;
    kept += 1;
  }

  // Genes.
  const newColumn = new Int32Array(nCols).fill(-1);   // old column -> its column in the result, or -1
  let geneCount = 0;
  for (let j = 0; j < nCols; j++) if (cellsPerGene[j] >= minCellsPerGene) newColumn[j] = geneCount++;
  const keptGenes = new Int32Array(geneCount);
  for (let j = 0; j < nCols; j++) if (newColumn[j] >= 0) keptGenes[newColumn[j]] = j;

  // The filtered matrix. The kept genes keep their relative order, so each
  // row's columns are still rising.
  const outPtr = new Uint32Array(cellCount + 1);
  for (let r = 0; r < cellCount; r++) {
    let entries = 0;
    for (let at = indptr[keptCells[r]]; at < indptr[keptCells[r] + 1]; at++) if (newColumn[indices[at]] >= 0) entries += 1;
    outPtr[r + 1] = outPtr[r] + entries;
  }
  const nnz = outPtr[cellCount];
  const Indices = geneCount <= 65536 ? Uint16Array : Uint32Array;
  const outIndices = new Indices(nnz);
  const outData = new data.constructor(nnz);
  for (let r = 0, write = 0; r < cellCount; r++) {
    for (let at = indptr[keptCells[r]]; at < indptr[keptCells[r] + 1]; at++) {
      const column = newColumn[indices[at]];
      if (column < 0) continue;
      outIndices[write] = column;
      outData[write] = data[at];
      write += 1;
    }
  }
  return {
    counts: { nRows: cellCount, nCols: geneCount, nnz, indptr: outPtr, indices: outIndices, data: outData },
    keptCells, keptGenes, librarySize,
  };
}


// defaultMinGenes(nGenes)
// What it is for: the default for minGenesPerCell. scanpy's tutorial value,
//   200, assumes a whole transcriptome (20,000 or more genes). A table with
//   only a few hundred genes (a panel, or a CSV someone already cut down)
//   would lose most of its cells to that rule, so for narrow matrices the
//   threshold is a tenth of the number of genes instead.
// Deviation from scanpy: yes, for matrices with fewer than 2,000 genes. From
//   2,000 genes up the value is scanpy's 200.
// Output: min(200, floor(nGenes / 10)).
export function defaultMinGenes(nGenes) {
  // At least 1: a cell with no counts at all has no library size to normalize by.
  return Math.max(1, Math.min(200, Math.floor(nGenes / 10)));
}


/**********************************************
 *          3. Normalization                  *
 **********************************************/

// normalizeLog1p(counts, librarySize, target)
// What it is for: makes cells comparable and tames the big numbers. A cell
//   that was sequenced twice as deeply has twice the counts of everything;
//   dividing by its total removes that. The logarithm then turns "10 times
//   more" into "a fixed step up", so a few very active genes do not drown
//   out the rest.
// Formula: y = ln(1 + count / librarySize_i x target), as
//   sc.pp.normalize_total(target_sum=1e4) followed by sc.pp.log1p. ln is the
//   natural logarithm. A count of 0 gives exactly 0, so zeros stay unstored.
// Deviation from scanpy: none in the formula; the totals come from qcFilter
//   (point 1 at the top of this file).
// Input:  counts      = CSR of raw counts.
//         librarySize = one positive total per row.
//         target      = what every cell's total is scaled to. Default 10,000
//                       ("counts per 10k", CP10k).
// Output: CSR with data: Float32Array(nnz). indptr and indices are the
//         INPUT's arrays, shared, not copied: the pattern of non-zeros is the same.
// Cost:   O(nnz) time; 4 bytes per entry of new memory.
export function normalizeLog1p(counts, librarySize, target = 1e4) {
  const { nRows, nCols, nnz, indptr, indices, data } = counts;
  if (librarySize.length !== nRows) throw new RangeError(`expected ${nRows} library sizes, got ${librarySize.length}`);
  const out = new Float32Array(nnz);
  for (let i = 0; i < nRows; i++) {
    if (!(librarySize[i] > 0)) throw new RangeError(`cell ${i} has library size ${librarySize[i]}; it must be positive`);
    const scale = target / librarySize[i];            // one division per cell, not per entry
    for (let at = indptr[i]; at < indptr[i + 1]; at++) out[at] = Math.log1p(data[at] * scale);
  }
  return { nRows, nCols, nnz, indptr, indices, data: out };
}


/**********************************************
 *          4. Gene selection                 *
 **********************************************/

// geneMoments(csr, undoLog)
// What it is for: the mean and the variance of every gene (column), from the
//   sparse matrix, without ever writing out the zeros. Both gene-selection
//   functions below start from these.
// Formula: with s1 = the sum of a gene's stored values and s2 = the sum of
//   their squares (the unstored zeros add nothing to either),
//     mean = s1 / n
//     variance = (s2 - n x mean^2) / (n - 1)
//   The division by n - 1 is the unbiased estimator, the convention of R and
//   of scanpy's _get_mean_var.
// Input:  csr     = CSR, cells as rows.
//         undoLog = true to apply expm1 (e^y - 1) to every stored value first,
//                   which turns log-normalized values back into counts per
//                   10,000. expm1(0) = 0, so zeros still add nothing.
// Output: { mean: Float64Array(nCols), variance: Float64Array(nCols) }.
//         A variance that comes out slightly negative from rounding is set to 0.
// Cost:   O(nnz + nCols) time, O(nCols) memory.
export function geneMoments({ nRows, nCols, nnz, indices, data }, undoLog = false) {
  const mean = new Float64Array(nCols);               // s1 first, the mean after the loop
  const variance = new Float64Array(nCols);           // s2 first
  for (let at = 0; at < nnz; at++) {
    const value = undoLog ? Math.expm1(data[at]) : data[at];
    mean[indices[at]] += value;
    variance[indices[at]] += value * value;
  }
  for (let j = 0; j < nCols; j++) {
    mean[j] /= nRows;
    const v = nRows > 1 ? (variance[j] - nRows * mean[j] * mean[j]) / (nRows - 1) : 0;
    variance[j] = v > 0 ? v : 0;
  }
  return { mean, variance };
}

// highlyVariableGenes(logCsr, nTop)
// (Originally marked "YOU WRITE" for the author. Implemented by Claude on
// 2026-12-02 at the author's request.)
// What it is for: picks the genes that differ most from cell to cell, which
//   are the ones that tell cell types apart. A gene that every cell expresses
//   at the same level says nothing about which cell is which; and plain
//   variance is no good as a measure, because strongly expressed genes have
//   a large variance whatever they do. So each gene is compared only with
//   genes of a similar average level.
// Method: the "Seurat" flavor, as
//   sc.pp.highly_variable_genes(adata, flavor='seurat', n_top_genes=nTop)
//   (Satija et al. 2015, Nature Biotechnology 33:495; scanpy's
//   _highly_variable_genes_single_batch):
//     1. Undo the logarithm: work on x = expm1(y), counts per 10,000.
//        geneMoments(logCsr, true) gives each gene's mean and variance of x
//        (variance with n - 1), from the sparse data.
//     2. A mean of exactly 0 is replaced by 1e-12 (so the next line does not
//        divide by 0). dispersion = variance / mean.
//     3. Take logs of both: a dispersion of exactly 0 becomes NaN ("not
//        available"), otherwise dispersion = ln(dispersion); and
//        level = ln(1 + mean).
//     4. Sort the genes into 20 bins of equal width by that level, as
//        pandas.cut(level, bins=20) does: the edges are evenly spaced from
//        the smallest level to the largest, the lowest edge is moved down by
//        0.1% of the range so that the smallest level falls inside, and a
//        gene belongs to bin b when edge[b] < level <= edge[b + 1].
//     5. Within each bin, the average and the standard deviation (n - 1) of
//        the dispersions that are not NaN. A bin with a single such gene has
//        no standard deviation; scanpy then sets that gene's normalized
//        dispersion to 1 (deviation := average, average := 0).
//     6. normalized dispersion = (dispersion - bin average) / bin deviation:
//        a z-score among genes of similar expression.
//     7. Rank by normalized dispersion, largest first, and return the first
//        nTop. A gene whose normalized dispersion is NaN is never returned.
// Deviations from scanpy:
//   - Ties. scanpy keeps every gene at or above the nTop-th value, so it
//     returns more than nTop when values tie there. This returns exactly
//     nTop, taking tied genes in order of their column number.
//   - Precision. scanpy undoes the logarithm in 32-bit floats; here expm1 is
//     worked out in 64 bits from the stored 32-bit values. The moments agree
//     to about 7 digits, which is enough to move a gene that sits exactly on
//     a bin edge or on the cutoff, and nothing else.
//   - Library size (point 1 at the top of this file) changes the input by a
//     few counts per cell, before this function is called.
//   On the 277-cell fixture this returns scanpy's 2,000 genes, every one at
//   the same rank (test/preprocess.test.js asks for 95% of them, and for 90
//   of the first 100).
// Input:  logCsr = CSR of ln(1 + CP10k) values (normalizeLog1p), cells as rows.
//         nTop   = how many genes to return, a whole number. If fewer genes
//                  have a normalized dispersion that is not NaN, those are
//                  returned.
// Output: Int32Array of column numbers, most variable first, no repeats.
// Cost:   O(nnz + G log G) time for G genes (the log G is the final sort)
//         and O(G) memory: the matrix is never made dense.
// If this is ever a stub again (a body that throws 'TODO: implement'),
// selectGenes (below) ranks the genes by plain variance of the log values
// and says so in the dataset's notes.
const HVG_BINS = 20;            // scanpy's default n_bins
export function highlyVariableGenes(logCsr, nTop = 2000) {
  if (!(Number.isInteger(nTop) && nTop >= 0)) throw new RangeError(`nTop must be a whole number of genes, got ${nTop}`);
  const G = logCsr.nCols;

  // --- steps 1 to 3: each gene's level and log dispersion
  const { mean, variance } = geneMoments(logCsr, true);
  const level = new Float64Array(G);
  const dispersion = new Float64Array(G);
  let lowest = Infinity, highest = -Infinity;
  for (let j = 0; j < G; j++) {
    const m = mean[j] === 0 ? 1e-12 : mean[j];
    const ratio = variance[j] / m;
    dispersion[j] = ratio === 0 ? NaN : Math.log(ratio);   // the log of a negative ratio is NaN too
    level[j] = Math.log1p(m);
    if (level[j] < lowest) lowest = level[j];
    if (level[j] > highest) highest = level[j];
  }
  if (!(lowest <= highest)) return new Int32Array(0);       // no gene at all (or no level that is a number)

  // --- step 4: the 21 edges of the 20 bins, computed as numpy.linspace does
  //     (lowest + b x step, the last edge set to `highest` exactly)
  const range = highest - lowest;
  const step = range / HVG_BINS;
  const edges = new Float64Array(HVG_BINS + 1);
  for (let b = 0; b <= HVG_BINS; b++) edges[b] = lowest + b * step;
  edges[HVG_BINS] = highest;
  edges[0] -= 0.001 * range;

  // --- step 5: per bin, how many usable genes, their average and deviation.
  //     Two passes (the average first, then the squared distances from it),
  //     which loses fewer digits than "sum of squares minus square of sum".
  const binOf = new Int32Array(G);
  const count = new Int32Array(HVG_BINS);
  const average = new Float64Array(HVG_BINS);
  const deviation = new Float64Array(HVG_BINS);
  for (let j = 0; j < G; j++) {
    // The bin is the number of edges below the level, minus 1 (a binary
    // search over the edges, as pandas' searchsorted(side='left')). When
    // every gene has the same level, the range is 0 and all share bin 0.
    let low = 0, high = HVG_BINS + 1;
    while (low < high) {
      const middle = (low + high) >> 1;
      if (edges[middle] < level[j]) low = middle + 1; else high = middle;
    }
    const b = Math.min(HVG_BINS - 1, Math.max(0, low - 1));
    binOf[j] = b;
    if (!Number.isNaN(dispersion[j])) { count[b] += 1; average[b] += dispersion[j]; }
  }
  for (let b = 0; b < HVG_BINS; b++) average[b] /= count[b];          // NaN for a bin without a usable gene; never read
  for (let j = 0; j < G; j++) {
    if (Number.isNaN(dispersion[j])) continue;
    const distance = dispersion[j] - average[binOf[j]];
    deviation[binOf[j]] += distance * distance;
  }
  for (let b = 0; b < HVG_BINS; b++) {
    if (count[b] === 1) { deviation[b] = average[b]; average[b] = 0; }   // scanpy's rule: that one gene scores 1
    else deviation[b] = Math.sqrt(deviation[b] / (count[b] - 1));
  }

  // --- steps 6 and 7: the z-score within the bin, and the ranking
  const normalized = new Float64Array(G);
  let usable = 0;
  for (let j = 0; j < G; j++) {
    normalized[j] = (dispersion[j] - average[binOf[j]]) / deviation[binOf[j]];
    if (!Number.isNaN(normalized[j])) usable += 1;
  }
  const order = new Int32Array(usable);
  for (let j = 0, at = 0; j < G; j++) if (!Number.isNaN(normalized[j])) order[at++] = j;
  // Largest first; equal values (and the NaN that Infinity - Infinity gives) in column order.
  order.sort((a, b) => normalized[b] - normalized[a] || a - b);
  return order.slice(0, Math.min(nTop, usable));
}

// varianceRanking(logCsr, nTop)
// What it is for: the stand-in selectGenes falls back on if
//   highlyVariableGenes is ever a stub again: the nTop genes with the
//   largest variance of the log-normalized values.
//   Simple, and a different choice, not an approximation of the same one:
//   plain variance leans toward genes that are expressed at a high level,
//   whereas the Seurat method compares each gene only with genes of a
//   similar level. On the 277-cell fixture the two share 932 of 2,000
//   genes, fewer than the 1,073 a random pick would share on average.
// Input:  as highlyVariableGenes.
// Output: Int32Array of column numbers, largest variance first; genes with
//         the same variance in order of their column number. At most nTop,
//         and never a gene whose variance is 0 (it would add nothing to a PCA).
// Cost:   O(nnz + G log G) time, O(G) memory.
export function varianceRanking(logCsr, nTop = 2000) {
  const { variance } = geneMoments(logCsr);
  const order = [];
  for (let j = 0; j < logCsr.nCols; j++) if (variance[j] > 0) order.push(j);
  order.sort((a, b) => variance[b] - variance[a] || a - b);
  return Int32Array.from(order.slice(0, nTop));
}

// selectGenes(logCsr, nTop)
// What it is for: the one function the pipeline calls to choose its genes. It
//   uses highlyVariableGenes, and reports that in a sentence for the page.
//   highlyVariableGenes began as a function left for the author to write;
//   should its body ever be 'TODO: implement' again, this uses
//   varianceRanking instead and the sentence says so.
// Input:  as highlyVariableGenes.
// Output: { genes: Int32Array (most variable first),
//           fallback: true if the stand-in was used,
//           note: a sentence for the dataset's notes }.
// Cost:   as the function it ends up calling.
export function selectGenes(logCsr, nTop = 2000) {
  try {
    const genes = highlyVariableGenes(logCsr, nTop);
    return {
      genes,
      fallback: false,
      note: `Gene selection: the ${genes.length.toLocaleString('en-US')} most variable of ${logCsr.nCols.toLocaleString('en-US')} genes (Seurat flavor, as in scanpy).`,
    };
  } catch (error) {
    if (error.message !== NOT_WRITTEN) throw error;   // a real failure, not the stub
    return {
      genes: varianceRanking(logCsr, nTop),
      fallback: true,
      note: 'Gene selection: simple variance ranking (highlyVariableGenes not written yet).',
    };
  }
}


/**********************************************
 *          5. Scaling                        *
 **********************************************/

// scaleDense(logCsr, genes, { maxValue })
// What it is for: gives every selected gene the same say in the PCA. After
//   this, each gene has mean 0 and variance 1 across cells, so a gene is not
//   more important just because its numbers are bigger. Values further than
//   maxValue standard deviations out are pulled in to maxValue, so that one
//   extreme cell cannot dominate a component.
// Formula: z = (y - mean_j) / sd_j, then clipped to [-maxValue, +maxValue];
//   sd with n - 1 in the denominator. As sc.pp.scale(adata, max_value=10) on
//   the selected genes (scanpy 1.10 and later clip both ends when the data
//   is centered).
// Deviations from scanpy: none. A gene whose values are all the same has
//   sd = 0; scanpy divides by 1 instead, which leaves the gene at 0
//   everywhere, and so does this.
// Input:  logCsr = CSR of log-normalized values, cells as rows.
//         genes  = Int32Array of the columns to keep, in the order they
//                  should have in the result.
// Output: Float32Array(n * g), dense, row after row: only the g selected
//         genes are ever written out in full.
// Cost:   O(nnz + n x g) time. Memory: the n x g result (40 MB for 5,000
//         cells x 2,000 genes) plus O(nCols + g).
export function scaleDense(logCsr, genes, { maxValue = 10 } = {}) {
  const { nRows: n, nCols, indptr, indices, data } = logCsr;
  const g = genes.length;
  const position = new Int32Array(nCols).fill(-1);    // column of the input -> column of the result, or -1
  for (let j = 0; j < g; j++) {
    if (!(genes[j] >= 0 && genes[j] < nCols) || position[genes[j]] !== -1) {
      throw new RangeError(`genes must be distinct column numbers below ${nCols}; entry ${j} is ${genes[j]}`);
    }
    position[genes[j]] = j;
  }

  const { mean, variance } = geneMoments(logCsr);
  const meanOf = new Float64Array(g);
  const inverseSd = new Float64Array(g);
  const zeroValue = new Float32Array(g);              // what an unstored zero becomes: (0 - mean) / sd, clipped
  for (let j = 0; j < g; j++) {
    const sd = Math.sqrt(variance[genes[j]]);
    meanOf[j] = mean[genes[j]];
    inverseSd[j] = sd > 0 ? 1 / sd : 1;               // scanpy: std[std == 0] = 1
    zeroValue[j] = Math.max(-maxValue, Math.min(maxValue, -meanOf[j] * inverseSd[j]));
  }

  const out = new Float32Array(n * g);
  for (let i = 0; i < n; i++) {
    const base = i * g;
    out.set(zeroValue, base);                          // the whole row as if every gene were 0 ...
    for (let at = indptr[i]; at < indptr[i + 1]; at++) {
      const j = position[indices[at]];
      if (j < 0) continue;                             // not a selected gene
      const z = (data[at] - meanOf[j]) * inverseSd[j]; // ... then the genes that are not
      out[base + j] = z > maxValue ? maxValue : (z < -maxValue ? -maxValue : z);
    }
  }
  return out;
}


/**********************************************
 *          6. Randomized PCA                 *
 **********************************************/

// createRandomizedPCA(X, n, g, k, { oversample, powerIters, seed })
// What it is for: principal component analysis of a tall dense matrix, in
//   steps, so that a worker can report progress and be cancelled between
//   them. randomizedPCA below runs all the steps in one call.
//
//   PCA finds the k directions along which the cells differ most and gives
//   each cell its k coordinates along them (its "scores"). Exactly, that is
//   the singular value decomposition X = U S V^T of the column-centered
//   matrix: the scores are U S, and the share of the variance each component
//   explains is S^2 over the sum of all squared entries.
//
// Method: Halko, Martinsson & Tropp 2011, "Finding structure with
//   randomness: probabilistic algorithms for constructing approximate matrix
//   decompositions", SIAM Review 53(2):217-288.
//   Stage A, Algorithm 4.4 (Randomized Subspace Iteration), with A = X
//   (n x g) and l = k + oversample:
//     1  Draw a g x l standard Gaussian matrix Omega.
//     2  Form Y0 = X Omega and compute its QR factorization Y0 = Q0 R0.
//     3  for j = 1 .. q
//     4    Form Y~j = X^T Q(j-1) and compute its QR factorization Y~j = Q~j R~j.
//     5    Form Yj = X Q~j and compute its QR factorization Yj = Qj Rj.
//     7  Q = Qq.
//   Q is an n x l matrix with orthonormal columns whose span is close to the
//   span of X's leading l left singular vectors. Each pass through steps 4
//   and 5 is one "power iteration": it raises the singular values the method
//   sees to the power 2q + 1 (Eq. 4.5: sigma_j(B) = sigma_j(A)^(2q+1) for
//   B = (A A*)^q A), so the leading directions stand out much more sharply
//   than in X itself, and the expected error bound of the plain method
//   (Eq. 1.8) tightens toward the best possible error sigma_(k+1). The QR
//   factorization after every product is what Algorithm 4.4 adds to the
//   power iteration of Algorithm 4.3: without it, rounding wipes out all but
//   the largest directions (their Remark 4.3).
//   Stage B, Algorithm 5.1 (Direct SVD):
//     1  Form the matrix B = Q^T X                 (l x g).
//     2  Compute an SVD of the small matrix: B = U~ S V^T.
//     3  Form the orthonormal matrix U = Q U~.
//   Step 2 is done here through the l x l matrix B B^T = U~ S^2 U~^T, whose
//   eigenvectors and eigenvalues a Jacobi iteration finds (60 x 60 at the
//   defaults: instant).
//
// QR is modified Gram-Schmidt, run twice over each column ("twice is
//   enough": the second pass removes what rounding left behind in the first).
//
// Sign convention: each component is flipped, if needed, so that its loading
//   (its column of V) with the largest absolute value is positive. That is
//   what scikit-learn's svd_flip does for scanpy, and it makes the result
//   independent of the random start.
//
// Input:  X = Float32Array(n * g), dense, row after row. IT IS CENTERED IN
//             PLACE: after the first step each column of X has mean 0. (PCA
//             needs that, and a second 40 MB copy would cost more than it is
//             worth. scaleDense's output is nearly centered already; clipping
//             moved its means off 0 a little, and scanpy's PCA centers again
//             for the same reason.)
//         n, g = rows (cells) and columns (genes).
//         k    = components wanted. Default 50. The result has
//                min(k, n - 1, g) of them: centered data of n cells has rank
//                at most n - 1.
//         oversample = extra random directions carried along (Halko's p).
//                Default 10; "p = 5 or p = 10" is their advice.
//         powerIters = q above. Default 4.
//         seed = for the Gaussian matrix. Default 42.
// Output: { steps, step(), result() }
//         steps    = how many times step() has to be called: 2q + 3.
//         step()   = do the next piece of work; returns true while more remain.
//         result() = { scores: Float32Array(n * k'), k: k',
//                      varianceRatio: Float64Array(k'),
//                      singularValues: Float64Array(k') }
//                    once every step is done (it throws before that).
// Cost:   each step but the last is one product of X with an l-column
//         matrix: O(n g l) time, about 0.6 s at n = 5,000, g = 2,000, l = 60.
//         The last is O(l^3 + (n + g) l k). Memory: X itself plus
//         8 l (n + g) bytes for the two work matrices (3.4 MB at those sizes).
export function createRandomizedPCA(X, n, g, k = 50, { oversample = 10, powerIters = 4, seed = 42 } = {}) {
  if (!(X instanceof Float32Array) || X.length !== n * g) throw new RangeError(`X must be a Float32Array of n x g = ${n} x ${g} numbers`);
  if (!(Number.isInteger(k) && k >= 1)) throw new RangeError(`k must be a positive whole number, got ${k}`);
  if (n < 2) throw new RangeError('PCA needs at least 2 rows');
  const kept = Math.min(k, n - 1, g);                  // components that can exist
  const l = Math.min(kept + oversample, n, g);         // width of the random subspace
  const steps = 2 * powerIters + 3;

  // Work matrices, column after column (column c of Q is Q[c * n .. c * n + n)),
  // so that the inner loops of the products and of Gram-Schmidt run over
  // contiguous memory.
  const Q = new Float64Array(n * l);                   // n x l: Yj, then its orthonormal basis Qj
  const Z = new Float64Array(g * l);                   // g x l: Omega, then Y~j, then its basis Q~j
  let totalSquares = 0;                                // sum of all squared entries of the centered X
  let done = 0;
  let output = null;

  // Q = X Z: one dot product of a row of X with a column of Z per entry.
  function timesX() {
    for (let i = 0; i < n; i++) {
      const row = i * g;
      for (let c = 0; c < l; c++) {
        const column = c * g;
        let sum = 0;
        for (let j = 0; j < g; j++) sum += X[row + j] * Z[column + j];
        Q[c * n + i] = sum;
      }
    }
  }

  // Z = X^T Q: each row of X is added to every column of Z, weighted by Q's entry.
  function transposeTimesX() {
    Z.fill(0);
    for (let i = 0; i < n; i++) {
      const row = i * g;
      for (let c = 0; c < l; c++) {
        const weight = Q[c * n + i];
        const column = c * g;
        for (let j = 0; j < g; j++) Z[column + j] += weight * X[row + j];
      }
    }
  }

  function step() {
    if (done >= steps) return false;
    if (done === 0) {
      // Center X in place and remember its total sum of squares.
      for (let j = 0; j < g; j++) {
        let sum = 0;
        for (let i = 0; i < n; i++) sum += X[i * g + j];
        const mean = sum / n;
        let squares = 0;
        for (let i = 0; i < n; i++) {
          const centered = X[i * g + j] - mean;
          X[i * g + j] = centered;
          squares += centered * centered;
        }
        totalSquares += squares;
      }
      // Algorithm 4.4, step 1: Omega, a g x l standard Gaussian matrix.
      const rng = mulberry32(seed);
      for (let at = 0; at < g * l; at++) Z[at] = randn(rng);
      // Step 2: Y0 = X Omega, and its QR factorization.
      timesX();
      orthonormalizeColumns(Q, n, l);
    } else if (done <= 2 * powerIters) {
      if (done % 2 === 1) {
        transposeTimesX();                             // step 4: Y~j = X^T Q(j-1) ...
        orthonormalizeColumns(Z, g, l);                // ... = Q~j R~j
      } else {
        timesX();                                      // step 5: Yj = X Q~j ...
        orthonormalizeColumns(Q, n, l);                // ... = Qj Rj
      }
    } else if (done === steps - 2) {
      transposeTimesX();                               // Algorithm 5.1, step 1: B = Q^T X. Z holds B^T (g x l).
    } else {
      output = finish();                               // Algorithm 5.1, steps 2 and 3
    }
    done += 1;
    return done < steps;
  }

  // The small SVD and the scores.
  function finish() {
    // M = B B^T = Z^T Z, l x l and symmetric.
    const M = new Float64Array(l * l);
    for (let a = 0; a < l; a++) {
      for (let b = a; b < l; b++) {
        let sum = 0;
        for (let j = 0; j < g; j++) sum += Z[a * g + j] * Z[b * g + j];
        M[a * l + b] = sum;
        M[b * l + a] = sum;
      }
    }
    // M = W diag(lambda) W^T. The eigenvalues are the squared singular values
    // of B and the eigenvectors are its left singular vectors U~.
    const { values, vectors } = symmetricEigen(M, l);
    const order = Array.from({ length: l }, (_, c) => c).sort((a, b) => values[b] - values[a]);   // largest first

    const scores = new Float32Array(n * kept);
    const varianceRatio = new Float64Array(kept);
    const singularValues = new Float64Array(kept);
    const loading = new Float64Array(g);               // one column of V at a time
    for (let c = 0; c < kept; c++) {
      const w = order[c];                              // which eigenvector is component c
      const sigma = Math.sqrt(Math.max(values[w], 0));
      singularValues[c] = sigma;
      varianceRatio[c] = totalSquares > 0 ? (sigma * sigma) / totalSquares : 0;

      // Column c of V = B^T u~ / sigma = Z u~ / sigma. Only its sign is
      // needed (the division by sigma > 0 does not change that), and only
      // for the entry that is largest in absolute value.
      loading.fill(0);
      for (let a = 0; a < l; a++) {
        const weight = vectors[a * l + w];             // entry a of eigenvector w
        for (let j = 0; j < g; j++) loading[j] += weight * Z[a * g + j];
      }
      let largest = 0;
      for (let j = 1; j < g; j++) if (Math.abs(loading[j]) > Math.abs(loading[largest])) largest = j;
      const sign = loading[largest] < 0 ? -1 : 1;

      // Column c of the scores = U S = Q u~ sigma. Since X is close to Q B,
      // this equals X v: the cells' coordinates along component c.
      for (let a = 0; a < l; a++) {
        const weight = sign * vectors[a * l + w];
        for (let i = 0; i < n; i++) scores[i * kept + c] += weight * Q[a * n + i] * sigma;
      }
    }
    return { scores, k: kept, varianceRatio, singularValues };
  }

  function result() {
    if (!output) throw new Error(`randomized PCA: ${steps - done} of ${steps} steps are still to be run`);
    return output;
  }
  return { steps, step, result };
}

// choosePowerIters(n, g, k, oversample)
// What it is for: how many power iterations (q) to ask randomizedPCA for.
//   Each one costs two products with X, O(n g l) each, so on small data many
//   are affordable, and small data is exactly where they are needed (few
//   cells mean noisy, slowly falling singular values). The rule spends about
//   the same number of multiplications whatever the size:
//     q = PCA_WORK / (n x g x l), kept between 4 and 10.
//   At 5,000 cells x 2,000 genes that is 4, the default; below about 2,000
//   cells it is 10.
// Output: a whole number from 4 to 10.
// Cost:   O(1).
const PCA_WORK = 2.5e9;        // multiplications one power-iteration pair may cost before q is cut back
export function choosePowerIters(n, g, k = 50, oversample = 10) {
  const l = Math.min(k + oversample, n, g);
  return Math.max(4, Math.min(10, Math.round(PCA_WORK / (n * g * l))));
}

// randomizedPCA(X, n, g, k, { oversample, powerIters, seed })
// What it is for: createRandomizedPCA, run from start to finish.
// Input:  as createRandomizedPCA. X IS CENTERED IN PLACE.
// Output: { scores: Float32Array(n * k'), k: k', varianceRatio, singularValues },
//         k' = min(k, n - 1, g).
// Cost:   O((2 powerIters + 2) n g (k + oversample)) time: about 6 s at
//         n = 5,000, g = 2,000 with the defaults.
export function randomizedPCA(X, n, g, k = 50, options = {}) {
  const pca = createRandomizedPCA(X, n, g, k, options);
  while (pca.step()) { /* each step does its work in the call */ }
  return pca.result();
}

// orthonormalizeColumns(A, m, l)
// What it is for: the "QR factorization" of Algorithm 4.4: replaces the l
//   columns of A by an orthonormal basis of the same span (the Q of A = Q R;
//   R itself is never needed).
// How: modified Gram-Schmidt. Take the columns left to right; from each one
//   subtract its components along the columns already finished, then scale
//   it to length 1. The subtraction is done twice, because the first pass
//   leaves an error of the size of rounding times the column's original
//   length, and a second pass removes it. A column that turns out to lie
//   (numerically) in the span of the earlier ones is set to 0: it is a
//   direction X does not have.
// Input:  A = Float64Array(m * l), column after column. Changed in place.
// Cost:   O(m l^2) time, no allocation.
function orthonormalizeColumns(A, m, l) {
  for (let c = 0; c < l; c++) {
    const column = c * m;
    let before = 0;
    for (let i = 0; i < m; i++) before += A[column + i] * A[column + i];
    for (let pass = 0; pass < 2; pass++) {
      for (let p = 0; p < c; p++) {
        const other = p * m;
        let dot = 0;
        for (let i = 0; i < m; i++) dot += A[other + i] * A[column + i];
        for (let i = 0; i < m; i++) A[column + i] -= dot * A[other + i];
      }
    }
    let after = 0;
    for (let i = 0; i < m; i++) after += A[column + i] * A[column + i];
    // 1e-24 = (1e-12)^2: less than a million-millionth of the column is left.
    const scale = after > 1e-24 * before && after > 0 ? 1 / Math.sqrt(after) : 0;
    for (let i = 0; i < m; i++) A[column + i] *= scale;
  }
}

// symmetricEigen(M, size)
// What it is for: all eigenvalues and eigenvectors of a small symmetric
//   matrix, by the cyclic Jacobi method: repeatedly pick an off-diagonal
//   entry and rotate the two coordinates it couples so that it becomes 0.
//   Every rotation shrinks the sum of squares off the diagonal, so the
//   matrix converges to a diagonal one (the eigenvalues), and the product of
//   the rotations is the matrix of eigenvectors. Slow for large matrices,
//   simple and very accurate for small ones (Golub & Van Loan, "Matrix
//   Computations", 4th ed. 2013, Section 8.5, "Jacobi Methods").
// Input:  M = Float64Array(size * size), symmetric. Changed in place.
// Output: { values: Float64Array(size), in no particular order;
//           vectors: Float64Array(size * size), eigenvector c is the COLUMN
//           c: entries vectors[r * size + c] }.
// Cost:   O(size^3) per sweep, and about 6 to 10 sweeps.
function symmetricEigen(M, size) {
  const V = new Float64Array(size * size);
  for (let i = 0; i < size; i++) V[i * size + i] = 1;  // starts as the identity
  for (let sweep = 0; sweep < 60; sweep++) {
    let off = 0;
    let diagonal = 0;
    for (let p = 0; p < size; p++) {
      diagonal += M[p * size + p] * M[p * size + p];
      for (let q = p + 1; q < size; q++) off += M[p * size + q] * M[p * size + q];
    }
    if (off <= 1e-30 * diagonal || off === 0) break;   // diagonal to rounding: done
    for (let p = 0; p < size - 1; p++) {
      for (let q = p + 1; q < size; q++) {
        const apq = M[p * size + q];
        if (apq === 0) continue;
        // The rotation that zeroes M[p][q]: with theta = (Mqq - Mpp) / (2 Mpq),
        // tan = sign(theta) / (|theta| + sqrt(theta^2 + 1)), the smaller of the
        // two possible angles (Golub & Van Loan's 2-by-2 symmetric Schur
        // decomposition, in the same section).
        const theta = (M[q * size + q] - M[p * size + p]) / (2 * apq);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const cos = 1 / Math.sqrt(t * t + 1);
        const sin = t * cos;
        // M <- J^T M J: first the two columns, then the two rows.
        for (let r = 0; r < size; r++) {
          const mrp = M[r * size + p], mrq = M[r * size + q];
          M[r * size + p] = cos * mrp - sin * mrq;
          M[r * size + q] = sin * mrp + cos * mrq;
        }
        for (let r = 0; r < size; r++) {
          const mpr = M[p * size + r], mqr = M[q * size + r];
          M[p * size + r] = cos * mpr - sin * mqr;
          M[q * size + r] = sin * mpr + cos * mqr;
        }
        // V <- V J: the eigenvectors collect the same rotations.
        for (let r = 0; r < size; r++) {
          const vrp = V[r * size + p], vrq = V[r * size + q];
          V[r * size + p] = cos * vrp - sin * vrq;
          V[r * size + q] = sin * vrp + cos * vrq;
        }
      }
    }
  }
  const values = new Float64Array(size);
  for (let i = 0; i < size; i++) values[i] = M[i * size + i];
  return { values, vectors: V };
}


/**********************************************
 *     7. Numeric tables that are not counts  *
 **********************************************/

// The most columns the tabs are handed. A table with this many or fewer is
// used as it is; a wider one is reduced by PCA.
export const MAX_COLUMNS = 50;

// centerColumns(matrix, n, d, unitVariance)
// What it is for: gives every column of a dense table mean 0 and, if asked,
//   variance 1 (n - 1 in the denominator). A column with no variation
//   becomes all 0 either way.
// Input:  matrix = Float32Array(n * d), row after row. CHANGED IN PLACE.
//         unitVariance = true to also divide each column by its standard deviation.
// Output: the same array.
// Cost:   O(n d) time, no extra memory.
export function centerColumns(matrix, n, d, unitVariance = false) {
  if (!(matrix instanceof Float32Array) || matrix.length !== n * d) throw new RangeError(`matrix must be a Float32Array of n x d = ${n} x ${d} numbers`);
  for (let j = 0; j < d; j++) {
    let sum = 0;
    for (let i = 0; i < n; i++) sum += matrix[i * d + j];
    const mean = sum / n;
    let squares = 0;
    for (let i = 0; i < n; i++) {
      const centered = matrix[i * d + j] - mean;
      squares += centered * centered;
    }
    const sd = unitVariance && n > 1 ? Math.sqrt(squares / (n - 1)) : 1;
    const scale = sd > 0 ? 1 / sd : 0;
    for (let i = 0; i < n; i++) matrix[i * d + j] = (matrix[i * d + j] - mean) * scale;
  }
  return matrix;
}

// numericToPca(matrix, n, d, { seed, maxColumns })
// What it is for: a CSV of measurements that are not counts (principal
//   components someone already computed, protein levels, any numeric table).
//   There is nothing to normalize; the tabs only need at most 50 columns.
// Method: with at most 50 columns, subtract each column's mean and return
//   the rest untouched: no PCA, so the visitor's own coordinates are what
//   the tabs see. With more, give every column mean 0 and variance 1 (so a
//   column measured in large units does not dominate) and reduce to 50 with
//   randomizedPCA. A column with no variation becomes all 0.
// Input:  matrix = Float32Array(n * d), dense, row after row. IT IS
//                  OVERWRITTEN (centered, or standardized).
//         seed   = for randomizedPCA. Default 42.
// Output: { scores: Float32Array(n * k), k, method: 'centered' | 'pca',
//           varianceRatio: Float64Array(k) or null when no PCA was run }.
//         With method 'centered', scores is `matrix` itself.
// Cost:   O(n d) time for the centering; randomizedPCA's cost when d > 50.
export function numericToPca(matrix, n, d, { seed = 42, maxColumns = MAX_COLUMNS } = {}) {
  const reduce = d > maxColumns;
  centerColumns(matrix, n, d, reduce);                 // unit variance only before a PCA
  if (!reduce) return { scores: matrix, k: d, method: 'centered', varianceRatio: null };
  const { scores, k, varianceRatio } = randomizedPCA(matrix, n, d, maxColumns, { seed, powerIters: choosePowerIters(n, d, maxColumns) });
  return { scores, k, method: 'pca', varianceRatio };
}

// A table needs at least this many columns to be taken for a gene-by-cell
// count matrix: counts of a handful of things (20 clusters, 5 markers) are
// integers too, but there is nothing to select 2,000 genes from.
export const MIN_COUNT_COLUMNS = 200;

// looksLikeCounts(matrix, nCols)
// What it is for: decides whether a numeric table is raw counts, and so
//   whether it goes down the counts path (filter, normalize, select genes,
//   PCA, and ZIFA becomes available) or the numeric path (numericToPca).
// Rule:   every value is a whole number that is not negative, and there are
//   at least MIN_COUNT_COLUMNS (200) columns.
// Input:  a CSR ({ nCols, data }), or a dense typed array plus its number of
//         columns.
// Output: true or false.
// Cost:   O(number of stored values) time, stopping at the first value that
//         breaks the rule; no memory.
export function looksLikeCounts(matrix, nCols) {
  const values = ArrayBuffer.isView(matrix) ? matrix : matrix.data;
  const columns = ArrayBuffer.isView(matrix) ? nCols : matrix.nCols;
  if (!(columns >= MIN_COUNT_COLUMNS)) return false;
  for (let at = 0; at < values.length; at++) {
    const value = values[at];
    if (!(value >= 0) || value !== Math.floor(value)) return false;   // negative, fractional or NaN
  }
  return true;
}


/**********************************************
 *          8. Subsampling                    *
 **********************************************/

// subsample(n, cap, { seed, strataCodes })
// What it is for: when a file has more cells than the page can handle, keep
//   `cap` of them. Which ones is decided by the seed alone, so the same file
//   always gives the same cells.
// Method: without strataCodes, a uniform sample: the first `cap` steps of a
//   Fisher-Yates shuffle (step i swaps position i with a random position
//   from i to n - 1; after `cap` steps the first `cap` positions hold a
//   uniform random sample without repeats). With strataCodes (one category
//   number per cell), stratifiedSubsample, which keeps every category in
//   proportion and at least one cell of each. Two cases are uniform all the
//   same, and describeSubsample (below) says which: there are more
//   categories than cells to keep, so one of each is impossible; or
//   stratifiedSubsample is a stub again.
// Input:  n = number of cells; cap = the most to keep;
//         seed (default 42); strataCodes = null or an Int32Array(n).
// Output: Int32Array of the kept row numbers, rising. All of 0 .. n - 1 when
//         n <= cap.
// Cost:   O(n) time and memory (plus O(cap log cap) for the final sort of
//         the uniform sample).
export function subsample(n, cap, { seed = 42, strataCodes = null } = {}) {
  if (!(Number.isInteger(n) && n >= 0) || !(Number.isInteger(cap) && cap >= 1)) {
    throw new RangeError(`n must be a whole number and cap a positive one, got ${n} and ${cap}`);
  }
  if (n <= cap) {
    const all = new Int32Array(n);
    for (let i = 0; i < n; i++) all[i] = i;
    return all;
  }
  if (strataCodes) {
    if (strataCodes.length !== n) throw new RangeError(`expected ${n} strata codes, got ${strataCodes.length}`);
    if (countCategories(strataCodes) <= cap) {         // else one cell of each cannot be kept: uniform
      try {
        return stratifiedSubsample(strataCodes, cap, seed);
      } catch (error) {
        if (error.message !== NOT_WRITTEN) throw error;  // a real failure, not the stub
      }
    }
  }
  const rng = mulberry32(seed);
  const order = new Int32Array(n);
  for (let i = 0; i < n; i++) order[i] = i;
  for (let i = 0; i < cap; i++) {
    const j = i + Math.floor(rng() * (n - i));         // a random position from i to n - 1
    const swap = order[i]; order[i] = order[j]; order[j] = swap;
  }
  return order.slice(0, cap).sort();                   // a typed array sorts by number, not by text
}

// countCategories(strataCodes)
// What it is for: how many different categories a label column has among
//   these cells. A stratified sample keeps at least one cell of each, so it
//   needs at least this many cells; subsample and describeSubsample ask.
// Input:  strataCodes = Int32Array(n) of category numbers from 0.
// Output: the number of category numbers that at least one cell has.
// Cost:   O(n + c) time and c bytes, for c = the largest number + 1.
export function countCategories(strataCodes) {
  let c = 0;
  for (let i = 0; i < strataCodes.length; i++) if (strataCodes[i] >= c) c = strataCodes[i] + 1;
  const seen = new Uint8Array(c);
  let found = 0;
  for (let i = 0; i < strataCodes.length; i++) {
    if (seen[strataCodes[i]] === 0) { seen[strataCodes[i]] = 1; found += 1; }
  }
  return found;
}

// stratifiedSubsample(strataCodes, cap, seed)
// (Originally marked "YOU WRITE" for the author. Implemented by Claude on
// 2026-12-02 at the author's request.)
// What it is for: a sample that keeps every category of a label column in
//   proportion. A uniform sample of 5,000 out of 50,000 cells would keep
//   about 5 of a cell type that has 50 cells, and might by chance keep 1 or
//   none; this keeps exactly its share, and never loses a category.
// Method: proportional allocation with largest-remainder rounding.
//     1. Count the cells of each category: size_c. Let n be their total.
//     2. Each non-empty category's ideal share is cap x size_c / n, usually
//        not a whole number. Give each category the whole part of its share,
//        but at least 1 ("at least 1 cell from every non-empty category").
//     3. The parts given out now add up to less (or, because of the
//        at-least-1 rule, sometimes more) than cap. What a category is still
//        owed is its share minus what it holds: the fractional part of its
//        share, or, for a category that was raised to 1, less than nothing.
//        If cells are left over, the categories that are owed the most get
//        one more each, largest first ("largest remainder", Hamilton's
//        method). There are always more categories owed something than
//        cells left over, so nobody gets two, and a category raised to 1 is
//        never among them.
//        If too many were given out, one is taken back from each category
//        that holds more than 1, the one owed the least first, round after
//        round until the total is cap.
//        Ties are settled by the lower category number, so the result does
//        not depend on anything but the input.
//     4. Within each category, pick that many of its cells uniformly, with
//        the seeded partial Fisher-Yates shuffle used in subsample() above.
//        Every random number comes from ONE mulberry32(seed) generator, and
//        the categories are visited in rising order of their number.
// How step 3 is read: the stub's header said "largest fractional part that
//   still has cells to give". Taken to the letter, a category with a share
//   of 0.9, already raised to 1, could be given a second cell and end 1.1
//   above its share. "Owed" is the same number for every category that was
//   not raised, and keeps the promise below.
// Input:  strataCodes = Int32Array(n), one category number (0, 1, 2, ...) per
//                       cell. Category numbers that no cell has are fine.
//         cap  = how many cells to keep, a positive whole number.
//         seed = integer.
// Output: Int32Array of exactly `cap` row numbers, rising, no repeats (every
//         row, if cap >= n). Every non-empty category keeps at least 1.
//         When nothing had to be taken back (the usual case), each category
//         keeps the whole part of its share or one more, and exactly 1 if
//         its share is below 1. When cells had to be taken back (many
//         categories with a share below 1), the larger categories end below
//         their share by the number of rounds that took.
//         How many cells each category keeps does not depend on the seed;
//         which cells does.
//         Throws a RangeError if cap is smaller than the number of non-empty
//         categories (one of each cannot be kept; subsample checks first and
//         samples uniformly instead), or if a category number is negative.
// Cost:   O(n + c log c) time for c = the largest category number + 1 (the
//         log c is the sort in step 3), O(n + c) memory. The shares are
//         worked out in whole numbers (n-ths of a cell), exact as long as
//         cap x n is below 2^53: no rounding can change who is owed more.
// If this is ever a stub again (a body that throws 'TODO: implement'),
// subsample (above) falls back to a uniform sample, and describeSubsample
// says "uniform: stratifiedSubsample not written yet".
export function stratifiedSubsample(strataCodes, cap, seed = 42) {
  const n = strataCodes.length;
  if (!(Number.isInteger(cap) && cap >= 1)) throw new RangeError(`cap must be a positive whole number, got ${cap}`);

  // --- step 1: the size of every category
  let c = 0;                                           // one more than the largest category number
  for (let i = 0; i < n; i++) {
    if (!(strataCodes[i] >= 0)) throw new RangeError(`cell ${i} has category ${strataCodes[i]}; categories are numbered from 0`);
    if (strataCodes[i] >= c) c = strataCodes[i] + 1;
  }
  const size = new Int32Array(c);
  for (let i = 0; i < n; i++) size[strataCodes[i]] += 1;

  const chosen = new Uint8Array(n);                    // 1 for a cell that is kept
  if (cap >= n) {
    chosen.fill(1);                                    // nothing to choose: every cell
  } else {
    // --- step 2: the whole part of each share, but at least 1.
    // owed[k] = cap x size_k - give_k x n: what category k is still owed, in
    // n-ths of a cell, so that it is a whole number and equal shares tie
    // exactly. Between 0 and n - 1 for a category at the whole part of its
    // share; negative for one that was raised to 1.
    const give = new Int32Array(c);
    const owed = new Float64Array(c);
    let categories = 0, given = 0;
    for (let k = 0; k < c; k++) {
      if (size[k] === 0) continue;
      categories += 1;
      const total = cap * size[k];                     // the share, in n-ths
      const whole = (total - total % n) / n;           // its whole part, without a rounding division
      give[k] = whole > 1 ? whole : 1;
      owed[k] = total - give[k] * n;
      given += give[k];
    }
    if (cap < categories) {
      throw new RangeError(`cannot keep one cell of each of ${categories} categories in a sample of ${cap} cells`);
    }

    // --- step 3: settle the difference with cap
    const line = new Int32Array(categories);           // the categories that can change, in the order they are served
    let waiting = 0;
    if (given < cap) {
      // The owed amounts add up to (cap - given) x n and each is below n, so
      // more than cap - given categories are owed something: one each is enough.
      for (let k = 0; k < c; k++) if (owed[k] > 0) line[waiting++] = k;
      line.subarray(0, waiting).sort((a, b) => owed[b] - owed[a] || a - b);
      for (let at = 0; given < cap; at++, given++) give[line[at]] += 1;
    } else if (given > cap) {
      // Every category holds at least 1 and cap is at least their number, so
      // the cells above 1 are enough to take back from.
      for (let k = 0; k < c; k++) if (give[k] > 1) line[waiting++] = k;
      line.subarray(0, waiting).sort((a, b) => owed[a] - owed[b] || a - b);
      while (given > cap) {
        let still = 0;                                 // how many keep their place in line for the next round
        for (let at = 0; at < waiting && given > cap; at++, given--) {
          const k = line[at];
          give[k] -= 1;
          if (give[k] > 1) line[still++] = k;
        }
        waiting = still;
      }
    }

    // --- step 4: pick give[k] cells of each category.
    // rows = the cell numbers category after category (a counting sort);
    // category k's cells are rows[first[k]] up to rows[first[k + 1] - 1].
    const first = new Int32Array(c + 1);
    for (let k = 0; k < c; k++) first[k + 1] = first[k] + size[k];
    const next = first.slice(0, c);
    const rows = new Int32Array(n);
    for (let i = 0; i < n; i++) rows[next[strataCodes[i]]++] = i;
    const rng = mulberry32(seed);
    for (let k = 0; k < c; k++) {
      const from = first[k];
      for (let i = 0; i < give[k]; i++) {
        const j = i + Math.floor(rng() * (size[k] - i));   // a random position from i to the category's last
        const swap = rows[from + i]; rows[from + i] = rows[from + j]; rows[from + j] = swap;
        chosen[rows[from + i]] = 1;
      }
    }
  }

  // The kept cells in rising order: one sweep over the marks, no sort.
  const kept = new Int32Array(Math.min(cap, n));
  for (let i = 0, at = 0; i < n; i++) if (chosen[i] === 1) kept[at++] = i;
  return kept;
}

// isWritten(fn, ...args)
// What it is for: tells whether a function that began as a stub for the
//   author is written, by calling it on a small example and seeing whether
//   it throws 'TODO: implement'.
// Output: true if it returned or threw anything else; false for the stub.
function isWritten(fn, ...args) {
  try { fn(...args); return true; } catch (error) { return error.message !== NOT_WRITTEN; }
}

// describeSubsample(n, kept, { seed, stratifiedBy, categories })
// What it is for: the sentence for the dataset's notes that says what
//   subsample() did, and, when it could not stratify as asked, why.
// Input:  n = cells before; kept = cells after; seed; stratifiedBy = the
//         name of the label column the visitor asked to stratify by, or
//         null; categories = how many categories that column has among the
//         n cells (countCategories), or null if not known.
// Output: { note: string | null, fallback: boolean }. note is null when
//         nothing was removed; fallback is true when stratifying was asked
//         for but stratifiedSubsample is a stub.
// Cost:   O(1).
export function describeSubsample(n, kept, { seed = 42, stratifiedBy = null, categories = null } = {}) {
  if (kept >= n) return { note: null, fallback: false };
  const count = (value) => value.toLocaleString('en-US');
  const base = `Subsampled ${count(n)} -> ${count(kept)} cells (seed ${seed}`;
  if (stratifiedBy === null) return { note: `${base}, uniform).`, fallback: false };
  if (!isWritten(stratifiedSubsample, Int32Array.from([0, 0, 1, 1]), 2, 1)) {
    return { note: `${base}, uniform: stratifiedSubsample not written yet).`, fallback: true };
  }
  if (categories !== null && categories > kept) {      // the same rule as in subsample()
    return { note: `${base}, uniform: "${stratifiedBy}" has ${count(categories)} categories, too many to keep one cell of each).`, fallback: false };
  }
  return { note: `${base}, stratified by "${stratifiedBy}").`, fallback: false };
}


/**********************************************
 *          9. Clustering for labels          *
 **********************************************/

// kmeans(X, n, d, k, { seed, maxIter })
// What it is for: when a dataset comes with no labels, the page still wants
//   something to color the cells by. k-means sorts the cells into k groups of
//   nearby points; the groups are not cell types, only a first guess.
// Method: k-means++ for the starting centers (Arthur & Vassilvitskii 2007,
//   "k-means++: the advantages of careful seeding", SODA: the first center
//   is a random cell; each next one is a random cell picked with probability
//   proportional to its squared distance from the nearest center so far, so
//   the centers start spread out). Then Lloyd's algorithm (Lloyd 1982, IEEE
//   Trans. Inf. Theory 28(2)): assign every cell to its nearest center, move
//   every center to the mean of its cells, and repeat until no cell changes
//   group or maxIter rounds have passed. A center that loses all its cells
//   is moved onto the cell that is farthest from its own center.
// Input:  X = Float32Array(n * d), dense, row after row (the PCA scores).
//         k = number of groups wanted (at most n).
//         seed (default 42), maxIter (default 100).
// Output: Int32Array(n) of group numbers from 0. Group 0 is the largest,
//         group 1 the next, and so on (ties: the group whose first cell
//         comes first). There can be fewer than k groups if the data has
//         fewer than k distinct points.
// Cost:   O(n k d) time per round, O(n + k d) memory.
export function kmeans(X, n, d, k, { seed = 42, maxIter = 100 } = {}) {
  if (!(X instanceof Float32Array) || X.length !== n * d) throw new RangeError(`X must be a Float32Array of n x d = ${n} x ${d} numbers`);
  if (!(Number.isInteger(k) && k >= 1 && k <= n)) throw new RangeError(`k must be a whole number from 1 to n = ${n}, got ${k}`);
  const rng = mulberry32(seed);
  const centers = new Float64Array(k * d);
  const nearest = new Float64Array(n).fill(Infinity);  // squared distance to the nearest center so far
  const codes = new Int32Array(n);

  // Squared distance from cell i to center c.
  const distance = (i, c) => {
    let sum = 0;
    for (let j = 0; j < d; j++) {
      const diff = X[i * d + j] - centers[c * d + j];
      sum += diff * diff;
    }
    return sum;
  };
  const moveCenterTo = (c, i) => { for (let j = 0; j < d; j++) centers[c * d + j] = X[i * d + j]; };

  // --- k-means++
  let used = 0;
  moveCenterTo(0, Math.floor(rng() * n));
  used = 1;
  while (used < k) {
    let total = 0;
    for (let i = 0; i < n; i++) {
      const dist = distance(i, used - 1);              // only the newest center can have come closer
      if (dist < nearest[i]) nearest[i] = dist;
      total += nearest[i];
    }
    if (!(total > 0)) break;                           // every cell sits on a center already: no more distinct points
    // Walk along the cells until the running total passes a random share of the whole.
    let target = rng() * total;
    let chosen = n - 1;
    for (let i = 0; i < n; i++) {
      target -= nearest[i];
      if (target < 0) { chosen = i; break; }
    }
    moveCenterTo(used, chosen);
    used += 1;
  }

  // --- Lloyd
  const sums = new Float64Array(used * d);
  const sizes = new Int32Array(used);
  codes.fill(-1);
  for (let round = 0; round < maxIter; round++) {
    let changed = 0;
    for (let i = 0; i < n; i++) {
      let best = 0;
      let bestDistance = distance(i, 0);
      for (let c = 1; c < used; c++) {
        const dist = distance(i, c);
        if (dist < bestDistance) { bestDistance = dist; best = c; }
      }
      nearest[i] = bestDistance;
      if (codes[i] !== best) { codes[i] = best; changed += 1; }
    }
    if (changed === 0) break;

    sums.fill(0);
    sizes.fill(0);
    for (let i = 0; i < n; i++) {
      const c = codes[i];
      sizes[c] += 1;
      for (let j = 0; j < d; j++) sums[c * d + j] += X[i * d + j];
    }
    for (let c = 0; c < used; c++) {
      if (sizes[c] > 0) {
        for (let j = 0; j < d; j++) centers[c * d + j] = sums[c * d + j] / sizes[c];
      } else {
        // An empty group: restart it on the cell that fits its own group worst.
        let farthest = 0;
        for (let i = 1; i < n; i++) if (nearest[i] > nearest[farthest]) farthest = i;
        moveCenterTo(c, farthest);
        nearest[farthest] = 0;                         // so that a second empty group picks another cell
      }
    }
  }

  // --- renumber: largest group first
  sizes.fill(0);
  const firstCell = new Int32Array(used).fill(n);
  for (let i = n - 1; i >= 0; i--) { sizes[codes[i]] += 1; firstCell[codes[i]] = i; }
  const order = [];
  for (let c = 0; c < used; c++) if (sizes[c] > 0) order.push(c);
  order.sort((a, b) => sizes[b] - sizes[a] || firstCell[a] - firstCell[b]);
  const renumber = new Int32Array(used);
  order.forEach((c, rank) => { renumber[c] = rank; });
  for (let i = 0; i < n; i++) codes[i] = renumber[codes[i]];
  return codes;
}
