// Which files in Downloads the visualizer can take, and how they fit
// together. Mirrors what the site's upload box accepts (index.html,
// .upload-hint): a 10x folder (matrix.mtx + barcodes.tsv + features.tsv or
// genes.tsv, each plain or .gz), a metadata CSV, or one CSV/TSV table of at
// most 2 GB. Pure functions, no I/O.

export const MAX_TABLE_BYTES = 2 * 1024 ** 3;

// What one file is to the visualizer, by its name alone:
//   'mtx' | 'barcodes' | 'features' | 'table' | 'archive' | 'h5ad' | null
// 'archive' and 'h5ad' are not uploadable as they are, but worth a word:
// a .tar of a 10x folder needs unpacking, an .h5ad needs converting.
export function classify(name) {
  const lower = name.toLowerCase();
  if (lower.startsWith('.') || lower.endsWith('.crdownload') || lower.endsWith('.download') || lower.endsWith('.part')) return null;
  const base = lower.replace(/\.gz$/, '');
  if (/(^|[_.-])matrix\.mtx$/.test(base) || base.endsWith('.mtx')) return 'mtx';
  if (/(^|[_.-])barcodes\.tsv$/.test(base)) return 'barcodes';
  if (/(^|[_.-])(features|genes)\.tsv$/.test(base)) return 'features';
  if (base.endsWith('.csv') || base.endsWith('.tsv') || base.endsWith('.txt')) return 'table';
  if (base.endsWith('.h5ad')) return 'h5ad';
  if (/\.(tar|tgz|zip)$/.test(lower) || lower.endsWith('.tar.gz')) return 'archive';
  return null;
}

// The 10x prefix of a file name: GSM123_matrix.mtx.gz -> 'gsm123_'. Files
// of one 10x folder downloaded side by side share it.
export function tenxPrefix(name) {
  const match = /^(.*?)(matrix\.mtx|barcodes\.tsv|features\.tsv|genes\.tsv)(\.gz)?$/i.exec(name);
  return match ? match[1].toLowerCase() : null;
}

// Given every file in the folder ({ name, size }), what the pet can say about
// the newly arrived one. Returns null for a file it has nothing to say about,
// otherwise { kind, ready, files, note }:
//   ready  true when the upload box would take it as it is
//   files  the names to drop into the upload box together
//   note   one plain sentence for the speech bubble
export function assess(newName, folder) {
  const kind = classify(newName);
  if (!kind) return null;
  const entry = folder.find((f) => f.name === newName);
  const size = entry ? entry.size : 0;

  if (kind === 'mtx' || kind === 'barcodes' || kind === 'features') {
    const prefix = tenxPrefix(newName) ?? '';
    const parts = { mtx: null, barcodes: null, features: null };
    for (const f of folder) {
      const k = classify(f.name);
      if (k in parts && (tenxPrefix(f.name) ?? '') === prefix && !parts[k]) parts[k] = f.name;
    }
    const files = Object.values(parts).filter(Boolean);
    const missing = Object.keys(parts).filter((k) => !parts[k]);
    if (missing.length === 0) {
      return { kind: '10x', ready: true, files, note: `A full 10x folder landed in Downloads (${files.join(', ')}). Drop all three into the visualizer's upload box.` };
    }
    return { kind: '10x', ready: false, files, note: `Part of a 10x folder arrived (${files.join(', ')}). Still waiting for ${missing.map((m) => (m === 'mtx' ? 'matrix.mtx' : m === 'features' ? 'features.tsv' : 'barcodes.tsv')).join(' and ')}.` };
  }
  if (kind === 'table') {
    if (size > MAX_TABLE_BYTES) return { kind, ready: false, files: [newName], note: `${newName} is over the visualizer's 2 GB limit for one table.` };
    return { kind, ready: true, files: [newName], note: `${newName} looks like a table the visualizer can take. If it is counts or PCs per cell, drop it into the upload box.` };
  }
  if (kind === 'h5ad') {
    return { kind, ready: false, files: [newName], note: `${newName} is an AnnData file. The visualizer reads 10x folders and CSV/TSV tables, so export it first, for example with scanpy: adata.to_df().to_csv(...), or write X, obs_names and var_names as a 10x folder.` };
  }
  if (kind === 'archive') {
    return { kind, ready: false, files: [newName], note: `${newName} is an archive. If it holds a 10x folder (GEO's _RAW.tar usually does), unpack it and drop matrix, barcodes and features in together.` };
  }
  return null;
}
