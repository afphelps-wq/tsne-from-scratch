// Watches one folder (Downloads) for new files, read-only: it lists names
// and sizes and never opens a file. Calls onFile(name, folderListing) once a
// new file has stopped growing, so a download in progress is not reported.

import fs from 'node:fs';
import path from 'node:path';

export function watchFolder(dir, onFile, { settleMs = 2500, log = console } = {}) {
  const known = new Set(safeList(dir).map((f) => f.name));   // what was there before the pet started is not news
  const pending = new Map();

  function check(name) {
    clearTimeout(pending.get(name));
    pending.set(name, setTimeout(() => {
      pending.delete(name);
      if (known.has(name)) return;
      let stat;
      try { stat = fs.statSync(path.join(dir, name)); } catch { return; }   // gone again (a temp file)
      if (!stat.isFile()) return;
      known.add(name);
      onFile(name, safeList(dir));
    }, settleMs));
  }

  let watcher;
  try {
    watcher = fs.watch(dir, (event, name) => { if (name) check(name.toString()); });
  } catch (error) {
    log.warn(`Cannot watch ${dir}: ${error.message}. macOS may need to allow access to Downloads.`);
    return { close() {} };
  }
  return { close: () => { watcher.close(); for (const t of pending.values()) clearTimeout(t); } };
}

// listDownloads(dir, { limit }) -> what Ellie can tell you about the folder
//   { access: 'ok', total, files: [{ name, size, modified }] }  newest first, at most `limit`
//   { access: 'denied' }   macOS has not allowed this app into the folder
//   { access: 'missing' }  no such folder
// Names, sizes and dates only; no file is opened. Hidden files (.DS_Store,
// .localized) are left out.
export function listDownloads(dir, { limit = 40, fsImpl = fs } = {}) {
  let entries;
  try {
    entries = fsImpl.readdirSync(dir, { withFileTypes: true });
  } catch (error) {
    if (error.code === 'ENOENT') return { access: 'missing' };
    return { access: 'denied' };                     // EPERM / EACCES: Privacy & Security says no
  }
  const files = [];
  for (const e of entries) {
    if (e.name.startsWith('.')) continue;
    let stat;
    try { stat = fsImpl.statSync(path.join(dir, e.name)); } catch { continue; }
    const isDir = stat.isDirectory();
    if (!isDir && !stat.isFile()) continue;
    files.push({ name: isDir ? `${e.name}/` : e.name, size: isDir ? null : stat.size, modified: stat.mtimeMs });
  }
  files.sort((a, b) => b.modified - a.modified);
  return { access: 'ok', total: files.length, files: files.slice(0, limit) };
}

function safeList(dir) {
  try {
    return fs.readdirSync(dir, { withFileTypes: true })
      .filter((e) => e.isFile())
      .map((e) => {
        let size = 0;
        try { size = fs.statSync(path.join(dir, e.name)).size; } catch { /* vanished */ }
        return { name: e.name, size };
      });
  } catch {
    return [];
  }
}
