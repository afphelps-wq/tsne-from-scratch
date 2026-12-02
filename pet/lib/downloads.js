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
