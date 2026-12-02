// A static file server for the end-to-end tests: serves the repository's
// root folder, which is exactly what GitHub Pages serves, on 127.0.0.1.
//
//   node e2e/serve.js 4173
//
// The page needs a server and cannot be opened as a file: browsers do not
// load ES modules or start module workers from file:// addresses.
// Node's own http module is enough; nothing is installed for this.

import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { extname, join, normalize, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = fileURLToPath(new URL('..', import.meta.url));     // the repository root
const PORT = Number(process.argv[2]) || 4173;

// The Content-Type of each kind of file the page loads. A module script must
// be served as JavaScript or the browser refuses to run it.
const TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.json': 'application/json',
  '.svg': 'image/svg+xml',
  '.csv': 'text/csv',
  '.bin': 'application/octet-stream',
  '.gz': 'application/gzip',
};

createServer(async (request, response) => {
  // The path without its query string, decoded ("%20" back to a space).
  const path = decodeURIComponent(new URL(request.url, 'http://localhost').pathname);
  // normalize() resolves ".." parts; a path that still climbs out of the
  // root after that is refused.
  const file = normalize(join(ROOT, path === '/' ? 'index.html' : path));
  if (!file.startsWith(ROOT.endsWith(sep) ? ROOT : ROOT + sep)) {
    response.writeHead(403).end();
    return;
  }
  try {
    const body = await readFile(file);
    response.writeHead(200, { 'content-type': TYPES[extname(file)] || 'application/octet-stream', 'cache-control': 'no-store' });
    response.end(body);
  } catch {
    response.writeHead(404).end();
  }
}).listen(PORT, '127.0.0.1', () => {
  console.log(`Serving ${ROOT} at http://127.0.0.1:${PORT}/`);
});
