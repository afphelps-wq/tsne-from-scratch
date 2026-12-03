// The link to Ellie, the elephant pet (pet/ in this repository), a desktop companion
// that gives hints about what the page is showing.
//
// Only in a browser that has met Ellie: she opens the page with ?ellie, which
// the page remembers (localStorage), so from then on every visit connects on
// its own. Anyone else's browser never tries, so it sees no local-network
// prompt and no failed connections in the console. ?ellie=off forgets it.
//
// Once on, the page tries ws://127.0.0.1:47213. If the pet is running, the
// page sends it a summary snapshot whenever something changes: the dataset,
// the tab on screen, a run's phase, its scores. If the pet is not running the
// page tries again now and then and works exactly as without it.
//
// What is sent: names, counts and summary numbers (see summarize below).
// Never the cells' data, positions or counts. Nothing leaves this computer:
// 127.0.0.1 is this Mac.
//
// Chrome asks once whether this site may "access other apps and services on
// this device"; the pet only hears from the page after "Allow".

export const PET_PORT = 47213;

// summarize({ dataset, tab, compare }) -> a JSON-ready snapshot
// What it is for: the one message the pet reads.
// Input:  dataset = the current Dataset (src/dataset.js), or null
//         tab     = { id, label, runId, phase, options, frame, metrics,
//                     preservation, positions, dims, runtimeMs } for the
//                   algorithm tab on screen, or null (the Compare tab, or no
//                   data yet). positions is Float32Array(dims * N) or null,
//                   dims 2 or 3 (2 if left out); preservation is
//                   { values: Float32Array(N), mean, k } or null.
//         compare = [{ id, label, result }] for the other tabs; result is
//                   the tab's finished run (main.js finishedRun) or null
// Output: { dataset, tab, compare } with every array reduced to a summary.
//   tab.dims says whether the picture on screen is 2D or 3D: a count,
//   never a position. (The frame summary leaves out the frame's own dims,
//   which says the same.)
//   Per label of the active label column: its cell count, the centroid and
//   root-mean-square spread of its cells in the current picture (cx, cy,
//   and cz for a 3D picture), and its cells' mean neighbor preservation.
// Cost:   O(N) per call.
export function summarize({ dataset, tab, compare = [] }) {
  const column = dataset && dataset.activeLabel >= 0 ? dataset.labelColumns[dataset.activeLabel] : null;
  const out = { dataset: null, tab: null, compare: [] };

  if (dataset) {
    out.dataset = {
      name: dataset.name,
      source: dataset.source,
      n: dataset.n,
      d: dataset.d,
      hasCounts: Boolean(dataset.counts || dataset.loadCounts),
      notes: (dataset.notes || []).slice(0, 10),
      label: column ? { name: column.name, categories: categoryCounts(column) } : null,
    };
  }

  if (tab) {
    out.tab = {
      id: tab.id,
      label: tab.label,
      runId: tab.runId,
      phase: tab.phase,
      options: plainNumbers(tab.options),
      frame: tab.frame ? plainNumbers(tab.frame, ['type', 'runId', 'positions', 'dims']) : null,
      trustworthiness: tab.metrics ? tab.metrics.trustworthiness ?? null : null,
      k: tab.metrics ? tab.metrics.k ?? null : null,
      preservation: tab.preservation ? {
        mean: tab.preservation.mean,
        k: tab.preservation.k,
        byLabel: column ? labelMeans(column, tab.preservation.values) : [],
      } : null,
      dims: tab.dims ?? 2,
      clusters: column && tab.positions ? labelGeometry(column, tab.positions, tab.dims ?? 2) : [],
      runtimeMs: tab.runtimeMs ?? null,
    };
  }

  for (const entry of compare) {
    if (!entry.result) continue;
    out.compare.push({
      id: entry.id,
      label: entry.label,
      trustworthiness: entry.result.trustworthiness,
      preservation: entry.result.preservation ? entry.result.preservation.mean : null,
      runtimeMs: entry.result.runtimeMs,
    });
  }
  return out;
}

function categoryCounts(column) {
  const counts = new Array(column.categories.length).fill(0);
  for (const code of column.codes) if (code >= 0 && code < counts.length) counts[code] += 1;
  return column.categories.map((name, i) => ({ name, count: counts[i] }));
}

// Mean of `values` over each label's cells, for labels that have cells.
function labelMeans(column, values) {
  if (!values || values.length !== column.codes.length) return [];
  const sum = new Float64Array(column.categories.length);
  const count = new Float64Array(column.categories.length);
  column.codes.forEach((code, i) => {
    if (code < 0 || code >= sum.length || !Number.isFinite(values[i])) return;
    sum[code] += values[i];
    count[code] += 1;
  });
  return column.categories
    .map((name, c) => ({ name, mean: count[c] ? sum[c] / count[c] : null }))
    .filter((x) => x.mean !== null);
}

// Each label's centroid and RMS distance from it, in the picture's units.
// positions holds dims numbers per cell (2 or 3). For dims = 2 the result is
// exactly what it was before 3D existed ({ name, count, cx, cy, spread });
// a 3D picture adds cz. O(N * dims).
function labelGeometry(column, positions, dims = 2) {
  const L = column.categories.length;
  if (positions.length !== dims * column.codes.length) return [];
  const sx = new Float64Array(L), sy = new Float64Array(L), sz = new Float64Array(L), sxx = new Float64Array(L), n = new Float64Array(L);
  column.codes.forEach((c, i) => {
    const x = positions[dims * i], y = positions[dims * i + 1], z = dims === 3 ? positions[dims * i + 2] : 0;
    if (c < 0 || c >= L || !Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) return;
    sx[c] += x; sy[c] += y; sz[c] += z; sxx[c] += x * x + y * y + z * z; n[c] += 1;
  });
  const out = [];
  for (let c = 0; c < L; c++) {
    if (!n[c]) continue;
    const cx = sx[c] / n[c], cy = sy[c] / n[c], cz = sz[c] / n[c];
    const spread = Math.sqrt(Math.max(0, sxx[c] / n[c] - cx * cx - cy * cy - cz * cz));
    out.push(dims === 3 ? { name: column.categories[c], count: n[c], cx, cy, cz, spread } : { name: column.categories[c], count: n[c], cx, cy, spread });
  }
  return out;
}

// The number, boolean and short string fields of an object, without `skip`.
function plainNumbers(object, skip = []) {
  const out = {};
  if (!object) return out;
  for (const [key, value] of Object.entries(object)) {
    if (skip.includes(key)) continue;
    if (typeof value === 'number' && Number.isFinite(value)) out[key] = value;
    else if (typeof value === 'boolean') out[key] = value;
    else if (typeof value === 'string' && value.length < 80) out[key] = value;
  }
  return out;
}

export const PET_FLAG = 'ellie';

// petWanted(location, storage) -> boolean
// What it is for: whether this browser should look for the pet at all.
// Input:  location = window.location (reads .search), storage = localStorage or null.
//         ?ellie (or ?ellie=on) turns it on and remembers; ?ellie=off forgets.
// Output: true when on. Never throws (storage can be blocked).
export function petWanted(location, storage) {
  let param = null;
  try { param = new URLSearchParams(location && location.search || '').get(PET_FLAG); } catch { /* no URL */ }
  try {
    if (param === 'off') { storage && storage.removeItem(PET_FLAG); return false; }
    if (param !== null) { storage && storage.setItem(PET_FLAG, '1'); return true; }
    return Boolean(storage && storage.getItem(PET_FLAG) === '1');
  } catch {
    return param !== null && param !== 'off';
  }
}

// createPetBridge(getSnapshot) -> { notify(reason), isOpen(), enable(), disable(), retryNow(), wake(), set(key, value) }
// What it is for: keeping the pet up to date. Call notify() whenever the
//   page changes; it sends getSnapshot() if the pet is connected. 'frame'
//   notifications (many per second during a run) are sent at most every 3 s;
//   every other reason is sent at once.
// Off in automated browsers (navigator.webdriver), so the page's tests do
//   not see failed connection attempts in the console, and off in browsers
//   that never met Ellie until enable() (the Wake Ellie button) turns it on;
//   disable() stops the retries again if she never answered.
// retryNow() tries at once instead of waiting out the backoff, for when we
//   know Ellie is starting. wake() asks a connected Ellie to walk back in.
// set(key, value) changes one of Ellie's switches (pet/lib/bridge.js SETTABLE);
//   she answers with { type: 'settings', settings }, which goes to
//   onSettings, as it does on every connect. onClose(): she went away.
export function createPetBridge(getSnapshot, {
  url = `ws://127.0.0.1:${PET_PORT}`,
  WebSocketImpl = globalThis.WebSocket,
  enabled = !(globalThis.navigator && globalThis.navigator.webdriver),
  now = () => Date.now(),
  setTimer = (fn, ms) => setTimeout(fn, ms),
  clearTimer = (id) => clearTimeout(id),
  onSettings = () => {},
  onClose = () => {},
} = {}) {
  let on = enabled;
  let socket = null;
  let open = false;
  let retryMs = 2000;
  let retryTimer = null;
  let lastFrameSent = 0;

  function connect() {
    retryTimer = null;
    if (!on || !WebSocketImpl || socket) return;     // one socket at a time
    try {
      socket = new WebSocketImpl(url);
    } catch {
      return;   // a browser that refuses outright: no pet for this page
    }
    socket.onopen = () => { open = true; retryMs = 2000; send('hello'); };
    socket.onmessage = (event) => {
      let message;
      try { message = JSON.parse(event.data); } catch { return; }
      if (message && message.type === 'settings' && message.settings && typeof message.settings === 'object') onSettings(message.settings);
    };
    socket.onclose = () => {
      if (open) onClose();
      open = false;
      socket = null;
      if (retryTimer !== null) clearTimer(retryTimer);
      retryTimer = setTimer(connect, retryMs);
      retryMs = Math.min(retryMs * 2, 60000);        // 2 s, 4 s, ... at most once a minute
    };
    socket.onerror = () => {};                       // onclose follows and schedules the retry
  }

  function send(reason) {
    if (!open || !socket) return;
    let snapshot;
    try { snapshot = getSnapshot(); } catch { return; }
    try { socket.send(JSON.stringify({ type: 'stats', reason, snapshot })); } catch { /* closing */ }
  }

  connect();

  return {
    notify(reason) {
      if (!open) return;
      if (reason === 'frame') {
        if (now() - lastFrameSent < 3000) return;
        lastFrameSent = now();
      }
      send(reason);
    },
    isOpen: () => open,
    isOn: () => on,
    enable() {
      if (on) return;
      on = true;
      connect();
    },
    disable() {
      on = false;
      if (retryTimer !== null) { clearTimer(retryTimer); retryTimer = null; }
      if (socket && !open) { const s = socket; socket = null; s.onclose = null; try { s.close(); } catch { /* already gone */ } }
    },
    retryNow() {
      if (!on || socket) return;
      if (retryTimer !== null) { clearTimer(retryTimer); retryTimer = null; }
      retryMs = 2000;
      connect();
    },
    wake() {
      if (!open || !socket) return false;
      try { socket.send(JSON.stringify({ type: 'wake' })); return true; } catch { return false; }
    },
    set(key, value) {
      if (!open || !socket) return false;
      try { socket.send(JSON.stringify({ type: 'set', key, value })); return true; } catch { return false; }
    },
  };
}

// The link the pet registers with macOS (pet/lib/urlLauncher.js). Opening it
// starts Ellie, or brings a running Ellie back on screen.
export const PET_LAUNCH_URL = 'ellie://wake';

// Where someone without Ellie finds out how to get her.
export const PET_HELP_URL = 'https://github.com/afphelps-wq/tsne-from-scratch/tree/main/pet#readme';

// downloadsText(settings) -> the line under the Downloads switch.
// settings = what Ellie last sent ({ seeDownloads, downloads: { access, total } }).
export function downloadsText(settings) {
  if (!settings || !settings.seeDownloads) return 'Off. She won\'t look at the folder.';
  const d = settings.downloads;
  if (!d) return 'On.';
  if (d.access === 'denied') return 'On, but macOS hasn\'t let her in. System Settings › Privacy & Security › Files and Folders › Electron › Downloads, then restart Ellie.';
  if (d.access === 'missing') return 'On, but the folder in her settings doesn\'t exist.';
  const n = d.total ?? 0;
  return `On. She can see ${n.toLocaleString('en-US')} item${n === 1 ? '' : 's'}: names, sizes and dates, never what's inside.`;
}

// wakeEllie({ bridge, storage, openUrl }) -> Promise<'woken' | 'launched' | 'missing'>
// What it is for: the Wake Ellie button.
//   - Remembers ?ellie in this browser (like opening the page from Ellie), so
//     later visits connect on their own.
//   - Ellie already connected: asks her to walk back in -> 'woken'.
//   - Otherwise opens ellie://wake, which starts her if she is installed
//     (Chrome asks once first), and keeps trying the connection for waitMs
//     -> 'launched' when she answers, 'missing' if she never does (not
//     installed, or the browser prompt was declined).
//     On 'missing', a browser that had not met Ellie before forgets her
//     again, so it does not keep knocking on a door nobody will open.
export function wakeEllie({
  bridge, storage, openUrl,
  setTimer = (fn, ms) => setTimeout(fn, ms),
  waitMs = 15000, pollMs = 500,
}) {
  let metBefore = false;
  try { metBefore = Boolean(storage && storage.getItem(PET_FLAG) === '1'); } catch { /* blocked storage */ }
  try { storage && storage.setItem(PET_FLAG, '1'); } catch { /* blocked storage: this visit only */ }
  const wasOn = bridge.isOn ? bridge.isOn() : metBefore;
  bridge.enable();
  if (bridge.isOpen()) {
    bridge.wake();
    return Promise.resolve('woken');
  }
  try { openUrl(PET_LAUNCH_URL); } catch { /* no handler: we find out below */ }
  return new Promise((resolve) => {
    let waited = 0;
    const check = () => {
      if (bridge.isOpen()) { resolve('launched'); return; }
      waited += pollMs;
      if (waited >= waitMs) {
        if (!metBefore && !wasOn) {
          try { storage && storage.removeItem(PET_FLAG); } catch { /* blocked storage */ }
          bridge.disable?.();
        }
        resolve('missing');
        return;
      }
      if (waited % 2000 === 0) bridge.retryNow();     // Electron takes a few seconds to start
      setTimer(check, pollMs);
    };
    setTimer(check, pollMs);
  });
}
