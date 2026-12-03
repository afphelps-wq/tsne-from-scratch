// Ellie, the elephant pet: the Electron main process.
//
// What runs here
//   - The pet window: transparent, always on top, the full width of the
//     screen and 380 px tall at the bottom. Clicks go through it to the apps
//     underneath except where the elephant or its bubble is.
//   - A menu bar item (the elephant emoji) with Pause, Set API key, Open
//     settings file and Quit.
//   - The bridge (lib/bridge.js): the visualizer connects to it on its own
//     and sends its summary numbers.
//   - The Chrome watcher (lib/chrome.js): the active tab's URL every few
//     seconds; for a page on a science host, its text, then a comment.
//   - The Downloads watcher (lib/downloads.js): new files the visualizer
//     can take.
//   - Claude (lib/claude.js) on her own API key, within a daily budget.

import { app, BrowserWindow, Menu, Tray, ipcMain, nativeImage, screen, shell } from 'electron';
import path from 'node:path';
import os from 'node:os';
import { fileURLToPath } from 'node:url';

import { loadConfig, writeDefaultConfig, saveConfigValue } from './lib/config.js';
import { startBridge } from './lib/bridge.js';
import { activeTab, readPage } from './lib/chrome.js';
import { watchFolder, listDownloads } from './lib/downloads.js';
import { assess } from './lib/files.js';
import { isScienceUrl, isSiteUrl, findAccessions, geoUrl } from './lib/page.js';
import { askPrompt, pagePrompt, runPrompt, chatMessages } from './lib/prompts.js';
import { createBudget } from './lib/budget.js';
import { createClaude } from './lib/claude.js';
import { createKeystore } from './lib/keystore.js';
import { VOICE, KEY_WINDOW, pick, isGoAway } from './lib/voice.js';
import { createLoginItem } from './lib/loginItem.js';
import { windowY, liftOf, loadPlace, savePlace, PLACE_FILE } from './lib/place.js';
import { createUrlLauncher, URL_SCHEME } from './lib/urlLauncher.js';
import { execFile } from 'node:child_process';
import fs from 'node:fs';

const here = path.dirname(fileURLToPath(import.meta.url));
const WINDOW_HEIGHT = 380;   // room for Ellie and a chat bubble above her

let config;
let petWindow = null;
let keyWindow = null;
let tray = null;
let paused = false;
let away = false;            // told to go away: walked off, window hidden until called back
const chatHistory = [];     // the last few chat turns, for context
let claude = null;
let keystore;
let budget;
let bridge = null;          // the visualizer's WebSocket (lib/bridge.js)
let downloadsWatcher = null; // lib/downloads.js watchFolder, while seeDownloads is on
let configPath = null;
let place = { x: null, lift: 0, parked: false };   // where she was left (lib/place.js)
let placeFile = null;
let dragBaseY = null;      // the strip's y when a drag began
let loginItem = null;      // Start at login (lib/loginItem.js)

// What the pet knows right now.
const state = {
  stats: null,              // the visualizer's latest snapshot
  siteConnected: false,
  lastDatasetKey: null,     // so a new dataset is greeted once
  lastRunKey: null,         // so one finished run gets one hint
  tab: null,                // { url, title } of Chrome's active tab
  seenPages: new Set(),     // pages already commented on (or judged not worth it)
  readingPage: false,
};

// One Ellie at a time. With Start at login on, a second copy (say, from
// `npm start` while the login one is running) would put two elephants on the
// screen; instead the second copy quits and the first one walks back in.
if (!app.requestSingleInstanceLock()) {
  app.quit();
} else {
  // Also how the Wake Ellie button reaches a running Ellie when it starts her
  // through the ellie:// launcher (lib/urlLauncher.js).
  app.on('second-instance', () => wake());
  // Packaged: macOS hands ellie:// links to this app directly.
  app.on('open-url', (event) => { event.preventDefault(); if (app.isReady()) wake(); });
  if (app.isPackaged) app.setAsDefaultProtocolClient(URL_SCHEME);
}

app.whenReady().then(() => {
  if (process.platform === 'darwin') app.dock.hide();     // a pet, not an app with a Dock icon
  const userData = app.getPath('userData');
  const configFile = path.join(userData, 'pet-config.json');
  configPath = configFile;
  placeFile = path.join(userData, PLACE_FILE);
  place = loadPlace(fs, placeFile);
  writeDefaultConfig(configFile);
  config = loadConfig(configFile);
  keystore = createKeystore(path.join(userData, 'anthropic-key.bin'));
  budget = createBudget({ dailyCap: config.dailyCallCap, minGapMs: config.minGapMs });
  connectClaude();

  // Start at login: on by default the first time Ellie runs; after that only
  // the menu bar toggle changes it. refresh() keeps it pointing at this copy
  // if the repository folder was moved.
  loginItem = createLoginItem({ app, fs, homeDir: os.homedir(), execPath: process.execPath, platform: process.platform });
  try {
    loginItem.applyFirstRunDefault();
    loginItem.refresh();
  } catch (err) {
    console.error('Start at login could not be set up:', err);
  }

  // The ellie:// link the visualizer's Wake Ellie button opens. Built in the
  // background; a failure only means the button cannot start her.
  createUrlLauncher({ app, fs, homeDir: os.homedir(), execPath: process.execPath, platform: process.platform, run: runCommand })
    .ensure()
    .catch((err) => console.error('The ellie:// launcher could not be set up:', err));

  createPetWindow();
  createTray(configFile);
  bridge = startBridge({
    port: config.port,
    allowedOrigins: config.allowedOrigins,
    onConnect: () => {
      state.siteConnected = true;
      say({ say: pick(VOICE.connected), mood: 'happy' });
      refreshTray();
    },
    onDisconnect: () => { state.siteConnected = false; refreshTray(); },
    onStats,
    onWake: wake,
    onSet: (key, value) => { if (key === 'seeDownloads') setSeeDownloads(value); },
    getSettings: ellieSettings,
  });
  setInterval(pollChrome, config.chromePollMs);
  if (config.seeDownloads) startWatchingDownloads();

  if (!claude) setTimeout(() => say({ say: pick(VOICE.noKey), mood: 'curious' }), 1500);
});

app.on('window-all-closed', (event) => event.preventDefault());   // the tray keeps the pet alive

function connectClaude() {
  const apiKey = keystore.get();
  claude = apiKey ? createClaude({ apiKey, model: config.model, effort: config.effort, budget }) : null;
}


/**********************************************
 *                 Windows                    *
 **********************************************/

function createPetWindow() {
  const { workArea } = screen.getPrimaryDisplay();
  petWindow = new BrowserWindow({
    x: workArea.x,
    y: windowY(workArea, WINDOW_HEIGHT, place.lift),
    width: workArea.width,
    height: WINDOW_HEIGHT,
    transparent: true,
    frame: false,
    resizable: false,
    movable: false,
    hasShadow: false,
    focusable: false,
    skipTaskbar: true,
    alwaysOnTop: true,
    webPreferences: { preload: path.join(here, 'preload.cjs'), sandbox: true, contextIsolation: true },
  });
  petWindow.setAlwaysOnTop(true, 'floating');
  petWindow.setVisibleOnAllWorkspaces(true, { visibleOnFullScreen: true });
  petWindow.setIgnoreMouseEvents(true, { forward: true });         // clicks pass through, mouse moves still arrive
  petWindow.loadFile(path.join(here, 'renderer', 'index.html'));
  petWindow.webContents.once('did-finish-load', () => petWindow.webContents.send('pet:config', { walkSpeed: config.walkSpeed, place }));

  // Keep it where she was left when the Dock or the display changes.
  screen.on('display-metrics-changed', () => {
    const area = screen.getPrimaryDisplay().workArea;
    petWindow.setBounds({ x: area.x, y: windowY(area, WINDOW_HEIGHT, place.lift), width: area.width, height: WINDOW_HEIGHT });
  });
}

function openKeyWindow() {
  if (keyWindow) { keyWindow.focus(); return; }
  keyWindow = new BrowserWindow({
    width: 420, height: 230, resizable: false, title: 'Ellie: API key',
    webPreferences: { preload: path.join(here, 'preload.cjs'), sandbox: true, contextIsolation: true },
  });
  keyWindow.loadFile(path.join(here, 'renderer', 'key.html'));
  keyWindow.on('closed', () => { keyWindow = null; });
}

function createTray(configFile) {
  tray = new Tray(nativeImage.createEmpty());
  tray.setTitle('🐘');
  tray.setToolTip('Ellie');
  tray.configFile = configFile;
  refreshTray();
}

function refreshTray() {
  if (!tray) return;
  tray.setContextMenu(Menu.buildFromTemplate([
    { label: state.siteConnected ? 'Visualizer: connected' : 'Visualizer: not open', enabled: false },
    { label: claude ? `Claude: ${budget.used()} of ${config.dailyCallCap} calls today` : 'Claude: no API key', enabled: false },
    { type: 'separator' },
    { label: away ? 'Ellie: come back' : 'Ellie: go away', click: () => (away ? comeBack() : goAway()) },
    ...(place.parked ? [{ label: 'Ellie: walk around again', click: unpark }] : []),
    { label: 'Give me a hint', click: () => askNow() },
    { label: 'Open visualizer', click: openSite },
    { label: paused ? 'Resume watching' : 'Pause watching', click: () => { paused = !paused; refreshTray(); say({ say: pick(paused ? VOICE.paused : VOICE.resumed), mood: 'curious' }); } },
    { type: 'separator' },
    { label: 'See Downloads', type: 'checkbox', checked: Boolean(config?.seeDownloads), click: (item) => setSeeDownloads(item.checked) },
    { label: 'Start at login', type: 'checkbox', checked: loginItemOn(), click: (item) => toggleLoginItem(item.checked) },
    { label: 'Set API key…', click: openKeyWindow },
    { label: 'Open settings file', click: () => shell.openPath(tray.configFile) },
    { type: 'separator' },
    { label: 'Quit', role: 'quit' },
  ]));
}

function loginItemOn() {
  try { return Boolean(loginItem && loginItem.isEnabled()); } catch { return false; }
}

function toggleLoginItem(on) {
  try {
    loginItem.setEnabled(on);
  } catch (err) {
    console.error('Start at login could not be changed:', err);
  }
  refreshTray();      // the checkmark shows what is really set, not what was clicked
}


/**********************************************
 *            Talking to the renderer         *
 **********************************************/

// Show a bubble. `answer` is { say, mood, actions? }.
function say(answer) {
  if (!petWindow || !answer?.say || away) return;
  petWindow.webContents.send('pet:say', { text: answer.say, mood: answer.mood ?? 'happy', actions: answer.actions ?? [] });
}

ipcMain.on('pet:hover', (_event, over) => {
  petWindow?.setIgnoreMouseEvents(!over, { forward: true });
});

ipcMain.on('pet:hint', () => askNow());
ipcMain.on('pet:chat', (_event, text) => chat(String(text)));
// Dragging Ellie: the strip follows the mouse up and down, and when she is
// let go she stays there (parked) until "Walk around again" in the menu.
ipcMain.on('pet:drag-start', () => { dragBaseY = petWindow?.getBounds().y ?? null; });
ipcMain.on('pet:drag-move', (_event, dy) => {
  if (!petWindow || dragBaseY === null || !Number.isFinite(dy)) return;
  const area = screen.getPrimaryDisplay().workArea;
  const y = windowY(area, WINDOW_HEIGHT, liftOf(area, WINDOW_HEIGHT, dragBaseY + dy));
  const b = petWindow.getBounds();
  if (b.y !== y) petWindow.setBounds({ x: b.x, y, width: b.width, height: b.height });
});
ipcMain.on('pet:drag-end', (_event, x) => {
  dragBaseY = null;
  if (!petWindow) return;
  const area = screen.getPrimaryDisplay().workArea;
  place = { x: Number.isFinite(x) ? x : null, lift: liftOf(area, WINDOW_HEIGHT, petWindow.getBounds().y), parked: true };
  try { savePlace(fs, placeFile, place); } catch (err) { console.error('Could not save where Ellie is:', err); }
  refreshTray();
});

// Back to walking along the bottom of the screen.
function unpark() {
  place = { x: null, lift: 0, parked: false };
  try { savePlace(fs, placeFile, place); } catch (err) { console.error('Could not save where Ellie is:', err); }
  const area = screen.getPrimaryDisplay().workArea;
  const b = petWindow?.getBounds();
  if (b) petWindow.setBounds({ x: b.x, y: windowY(area, WINDOW_HEIGHT, 0), width: b.width, height: b.height });
  petWindow?.webContents.send('pet:unpark');
  refreshTray();
}

ipcMain.on('pet:left', () => { petWindow?.setFocusable(false); petWindow?.hide(); });

// The chat box needs keyboard focus; the rest of the time Ellie never takes it.
ipcMain.on('pet:focus', (_event, on) => {
  if (!petWindow) return;
  petWindow.setFocusable(Boolean(on));
  if (on) {
    if (process.platform === 'darwin') app.focus({ steal: true });
    petWindow.focus();
  } else {
    petWindow.blur();
  }
});

// A bubble button. Only these kinds exist; the URL of 'open-url' must be
// one the pet put there itself (a GEO page or the site).
ipcMain.on('pet:action', (_event, action) => {
  if (!action || typeof action !== 'object') return;
  if (action.kind === 'open-site') openSite();
  if (action.kind === 'open-url' && typeof action.url === 'string' && /^https:\/\/(www\.ncbi\.nlm\.nih\.gov\/geo\/|afphelps-wq\.github\.io\/)/.test(action.url)) shell.openExternal(action.url);
  if (action.kind === 'reveal' && typeof action.name === 'string' && !action.name.includes('/')) {
    shell.showItemInFolder(path.join(os.homedir(), config.downloadsFolder, action.name));
  }
});

ipcMain.handle('key:set', (_event, key) => {
  if (typeof key !== 'string' || !/^sk-ant-[A-Za-z0-9_-]{20,}$/.test(key.trim())) {
    return { ok: false, message: KEY_WINDOW.notAKey };
  }
  try {
    keystore.set(key);
  } catch (error) {
    return { ok: false, message: error.message };
  }
  connectClaude();
  refreshTray();
  say({ say: pick(VOICE.keySaved), mood: 'happy' });
  setTimeout(() => keyWindow?.close(), 1200);
  return { ok: true, message: KEY_WINDOW.saved };
});

ipcMain.handle('key:clear', () => { keystore.clear(); connectClaude(); refreshTray(); return { ok: true, message: KEY_WINDOW.forgotten }; });


/**********************************************
 *         What the pet reacts to             *
 **********************************************/

async function onStats(snapshot, reason) {
  state.stats = snapshot;
  const ds = snapshot.dataset;
  if (ds) {
    const key = `${ds.name}|${ds.n}|${ds.d}`;
    if (key !== state.lastDatasetKey) {
      const first = state.lastDatasetKey === null;
      state.lastDatasetKey = key;
      if (!first || ds.source !== 'builtin') say({ say: VOICE.newData(ds.name, ds.n.toLocaleString('en-US')), mood: 'curious' });
    }
  }
  const t = snapshot.tab;
  if (reason !== 'done' || !t || paused || !claude) return;
  const runKey = `${state.lastDatasetKey}|${t.id}|${t.runId}`;
  if (runKey === state.lastRunKey) return;
  state.lastRunKey = runKey;
  const answer = await claude.ask(runPrompt(snapshot));
  refreshTray();
  if (answer?.worth_saying) say({ ...answer, actions: [] });
}

async function askNow() {
  if (away) return;
  if (!claude) { openKeyWindow(); return; }
  petWindow?.webContents.send('pet:thinking');
  const page = state.tab && isScienceUrl(state.tab.url, config.scienceHosts) ? state.tab : null;
  const answer = await claude.ask(askPrompt(state.stats, page), { urgent: true });
  refreshTray();
  if (answer) say({ ...answer, say: answer.worth_saying ? answer.say : pick(VOICE.nothingToSay), actions: datasetActions(answer) });
  else say({ say: budget.used() >= config.dailyCallCap ? VOICE.capHit(config.dailyCallCap) : pick(VOICE.offline), mood: 'concerned' });
}

// She typed something. "go away" and friends work at once, without Claude.
async function chat(text) {
  if (isGoAway(text)) { goAway(); return; }
  if (!claude) { say({ say: pick(VOICE.noKeyChat), mood: 'concerned' }); return; }
  petWindow?.webContents.send('pet:thinking');
  const page = state.tab && isScienceUrl(state.tab.url, config.scienceHosts) ? state.tab : null;
  const messages = chatMessages(chatHistory, text, state.stats, page, config.seeDownloads ? listDownloads(downloadsDir()) : null);
  const answer = await claude.ask(messages, { urgent: true });
  refreshTray();
  if (!answer) {
    say({ say: budget.used() >= config.dailyCallCap ? VOICE.capHit(config.dailyCallCap) : pick(VOICE.offline), mood: 'concerned' });
    return;
  }
  // Remember the turn without the snapshot, which is resent fresh each time.
  chatHistory.push({ role: 'user', content: text }, { role: 'assistant', content: JSON.stringify(answer) });
  while (chatHistory.length > 12) chatHistory.splice(0, 2);
  if (answer.leave) { say({ say: answer.say, mood: 'curious' }); goAway({ quiet: true }); return; }
  say({ ...answer, say: answer.say || pick(VOICE.nothingToSay), actions: datasetActions(answer) });
}

// Walk off the screen; the window hides when she is gone (pet:left).
function goAway({ quiet = false } = {}) {
  if (away) return;
  if (!quiet) say({ say: pick(VOICE.leaving), mood: 'curious' });
  away = true;
  refreshTray();
  setTimeout(() => petWindow?.webContents.send('pet:leave'), 1800);
}

// The Wake Ellie button, or a second start: walk back in if she left,
// otherwise a little hello so you can see it worked.
function wake() {
  if (away) { comeBack(); return; }
  petWindow?.showInactive();
  say({ say: pick(VOICE.here), mood: 'happy' });
}

// One command for lib/urlLauncher.js, with no shell in between.
function runCommand(file, args) {
  return new Promise((resolve, reject) => {
    execFile(file, args, (err, stdout, stderr) => (err ? reject(new Error(`${path.basename(file)}: ${stderr || err.message}`)) : resolve(stdout)));
  });
}

function comeBack() {
  away = false;
  refreshTray();
  petWindow?.showInactive();
  petWindow?.webContents.send('pet:return');
  setTimeout(() => say({ say: pick(VOICE.back), mood: 'happy' }), 2500);
}

async function pollChrome() {
  if (paused || state.readingPage) return;
  const tab = await activeTab();
  if (!tab || tab.url === state.tab?.url) { if (tab) state.tab = tab; return; }
  state.tab = tab;
  if (!claude || state.seenPages.has(tab.url)) return;
  if (isSiteUrl(tab.url, config.siteUrl) || !isScienceUrl(tab.url, config.scienceHosts)) return;
  state.seenPages.add(tab.url);
  state.readingPage = true;
  try {
    const page = await readPage(tab);
    if (!page || state.tab?.url !== tab.url) return;          // she has moved on
    page.accessions = findAccessions(page.text + ' ' + page.url);
    const answer = await claude.ask(pagePrompt(page));
    refreshTray();
    if (answer?.worth_saying) say({ ...answer, actions: datasetActions(answer) });
  } finally {
    state.readingPage = false;
  }
}

// Buttons for an answer that names a dataset.
function datasetActions(answer) {
  const acc = answer?.dataset?.accession;
  const actions = [];
  if (acc && /^GSE\d+$/.test(acc)) actions.push({ label: `Open ${acc} on GEO`, kind: 'open-url', url: geoUrl(acc) });
  if (acc) actions.push({ label: 'Open visualizer', kind: 'open-site' });
  return actions;
}

function onDownload(name, folder) {
  if (paused || !config.seeDownloads) return;
  const verdict = assess(name, folder);
  if (!verdict) return;
  const actions = [{ label: 'Show in Finder', kind: 'reveal', name }];
  if (verdict.ready) actions.push({ label: 'Open visualizer', kind: 'open-site' });
  say({ say: verdict.note, mood: verdict.ready ? 'happy' : 'curious', actions });
}

function downloadsDir() {
  return path.join(os.homedir(), config.downloadsFolder);
}

function startWatchingDownloads() {
  if (!downloadsWatcher) downloadsWatcher = watchFolder(downloadsDir(), onDownload);
}

// What the site's Ellie popover shows: the switch, and whether macOS lets her
// into the folder (listing it is also what makes macOS ask the first time).
function ellieSettings() {
  const on = Boolean(config.seeDownloads);
  const found = on ? listDownloads(downloadsDir(), { limit: 0 }) : null;
  return {
    seeDownloads: on,
    downloads: found ? { access: found.access, total: found.total ?? null } : null,
  };
}

// The Downloads switch, from the 🐘 menu or the site. Saved in pet-config.json.
function setSeeDownloads(on) {
  config.seeDownloads = Boolean(on);
  try { saveConfigValue(configPath, 'seeDownloads', config.seeDownloads); } catch (err) { console.error('Could not save seeDownloads:', err); }
  if (config.seeDownloads) startWatchingDownloads();
  else { downloadsWatcher?.close(); downloadsWatcher = null; }
  refreshTray();
  bridge?.send({ type: 'settings', settings: ellieSettings() });
  const access = config.seeDownloads ? ellieSettings().downloads?.access : null;
  say({ say: !config.seeDownloads ? pick(VOICE.downloadsOff) : access === 'ok' ? pick(VOICE.downloadsOn) : VOICE.downloadsDenied, mood: access && access !== 'ok' ? 'concerned' : 'curious' });
}

process.on('unhandledRejection', (error) => console.warn('Unhandled:', error));

// The visualizer, with ?ellie so that browser remembers to connect to her
// from now on (src/petBridge.js petWanted). Other people's browsers never try.
function openSite() {
  const url = new URL(config.siteUrl);
  url.searchParams.set('ellie', 'on');
  shell.openExternal(url.toString());
}
