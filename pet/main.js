// Elephant Pet: the Electron main process.
//
// What runs here
//   - The pet window: transparent, always on top, the full width of the
//     screen and 320 px tall at the bottom. Clicks go through it to the apps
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

import { loadConfig, writeDefaultConfig } from './lib/config.js';
import { startBridge } from './lib/bridge.js';
import { activeTab, readPage } from './lib/chrome.js';
import { watchFolder } from './lib/downloads.js';
import { assess } from './lib/files.js';
import { isScienceUrl, isSiteUrl, findAccessions, geoUrl } from './lib/page.js';
import { askPrompt, pagePrompt, runPrompt } from './lib/prompts.js';
import { createBudget } from './lib/budget.js';
import { createClaude } from './lib/claude.js';
import { createKeystore } from './lib/keystore.js';

const here = path.dirname(fileURLToPath(import.meta.url));
const WINDOW_HEIGHT = 320;   // room for the elephant and a bubble with two rows of buttons

let config;
let petWindow = null;
let keyWindow = null;
let tray = null;
let paused = false;
let claude = null;
let keystore;
let budget;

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

app.whenReady().then(() => {
  if (process.platform === 'darwin') app.dock.hide();     // a pet, not an app with a Dock icon
  const userData = app.getPath('userData');
  const configFile = path.join(userData, 'pet-config.json');
  writeDefaultConfig(configFile);
  config = loadConfig(configFile);
  keystore = createKeystore(path.join(userData, 'anthropic-key.bin'));
  budget = createBudget({ dailyCap: config.dailyCallCap, minGapMs: config.minGapMs });
  connectClaude();

  createPetWindow();
  createTray(configFile);
  startBridge({
    port: config.port,
    allowedOrigins: config.allowedOrigins,
    onConnect: () => {
      state.siteConnected = true;
      say({ say: 'I can see the visualizer now. Click me any time for a hint.', mood: 'happy' });
      refreshTray();
    },
    onDisconnect: () => { state.siteConnected = false; refreshTray(); },
    onStats,
  });
  setInterval(pollChrome, config.chromePollMs);
  watchFolder(path.join(os.homedir(), config.downloadsFolder), onDownload);

  if (!claude) setTimeout(() => say({ say: 'I need a Claude API key to give hints. Click the elephant in the menu bar, then "Set API key".', mood: 'curious' }), 1500);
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
    y: workArea.y + workArea.height - WINDOW_HEIGHT,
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
  petWindow.webContents.once('did-finish-load', () => petWindow.webContents.send('pet:config', { walkSpeed: config.walkSpeed }));

  // Keep it at the bottom when the Dock or the display changes.
  screen.on('display-metrics-changed', () => {
    const area = screen.getPrimaryDisplay().workArea;
    petWindow.setBounds({ x: area.x, y: area.y + area.height - WINDOW_HEIGHT, width: area.width, height: WINDOW_HEIGHT });
  });
}

function openKeyWindow() {
  if (keyWindow) { keyWindow.focus(); return; }
  keyWindow = new BrowserWindow({
    width: 420, height: 230, resizable: false, title: 'Elephant Pet: API key',
    webPreferences: { preload: path.join(here, 'preload.cjs'), sandbox: true, contextIsolation: true },
  });
  keyWindow.loadFile(path.join(here, 'renderer', 'key.html'));
  keyWindow.on('closed', () => { keyWindow = null; });
}

function createTray(configFile) {
  tray = new Tray(nativeImage.createEmpty());
  tray.setTitle('🐘');
  tray.setToolTip('Elephant Pet');
  tray.configFile = configFile;
  refreshTray();
}

function refreshTray() {
  if (!tray) return;
  tray.setContextMenu(Menu.buildFromTemplate([
    { label: state.siteConnected ? 'Visualizer: connected' : 'Visualizer: not open', enabled: false },
    { label: claude ? `Claude: ${budget.used()} of ${config.dailyCallCap} calls today` : 'Claude: no API key', enabled: false },
    { type: 'separator' },
    { label: 'Give me a hint', click: () => askNow() },
    { label: 'Open visualizer', click: () => shell.openExternal(config.siteUrl) },
    { label: paused ? 'Resume watching' : 'Pause watching', click: () => { paused = !paused; refreshTray(); say({ say: paused ? 'Paused. I will not look at Chrome or Downloads.' : 'Watching again.', mood: 'curious' }); } },
    { type: 'separator' },
    { label: 'Set API key…', click: openKeyWindow },
    { label: 'Open settings file', click: () => shell.openPath(tray.configFile) },
    { label: 'Show or hide the elephant', click: () => (petWindow.isVisible() ? petWindow.hide() : petWindow.showInactive()) },
    { type: 'separator' },
    { label: 'Quit', role: 'quit' },
  ]));
}


/**********************************************
 *            Talking to the renderer         *
 **********************************************/

// Show a bubble. `answer` is { say, mood, actions? }.
function say(answer) {
  if (!petWindow || !answer?.say) return;
  petWindow.webContents.send('pet:say', { text: answer.say, mood: answer.mood ?? 'happy', actions: answer.actions ?? [] });
}

ipcMain.on('pet:hover', (_event, over) => {
  petWindow?.setIgnoreMouseEvents(!over, { forward: true });
});

ipcMain.on('pet:clicked', () => askNow());

// A bubble button. Only these kinds exist; the URL of 'open-url' must be
// one the pet put there itself (a GEO page or the site).
ipcMain.on('pet:action', (_event, action) => {
  if (!action || typeof action !== 'object') return;
  if (action.kind === 'open-site') shell.openExternal(config.siteUrl);
  if (action.kind === 'open-url' && typeof action.url === 'string' && /^https:\/\/(www\.ncbi\.nlm\.nih\.gov\/geo\/|afphelps-wq\.github\.io\/)/.test(action.url)) shell.openExternal(action.url);
  if (action.kind === 'reveal' && typeof action.name === 'string' && !action.name.includes('/')) {
    shell.showItemInFolder(path.join(os.homedir(), config.downloadsFolder, action.name));
  }
});

ipcMain.handle('key:set', (_event, key) => {
  if (typeof key !== 'string' || !/^sk-ant-[A-Za-z0-9_-]{20,}$/.test(key.trim())) {
    return { ok: false, message: 'That does not look like an Anthropic API key (it starts with sk-ant-).' };
  }
  try {
    keystore.set(key);
  } catch (error) {
    return { ok: false, message: error.message };
  }
  connectClaude();
  refreshTray();
  say({ say: 'Got the key. Click me for a hint whenever you like.', mood: 'happy' });
  setTimeout(() => keyWindow?.close(), 600);
  return { ok: true };
});

ipcMain.handle('key:clear', () => { keystore.clear(); connectClaude(); refreshTray(); return { ok: true }; });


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
      if (!first || ds.source !== 'builtin') say({ say: `New data: ${ds.name}, ${ds.n.toLocaleString('en-US')} cells. I'll watch the runs.`, mood: 'curious' });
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
  if (!claude) { openKeyWindow(); return; }
  petWindow?.webContents.send('pet:thinking');
  const page = state.tab && isScienceUrl(state.tab.url, config.scienceHosts) ? state.tab : null;
  const answer = await claude.ask(askPrompt(state.stats, page), { urgent: true });
  refreshTray();
  if (answer) say({ ...answer, say: answer.worth_saying ? answer.say : 'Nothing worth pointing out right now.', actions: datasetActions(answer) });
  else say({ say: budget.used() >= config.dailyCallCap ? 'I have used up today\'s Claude calls.' : 'I could not reach Claude just now.', mood: 'concerned' });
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
  if (paused) return;
  const verdict = assess(name, folder);
  if (!verdict) return;
  const actions = [{ label: 'Show in Finder', kind: 'reveal', name }];
  if (verdict.ready) actions.push({ label: 'Open visualizer', kind: 'open-site' });
  say({ say: verdict.note, mood: verdict.ready ? 'happy' : 'curious', actions });
}

process.on('unhandledRejection', (error) => console.warn('Unhandled:', error));
