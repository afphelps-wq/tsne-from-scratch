// Start-at-login (lib/loginItem.js), with a stand-in for Electron's app and
// an in-memory file system, so it runs in Node on any machine.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';

import { createLoginItem, launchAgentPlist, xmlEscape, AGENT_LABEL, FIRST_RUN_MARKER } from '../lib/loginItem.js';

function memoryFs() {
  const files = new Map();
  return {
    files,
    existsSync: (p) => files.has(p),
    readFileSync: (p) => { if (!files.has(p)) throw new Error(`ENOENT ${p}`); return files.get(p); },
    writeFileSync: (p, text) => { files.set(p, String(text)); },
    unlinkSync: (p) => { files.delete(p); },
    mkdirSync: () => {},
  };
}

function fakeApp({ isPackaged = false, appPath = '/Users/me/repo/pet' } = {}) {
  let openAtLogin = false;
  return {
    isPackaged,
    getAppPath: () => appPath,
    getPath: (name) => { assert.equal(name, 'userData'); return '/Users/me/Library/Application Support/Ellie'; },
    getLoginItemSettings: () => ({ openAtLogin }),
    setLoginItemSettings: ({ openAtLogin: on }) => { openAtLogin = on; },
  };
}

const HOME = '/Users/me';
const EXEC = '/Users/me/repo/pet/node_modules/electron/dist/Electron.app/Contents/MacOS/Electron';
const PLIST = path.join(HOME, 'Library', 'LaunchAgents', `${AGENT_LABEL}.plist`);

test('xmlEscape escapes the five XML specials', () => {
  assert.equal(xmlEscape(`a&b<c>d"e'f`), 'a&amp;b&lt;c&gt;d&quot;e&apos;f');
});

test('the plist runs Electron with the pet folder at load, and does not keep her alive', () => {
  const xml = launchAgentPlist({ programArguments: [EXEC, '/Users/me/R&D/pet'], logFile: '/tmp/ellie.log' });
  assert.match(xml, /^<\?xml version="1.0"/);
  assert.match(xml, new RegExp(`<string>${AGENT_LABEL.replace(/\./g, '\\.')}</string>`));
  assert.ok(xml.includes(`<string>${EXEC}</string>`));
  assert.ok(xml.includes('<string>/Users/me/R&amp;D/pet</string>'), 'paths are escaped');
  assert.match(xml, /<key>RunAtLoad<\/key>\s*<true\/>/);
  assert.match(xml, /<key>KeepAlive<\/key>\s*<false\/>/);
  assert.match(xml, /<key>StandardErrorPath<\/key>/);
  assert.throws(() => launchAgentPlist({ programArguments: [] }), TypeError);
});

test('run from the repository on a Mac: on writes the LaunchAgent, off removes it', () => {
  const fs = memoryFs();
  const item = createLoginItem({ app: fakeApp(), fs, homeDir: HOME, execPath: EXEC, platform: 'darwin' });
  assert.equal(item.mode, 'launch-agent');
  assert.equal(item.isEnabled(), false);
  assert.equal(item.setEnabled(true), true);
  assert.ok(fs.readFileSync(PLIST).includes(`<string>${EXEC}</string>`));
  assert.ok(fs.readFileSync(PLIST).includes('<string>/Users/me/repo/pet</string>'));
  assert.equal(item.setEnabled(false), false);
  assert.equal(fs.existsSync(PLIST), false);
  assert.equal(item.setEnabled(false), false, 'turning off twice is fine');
});

test('packaged: uses Electron login item settings and writes no plist', () => {
  const fs = memoryFs();
  const app = fakeApp({ isPackaged: true });
  const item = createLoginItem({ app, fs, homeDir: HOME, execPath: '/Applications/Ellie.app/Contents/MacOS/Ellie', platform: 'darwin' });
  assert.equal(item.mode, 'login-item');
  assert.equal(item.setEnabled(true), true);
  assert.equal(app.getLoginItemSettings().openAtLogin, true);
  assert.equal(fs.existsSync(PLIST), false);
  assert.equal(item.setEnabled(false), false);
});

test('first launch turns it on once; after the user turns it off, later launches leave it off', () => {
  const fs = memoryFs();
  const make = () => createLoginItem({ app: fakeApp(), fs, homeDir: HOME, execPath: EXEC, platform: 'darwin' });
  assert.equal(make().applyFirstRunDefault(), true);
  assert.equal(make().isEnabled(), true);
  assert.ok(fs.existsSync(path.join('/Users/me/Library/Application Support/Ellie', FIRST_RUN_MARKER)));
  make().setEnabled(false);
  assert.equal(make().applyFirstRunDefault(), false);
  assert.equal(make().isEnabled(), false);
});

test('refresh rewrites an agent that points at an old folder, and leaves a current one alone', () => {
  const fs = memoryFs();
  const old = createLoginItem({ app: fakeApp({ appPath: '/Users/me/old/pet' }), fs, homeDir: HOME, execPath: EXEC, platform: 'darwin' });
  old.setEnabled(true);
  const now = createLoginItem({ app: fakeApp(), fs, homeDir: HOME, execPath: EXEC, platform: 'darwin' });
  assert.equal(now.refresh(), true);
  assert.ok(fs.readFileSync(PLIST).includes('<string>/Users/me/repo/pet</string>'));
  assert.equal(now.refresh(), false);
  now.setEnabled(false);
  assert.equal(now.refresh(), false, 'nothing to refresh when off');
});
