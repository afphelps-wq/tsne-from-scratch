// The ellie:// launcher (lib/urlLauncher.js), with stand-ins for Electron's
// app, the file system and the macOS commands, so it runs in Node anywhere.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';

import { appleScriptString, launcherScript, launcherCommands, createUrlLauncher, URL_SCHEME, STAMP_FILE } from '../lib/urlLauncher.js';

const EXEC = '/Users/me/repo/pet/node_modules/electron/dist/Electron.app/Contents/MacOS/Electron';
const USER_DATA = '/Users/me/Library/Application Support/Ellie';

function memoryFs() {
  const files = new Map();
  return {
    files,
    existsSync: (p) => files.has(p),
    readFileSync: (p) => { if (!files.has(p)) throw new Error(`ENOENT ${p}`); return files.get(p); },
    writeFileSync: (p, text) => { files.set(p, String(text)); },
    mkdirSync: () => {},
    rmSync: (p) => { files.delete(p); },
  };
}

function fakeApp({ isPackaged = false, appPath = '/Users/me/repo/pet' } = {}) {
  return { isPackaged, getAppPath: () => appPath, getPath: () => USER_DATA };
}

test('appleScriptString quotes and escapes', () => {
  assert.equal(appleScriptString('a "b" \\c'), '"a \\"b\\" \\\\c"');
});

test('the applet starts Electron with the pet folder, for a link and for a double-click', () => {
  const src = launcherScript({ execPath: EXEC, appPath: '/Users/me/my "pet"' });
  assert.match(src, /on open location theURL\n\twakeEllie\(\)/);
  assert.match(src, /on run\n\twakeEllie\(\)/);
  assert.ok(src.includes(`set electronPath to "${EXEC}"`));
  assert.ok(src.includes('set petFolder to "/Users/me/my \\"pet\\""'));
  assert.match(src, /quoted form of electronPath & " " & quoted form of petFolder & " >\/dev\/null 2>&1 &"/);
});

test('build commands: compile, claim ellie://, re-sign, register, in that order', () => {
  const cmds = launcherCommands({ launcherPath: '/Users/me/Applications/Ellie Launcher.app', scriptPath: '/tmp/s.applescript' });
  const names = cmds.map(([file]) => path.basename(file));
  assert.deepEqual([names[0], names.at(-2), names.at(-1)], ['osacompile', 'codesign', 'lsregister']);
  const plistEdits = cmds.filter(([file]) => file.endsWith('PlistBuddy')).map(([, args]) => args[1]);
  assert.ok(plistEdits.includes(`Add :CFBundleURLTypes:0:CFBundleURLSchemes:0 string ${URL_SCHEME}`));
  assert.ok(plistEdits.includes('Add :LSUIElement bool true'));
  for (const [, args] of cmds.filter(([file]) => file.endsWith('PlistBuddy'))) {
    assert.equal(args[2], '/Users/me/Applications/Ellie Launcher.app/Contents/Info.plist');
  }
});

test('ensure builds once, then leaves a current launcher alone, and rebuilds when the repo moves', async () => {
  const fs = memoryFs();
  const ran = [];
  const run = async (file, args) => {
    ran.push(path.basename(file));
    if (path.basename(file) === 'osacompile') fs.files.set(args[1], 'app');   // the bundle now exists
  };
  const make = (appPath) => createUrlLauncher({ app: fakeApp({ appPath }), fs, homeDir: '/Users/me', execPath: EXEC, platform: 'darwin', run });

  const first = make('/Users/me/repo/pet');
  assert.equal(first.launcherPath, '/Users/me/Applications/Ellie Launcher.app');
  assert.equal(await first.ensure(), 'built');
  assert.equal(ran[0], 'osacompile');
  assert.ok(fs.readFileSync(path.join(USER_DATA, STAMP_FILE)).includes('/Users/me/repo/pet'));

  ran.length = 0;
  assert.equal(await make('/Users/me/repo/pet').ensure(), 'current');
  assert.deepEqual(ran, []);

  assert.equal(await make('/Users/me/moved/pet').ensure(), 'built');
  assert.ok(fs.readFileSync(path.join(USER_DATA, 'ellie-launcher.applescript')).includes('/Users/me/moved/pet'));
});

test('ensure does nothing when packaged or not on a Mac, and a failed command leaves no stamp', async () => {
  const fs = memoryFs();
  const run = async () => { throw new Error('osacompile: nope'); };
  assert.equal(await createUrlLauncher({ app: fakeApp({ isPackaged: true }), fs, homeDir: '/Users/me', execPath: EXEC, platform: 'darwin', run }).ensure(), 'skipped');
  assert.equal(await createUrlLauncher({ app: fakeApp(), fs, homeDir: '/home/me', execPath: EXEC, platform: 'linux', run }).ensure(), 'skipped');
  await assert.rejects(createUrlLauncher({ app: fakeApp(), fs, homeDir: '/Users/me', execPath: EXEC, platform: 'darwin', run }).ensure(), /nope/);
  assert.equal(fs.existsSync(path.join(USER_DATA, STAMP_FILE)), false, 'so the next start tries again');
});
