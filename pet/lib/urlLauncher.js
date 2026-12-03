// The ellie:// link: lets the visualizer's Wake Ellie button start her.
//
// A web page cannot start an app, but it can open a link whose scheme an app
// has claimed; Chrome then asks once "Open Ellie Launcher?" and macOS starts
// that app. Which app answers ellie:// is read from an app bundle's
// Info.plist (CFBundleURLTypes).
//
// Run from the repository (`npm start`), Ellie has no app bundle of her own:
// the running app is Electron.app, and claiming ellie:// for it would start an
// empty Electron. So Ellie builds a tiny one, ~/Applications/Ellie Launcher.app:
//
//   osacompile     an AppleScript applet whose only job is to run
//                  <Electron binary> <this pet folder>, in the background
//   PlistBuddy     add CFBundleURLTypes (ellie), a bundle id, and LSUIElement
//                  (no Dock icon)
//   codesign -s -  sign it again ad hoc, since editing Info.plist breaks the
//                  signature osacompile made (Apple silicon refuses to run
//                  an app whose signature is broken)
//   lsregister -f  tell Launch Services about it now, not at the next login
//
// If Ellie is already running, the launcher's copy hits the single-instance
// lock in main.js and quits, and the running Ellie gets 'second-instance' and
// walks back in. So the launcher never needs to know whether she is running.
//
// Packaged (Ellie.app) there is a real bundle: app.setAsDefaultProtocolClient
// and the 'open-url' event in main.js cover it.
//
// The launcher is rebuilt only when it is missing or points at another
// Electron or pet folder (the repository moved), so this costs nothing on a
// normal start. All the commands are plain macOS tools, no Xcode needed.

import path from 'node:path';

export const URL_SCHEME = 'ellie';
export const LAUNCHER_NAME = 'Ellie Launcher';
export const LAUNCHER_ID = 'io.github.afphelps-wq.ellie-launcher';
export const STAMP_FILE = 'url-launcher.json';

const PLIST_BUDDY = '/usr/libexec/PlistBuddy';
const LSREGISTER = '/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister';

// appleScriptString(text) -> an AppleScript string literal, quotes included.
export function appleScriptString(text) {
  return `"${String(text).replace(/\\/g, '\\\\').replace(/"/g, '\\"')}"`;
}

// launcherScript({ execPath, appPath }) -> the applet's AppleScript source.
// `on open location` runs for ellie://...; `on run` for a double-click.
// nohup ... & returns at once, so the applet quits and Electron keeps going.
export function launcherScript({ execPath, appPath }) {
  return [
    'on run',
    '\twakeEllie()',
    'end run',
    '',
    'on open location theURL',
    '\twakeEllie()',
    'end open location',
    '',
    'on wakeEllie()',
    `\tset electronPath to ${appleScriptString(execPath)}`,
    `\tset petFolder to ${appleScriptString(appPath)}`,
    '\tdo shell script "nohup " & quoted form of electronPath & " " & quoted form of petFolder & " >/dev/null 2>&1 &"',
    'end wakeEllie',
    '',
  ].join('\n');
}

// launcherCommands({ launcherPath, scriptPath }) -> [[file, args], ...]
// The commands that build and register the launcher, in order.
export function launcherCommands({ launcherPath, scriptPath }) {
  const plist = path.join(launcherPath, 'Contents', 'Info.plist');
  const buddy = (cmd) => [PLIST_BUDDY, ['-c', cmd, plist]];
  return [
    ['/usr/bin/osacompile', ['-o', launcherPath, scriptPath]],
    buddy(`Set :CFBundleIdentifier ${LAUNCHER_ID}`),
    buddy('Add :LSUIElement bool true'),
    buddy('Add :CFBundleURLTypes array'),
    buddy('Add :CFBundleURLTypes:0 dict'),
    buddy('Add :CFBundleURLTypes:0:CFBundleURLName string Ellie'),
    buddy('Add :CFBundleURLTypes:0:CFBundleURLSchemes array'),
    buddy(`Add :CFBundleURLTypes:0:CFBundleURLSchemes:0 string ${URL_SCHEME}`),
    ['/usr/bin/codesign', ['--force', '--sign', '-', launcherPath]],
    [LSREGISTER, ['-f', launcherPath]],
  ];
}

// createUrlLauncher({ app, fs, homeDir, execPath, platform, run })
// Input:  run(file, args) -> Promise; runs one command (execFile in main.js)
// Output: { ensure() -> Promise<'built' | 'current' | 'skipped'>, launcherPath }
export function createUrlLauncher({ app, fs, homeDir, execPath, platform, run }) {
  const launcherPath = path.join(homeDir, 'Applications', `${LAUNCHER_NAME}.app`);
  const userData = app.getPath('userData');
  const stampPath = path.join(userData, STAMP_FILE);
  const wanted = { execPath, appPath: app.getAppPath(), version: 1 };

  function current() {
    if (!fs.existsSync(launcherPath) || !fs.existsSync(stampPath)) return false;
    try {
      const stamp = JSON.parse(fs.readFileSync(stampPath, 'utf8'));
      return stamp.execPath === wanted.execPath && stamp.appPath === wanted.appPath && stamp.version === wanted.version;
    } catch {
      return false;
    }
  }

  async function ensure() {
    if (platform !== 'darwin' || app.isPackaged) return 'skipped';
    if (current()) return 'current';
    fs.mkdirSync(path.dirname(launcherPath), { recursive: true });
    fs.mkdirSync(userData, { recursive: true });
    if (fs.existsSync(launcherPath)) fs.rmSync(launcherPath, { recursive: true, force: true });
    const scriptPath = path.join(userData, 'ellie-launcher.applescript');
    fs.writeFileSync(scriptPath, launcherScript(wanted));
    for (const [file, args] of launcherCommands({ launcherPath, scriptPath })) await run(file, args);
    fs.writeFileSync(stampPath, JSON.stringify(wanted, null, 2) + '\n');
    return 'built';
  }

  return { ensure, launcherPath };
}
