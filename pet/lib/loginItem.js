// Start Ellie when you log in to your Mac.
//
// Two cases, because how the app was started decides what macOS has to launch:
//
//   Packaged (Ellie.app, app.isPackaged): Electron's own
//     app.setLoginItemSettings({ openAtLogin }) registers the app bundle as a
//     login item. It shows up in System Settings > General > Login Items.
//
//   Run from the repository with `npm start` (not packaged): that call would
//     register Electron.app itself, and at login macOS would open Electron's
//     empty default window instead of Ellie. So in this case we write a
//     LaunchAgent instead: a small plist in ~/Library/LaunchAgents that tells
//     launchd to run   <Electron binary> <the pet folder>   when you log in.
//     macOS lists it in Login Items as well, under "Allow in the Background".
//     Removing the file turns it off.
//
// Nothing here starts a second Ellie right now: the plist only takes effect at
// the next login (we never call `launchctl load`).
//
// Everything that touches the disk or Electron is passed in, so the logic is
// tested in Node without either (pet/test/loginItem.test.js).

import path from 'node:path';

export const AGENT_LABEL = 'io.github.afphelps-wq.ellie';

// The marker file (in Electron's userData folder) that says the first-run
// default has been applied. Its absence means "first launch": Ellie then turns
// start-at-login on once, and after that only the menu toggle changes it.
export const FIRST_RUN_MARKER = 'login-item-offered';

// xmlEscape(text) -> text safe inside a plist <string>.
// A path can contain & or < (unusual, but legal on macOS).
export function xmlEscape(text) {
  return String(text)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&apos;');
}

// launchAgentPlist({ label, programArguments, logFile }) -> the plist's XML text.
// RunAtLoad: launchd starts it when the agent is loaded, which for a file in
//   ~/Library/LaunchAgents is at login.
// KeepAlive false: if you quit Ellie from the menu bar, she stays quit until
//   the next login.
// ProcessType Interactive: a UI app, so macOS does not throttle her.
export function launchAgentPlist({ label = AGENT_LABEL, programArguments, logFile }) {
  if (!Array.isArray(programArguments) || programArguments.length === 0) {
    throw new TypeError('programArguments must be a non-empty list');
  }
  const args = programArguments.map((a) => `      <string>${xmlEscape(a)}</string>`).join('\n');
  const log = logFile
    ? `\n    <key>StandardOutPath</key>\n    <string>${xmlEscape(logFile)}</string>\n    <key>StandardErrorPath</key>\n    <string>${xmlEscape(logFile)}</string>`
    : '';
  return `<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
  <dict>
    <key>Label</key>
    <string>${xmlEscape(label)}</string>
    <key>ProgramArguments</key>
    <array>
${args}
    </array>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <false/>
    <key>ProcessType</key>
    <string>Interactive</string>${log}
  </dict>
</plist>
`;
}

// createLoginItem({ app, fs, homeDir, execPath, platform })
// What it is for: one object the menu bar uses to read and flip "Start at login".
// Input:  app      = Electron's app (isPackaged, getAppPath, getPath,
//                    getLoginItemSettings, setLoginItemSettings)
//         fs       = node:fs (or a stand-in in tests)
//         homeDir  = os.homedir()
//         execPath = process.execPath (the Electron binary when not packaged)
//         platform = process.platform
// Output: { isEnabled(), setEnabled(on), applyFirstRunDefault(), refresh(), mode, plistPath }
export function createLoginItem({ app, fs, homeDir, execPath, platform }) {
  const useAgent = platform === 'darwin' && !app.isPackaged;
  const plistPath = path.join(homeDir, 'Library', 'LaunchAgents', `${AGENT_LABEL}.plist`);
  const markerPath = path.join(app.getPath('userData'), FIRST_RUN_MARKER);
  const logFile = path.join(app.getPath('userData'), 'ellie-login.log');

  // What the plist should say for the app as it is running now.
  function wantedPlist() {
    return launchAgentPlist({ programArguments: [execPath, app.getAppPath()], logFile });
  }

  function isEnabled() {
    if (useAgent) return fs.existsSync(plistPath);
    return Boolean(app.getLoginItemSettings().openAtLogin);
  }

  function setEnabled(on) {
    if (useAgent) {
      if (on) {
        fs.mkdirSync(path.dirname(plistPath), { recursive: true });
        fs.writeFileSync(plistPath, wantedPlist());
      } else if (fs.existsSync(plistPath)) {
        fs.unlinkSync(plistPath);
      }
    } else {
      app.setLoginItemSettings({ openAtLogin: Boolean(on) });
    }
    return isEnabled();
  }

  // If the agent is on but points at an old place (the repository was moved,
  // or Electron was reinstalled at another path), rewrite it so the next login
  // still finds Ellie. Returns true if it rewrote the file.
  function refresh() {
    if (!useAgent || !fs.existsSync(plistPath)) return false;
    const wanted = wantedPlist();
    if (fs.readFileSync(plistPath, 'utf8') === wanted) return false;
    fs.writeFileSync(plistPath, wanted);
    return true;
  }

  // First launch only: turn start-at-login on, and remember that we did, so
  // turning it off from the menu is never undone on the next launch.
  // Returns true if it turned it on just now.
  function applyFirstRunDefault() {
    if (fs.existsSync(markerPath)) return false;
    const was = isEnabled();
    if (!was) setEnabled(true);
    fs.mkdirSync(path.dirname(markerPath), { recursive: true });
    fs.writeFileSync(markerPath, new Date().toISOString() + '\n');
    return !was;
  }

  return { isEnabled, setEnabled, refresh, applyFirstRunDefault, mode: useAgent ? 'launch-agent' : 'login-item', plistPath };
}
