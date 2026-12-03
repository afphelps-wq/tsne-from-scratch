# Ellie

Ellie is a small gray elephant who walks along the bottom of your Mac's screen
and keeps the t-SNE visualizer company. She

- **gives hints about the run on screen.** The visualizer connects to her on
  its own when the page opens (in a browser she has opened it in once) and
  sends summary numbers: the dataset, the tab and
  its settings, KL divergence, trustworthiness, neighbor preservation per label,
  and each label's centroid and spread in the picture. When a run finishes,
  she says the one thing most worth noticing.
- **talks.** Click her and type. She answers with your current run and Chrome
  tab in mind. Press Enter on an empty box, or click **hint**, for a hint.
  Tell her "go away" (or "leave me alone", "shoo", "bye") and she walks off the
  screen; **Ellie: come back** in the menu bar brings her back.
- **reads science pages you have open in Chrome.** On PubMed, PMC, bioRxiv,
  Nature, Cell, GEO and the other hosts in `scienceHosts`, it reads the page,
  finds dataset accessions (GSE…, E-MTAB-…, PRJNA…, Zenodo DOIs) and says
  whether the data would make a good picture, with a button to the GEO page.
- **notices new files in Downloads** that the upload box takes (a 10x folder,
  a CSV/TSV table), and says what is missing when only part of a 10x folder has
  arrived, or how to convert an `.h5ad` or unpack a GEO `_RAW.tar`.

Hints and chat come from Claude, on your own Anthropic API key. Her voice is
silly but chill; the canned lines are in `lib/voice.js` and her personality is
the end of `SYSTEM` in `lib/prompts.js`.

## What she does when nobody is talking to her

| Pose | When |
| --- | --- |
| walk | most of the time |
| stand, sit | short rests every so often, and while you talk to her (sits while thinking) |
| trumpet | for a moment when she has something good to say |
| peek | after a quiet minute she may wander to a screen edge and doze, peeking round it |
| sleep | after five quiet minutes she curls up; hover or click to wake her |

All six are original SVG drawings in `renderer/index.html`. She peeks round the
edges of the screen, not round other apps' windows: an Electron app cannot see
where other windows are without the Accessibility permission.

## Run it

```bash
cd pet
npm install
npm start
```

Then:

1. Click 🐘 in the menu bar, choose **Set API key…**, and paste your key
   (`sk-ant-…`). It is stored encrypted with your macOS Keychain.
2. Open the visualizer from Ellie: 🐘 > **Open visualizer**. That opens it
   with `?ellie`, which the browser remembers, so from then on the page
   connects to her whenever you open it. Browsers that never met Ellie don't
   try at all (no prompt, nothing in the console); `?ellie=off` forgets.
   Chrome asks once whether the site may access other apps and services on
   this device. Click **Allow**: that is the page talking to the elephant on
   `127.0.0.1`.
3. The first time the elephant looks at Chrome, macOS asks whether
   Ellie may control Google Chrome. Click **OK**.
4. To let it read the tab itself (what you see, including pages you are signed
   in to) rather than downloading the page again: in Chrome, **View >
   Developer > Allow JavaScript from Apple Events**. Without it the pet fetches
   the URL, which works for PubMed, GEO and most abstract pages but not
   paywalled full text.
5. macOS may ask once about access to the Downloads folder.

## Start at login

Ellie starts by herself when you log in. The first `npm start` turns this on
once; after that only 🐘 > **Start at login** (a checkbox) changes it, so
turning it off stays off. It takes effect at your next login, not right away.

- Run from the repository (`npm start`): Ellie writes a LaunchAgent,
  `~/Library/LaunchAgents/io.github.afphelps-wq.ellie.plist`, that runs this
  folder's Electron with this folder. macOS lists it in System Settings >
  General > Login Items under "Allow in the Background". If you move the repo,
  the next `npm start` rewrites the path. Output goes to
  `~/Library/Application Support/Ellie/ellie-login.log`.
- Packaged as an app: it uses Electron's own login item instead
  (`app.setLoginItemSettings`), listed under "Open at Login".

To turn it off: untick the menu item, or delete the plist. Only one Ellie runs
at a time; starting a second one just brings the first back.

## Moving her

Drag Ellie anywhere: along the bottom, or up the screen. When you let go she
stays there (standing, sitting, dozing) instead of walking off, and she's
still there after a restart. A plain click still opens the chat.
🐘 > **Ellie: walk around again** puts her back on the bottom of the screen.
Where she is lives in `ellie-place.json` next to `pet-config.json`.

A reply longer than her bubble scrolls inside it; a fade at the bottom means
there's more.

## The Ellie button on the site

The visualizer's top bar has a **🐘 Ellie** button.

- Ellie already running and connected: she walks back in (if you sent her
  away) or says hi.
- Ellie installed but not running: the button opens `ellie://wake`. Chrome
  asks once, "Open Ellie Launcher?" (tick "Always allow"), and she starts.
  The page connects to her as soon as she is up.
- Not installed: after 15 s the button says so and links here. That browser
  is not left trying to reach her.
- While she's connected, the popover also has **Let Ellie see Downloads**.
  On, she notices new downloads and, when you chat, gets the folder's newest
  40 names with sizes and ages (never the files' contents). The line under
  the switch says how many items she can see, or, if macOS hasn't let her in,
  where to allow it: System Settings > Privacy & Security > Files and
  Folders > Electron > Downloads (run from the repo she shows up as
  "Electron"). The choice is saved in `pet-config.json`.

How `ellie://` works when you run from the repository: on start, Ellie builds
`~/Applications/Ellie Launcher.app`, a tiny AppleScript app that runs this
folder's Electron with this folder, and registers it for `ellie://`. If Ellie
is already running, the second copy quits and the first one comes forward.
The launcher is rebuilt only if it's missing or the repo moved. Delete it to
remove the link; the next `npm start` makes it again.

## What it can see, and where things go

| What | How | Where it goes |
| --- | --- | --- |
| Visualizer numbers | the page sends a summary over `ws://127.0.0.1:47213`; only the origins in `allowedOrigins` are accepted | Claude, when a run finishes, or when you ask for a hint or chat |
| What you type to her | the chat box; the last 6 turns are kept in memory, never on disk | Claude |
| Chrome's active tab | its URL and title every 4 s, through AppleScript | nowhere, unless the host is in `scienceHosts` |
| A science page's text | read from the tab, or downloaded | Claude, once per page |
| Downloads (while **See Downloads** is on) | file names, sizes and ages only; files are never opened | Claude, the newest 40 names, only when you chat with her; new-file notes are written by the pet itself |
| Your API key | macOS Keychain (Electron safeStorage) | api.anthropic.com only |

Cells' data, positions and counts never leave the page. Pause watching from the
menu bar at any time.

## Settings

**Open settings file** in the menu bar opens `pet-config.json`
(`~/Library/Application Support/Ellie/`). Edit and restart the pet.

| Key | Default | |
| --- | --- | --- |
| `model` | `claude-opus-5-5` | the Claude model |
| `effort` | `low` | hints are short; raise for more thought per hint |
| `dailyCallCap` | 150 | at most this many Claude calls a day |
| `minGapMs` | 20000 | no two automatic calls closer than this (clicks skip it) |
| `scienceHosts` | PubMed, PMC, bioRxiv, Nature, Cell, … | which pages it reads |
| `allowedOrigins` | the GitHub Pages site and localhost:8000/8080 | which pages may connect |
| `downloadsFolder` | `Downloads` | relative to your home folder |
| `seeDownloads` | `true` | whether she looks at that folder; the site's Ellie popover and 🐘 > **See Downloads** flip it |
| `walkSpeed` | 38 | pixels per second |
| `port` | 47213 | must match `PET_PORT` in `src/petBridge.js` |

## How it is built

| File | |
| --- | --- |
| `main.js` | Electron main process: the window, the menu bar item, and what the pet reacts to |
| `renderer/` | Ellie's six poses (SVG), when she uses each, the speech bubble and the chat box |
| `lib/bridge.js` | the WebSocket server the page connects to |
| `lib/chrome.js` | the active tab and its text, through AppleScript |
| `lib/downloads.js`, `lib/files.js` | watching Downloads; what the upload box would take |
| `lib/page.js` | science hosts, HTML to text, accessions |
| `lib/prompts.js`, `lib/claude.js` | what Claude is asked (her personality included), and the call itself |
| `lib/voice.js` | everything she says that Claude does not write, and the "go away" check |
| `lib/budget.js`, `lib/config.js`, `lib/keystore.js` | call budget, settings, API key |
| `../src/petBridge.js` | the page's side: the snapshot and the connection |

`npm test` runs the tests in `test/`. The ones without Electron or npm packages
also run with the visualizer's own `npm test` at the repository root.
