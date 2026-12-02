# Elephant Pet

A small elephant that walks along the bottom of your Mac's screen and keeps the
t-SNE visualizer company. It

- **gives hints about the run on screen.** The visualizer connects to it on its
  own when the page opens and sends summary numbers: the dataset, the tab and
  its settings, KL divergence, trustworthiness, neighbor preservation per label,
  and each label's centroid and spread in the picture. When a run finishes, the
  elephant says the one thing most worth noticing. Click it any time for a hint.
- **reads science pages you have open in Chrome.** On PubMed, PMC, bioRxiv,
  Nature, Cell, GEO and the other hosts in `scienceHosts`, it reads the page,
  finds dataset accessions (GSE…, E-MTAB-…, PRJNA…, Zenodo DOIs) and says
  whether the data would make a good picture, with a button to the GEO page.
- **notices new files in Downloads** that the upload box takes (a 10x folder,
  a CSV/TSV table), and says what is missing when only part of a 10x folder has
  arrived, or how to convert an `.h5ad` or unpack a GEO `_RAW.tar`.

Hints come from Claude, on your own Anthropic API key.

## Run it

```bash
cd pet
npm install
npm start
```

Then:

1. Click 🐘 in the menu bar, choose **Set API key…**, and paste your key
   (`sk-ant-…`). It is stored encrypted with your macOS Keychain.
2. Open the visualizer. Chrome asks once whether the site may access other
   apps and services on this device. Click **Allow**: that is the page talking
   to the elephant on `127.0.0.1`.
3. The first time the elephant looks at Chrome, macOS asks whether
   Elephant Pet may control Google Chrome. Click **OK**.
4. To let it read the tab itself (what you see, including pages you are signed
   in to) rather than downloading the page again: in Chrome, **View >
   Developer > Allow JavaScript from Apple Events**. Without it the pet fetches
   the URL, which works for PubMed, GEO and most abstract pages but not
   paywalled full text.
5. macOS may ask once about access to the Downloads folder.

## What it can see, and where things go

| What | How | Where it goes |
| --- | --- | --- |
| Visualizer numbers | the page sends a summary over `ws://127.0.0.1:47213`; only the origins in `allowedOrigins` are accepted | Claude, when a run finishes or you click |
| Chrome's active tab | its URL and title every 4 s, through AppleScript | nowhere, unless the host is in `scienceHosts` |
| A science page's text | read from the tab, or downloaded | Claude, once per page |
| Downloads | file names and sizes only; files are never opened | nowhere; the notes are written by the pet itself |
| Your API key | macOS Keychain (Electron safeStorage) | api.anthropic.com only |

Cells' data, positions and counts never leave the page. Pause watching from the
menu bar at any time.

## Settings

**Open settings file** in the menu bar opens `pet-config.json`
(`~/Library/Application Support/elephant-pet/`). Edit and restart the pet.

| Key | Default | |
| --- | --- | --- |
| `model` | `claude-opus-5-5` | the Claude model |
| `effort` | `low` | hints are short; raise for more thought per hint |
| `dailyCallCap` | 150 | at most this many Claude calls a day |
| `minGapMs` | 20000 | no two automatic calls closer than this (clicks skip it) |
| `scienceHosts` | PubMed, PMC, bioRxiv, Nature, Cell, … | which pages it reads |
| `allowedOrigins` | the GitHub Pages site and localhost:8000/8080 | which pages may connect |
| `downloadsFolder` | `Downloads` | relative to your home folder |
| `walkSpeed` | 38 | pixels per second |
| `port` | 47213 | must match `PET_PORT` in `src/petBridge.js` |

## How it is built

| File | |
| --- | --- |
| `main.js` | Electron main process: the window, the menu bar item, and what the pet reacts to |
| `renderer/` | the elephant (an SVG drawing), its walk, and the speech bubble |
| `lib/bridge.js` | the WebSocket server the page connects to |
| `lib/chrome.js` | the active tab and its text, through AppleScript |
| `lib/downloads.js`, `lib/files.js` | watching Downloads; what the upload box would take |
| `lib/page.js` | science hosts, HTML to text, accessions |
| `lib/prompts.js`, `lib/claude.js` | what Claude is asked, and the call itself |
| `lib/budget.js`, `lib/config.js`, `lib/keystore.js` | call budget, settings, API key |
| `../src/petBridge.js` | the page's side: the snapshot and the connection |

`npm test` runs the tests in `test/`. The ones without Electron or npm packages
also run with the visualizer's own `npm test` at the repository root.
