// Everything the pet can be told to do differently, with its defaults.
//
// The file the user edits is pet-config.json in Electron's userData folder
// (~/Library/Application Support/Ellie/pet-config.json on macOS).
// Anything left out of it keeps the default below; loadConfig() merges the two.

import fs from 'node:fs';

export const DEFAULTS = {
  // The local port the visualizer connects to. src/petBridge.js in the site
  // uses the same number; change both or neither.
  port: 47213,

  // Pages whose WebSocket connection is accepted (the Origin header). Any
  // other page on the internet could also try ws://127.0.0.1, so this list
  // is what keeps a random site from talking to the pet.
  allowedOrigins: [
    'https://afphelps-wq.github.io',
    'http://localhost:8000',
    'http://127.0.0.1:8000',
    'http://localhost:8080',
    'http://127.0.0.1:8080',
  ],

  // Where the visualizer lives, for the "Open visualizer" button.
  siteUrl: 'https://afphelps-wq.github.io/tsne-from-scratch/',

  // Which Chrome pages the pet reads and comments on. A page counts when its
  // host is one of these or ends in "." + one of these. Pages on any other
  // host are not read and nothing about them is sent anywhere.
  scienceHosts: [
    'pubmed.ncbi.nlm.nih.gov', 'ncbi.nlm.nih.gov', 'pmc.ncbi.nlm.nih.gov',
    'europepmc.org', 'biorxiv.org', 'medrxiv.org', 'arxiv.org',
    'nature.com', 'cell.com', 'science.org', 'sciencedirect.com',
    'springer.com', 'wiley.com', 'plos.org', 'elifesciences.org',
    'frontiersin.org', 'pnas.org', 'nejm.org', 'thelancet.com',
    'jci.org', 'aacrjournals.org', 'academic.oup.com', 'embopress.org',
    'genome.cshlp.org', 'cellxgene.cziscience.com', 'singlecell.broadinstitute.org',
    'humancellatlas.org', 'ebi.ac.uk', 'zenodo.org', 'figshare.com',
    '10xgenomics.com', 'doi.org',
  ],

  // How often the active Chrome tab is checked, in milliseconds.
  chromePollMs: 4000,

  // The folder watched for new files, relative to the home folder.
  downloadsFolder: 'Downloads',
  // Whether Ellie looks at that folder at all: new-file notes, and the list of
  // recent files she is given when you chat. Names and sizes only, never the
  // files' contents. The Ellie popover on the site and the 🐘 menu flip it.
  seeDownloads: true,

  // Claude. Hints are short, so effort stays low.
  model: 'claude-opus-5-5',
  effort: 'low',
  // At most this many Claude calls a day, and no two closer than this.
  dailyCallCap: 150,
  minGapMs: 20000,

  // How fast the elephant walks, in pixels per second.
  walkSpeed: 38,
};

export function loadConfig(file) {
  let mine = {};
  try {
    mine = JSON.parse(fs.readFileSync(file, 'utf8'));
  } catch (error) {
    if (error.code !== 'ENOENT') console.warn(`pet-config.json is not valid JSON, using defaults: ${error.message}`);
  }
  return mergeConfig(DEFAULTS, mine);
}

// Defaults, overridden key by key by the user's values. Keys the pet does not
// know are dropped, and a value of the wrong type keeps the default.
export function mergeConfig(defaults, mine) {
  const out = { ...defaults };
  if (!mine || typeof mine !== 'object') return out;
  for (const [key, value] of Object.entries(mine)) {
    if (!(key in defaults)) continue;
    const want = defaults[key];
    if (Array.isArray(want) ? Array.isArray(value) : typeof value === typeof want) out[key] = value;
  }
  return out;
}

// saveConfigValue(file, key, value): change one key in pet-config.json,
// keeping everything else she wrote there. For the switches the menu and the
// site can flip, so the choice survives a restart.
export function saveConfigValue(file, key, value) {
  let mine = {};
  try { mine = JSON.parse(fs.readFileSync(file, 'utf8')); } catch { /* missing or broken: start fresh */ }
  if (!mine || typeof mine !== 'object' || Array.isArray(mine)) mine = {};
  mine[key] = value;
  fs.writeFileSync(file, JSON.stringify(mine, null, 2) + '\n');
}

// Write the defaults out once, so there is a file to edit.
export function writeDefaultConfig(file) {
  if (fs.existsSync(file)) return;
  fs.writeFileSync(file, JSON.stringify(DEFAULTS, null, 2) + '\n');
}
