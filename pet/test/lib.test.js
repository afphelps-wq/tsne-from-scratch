// The pet's pure helpers. No Electron, no network, no npm packages, so these
// also run with the visualizer's own `npm test` at the repository root.

import { test } from 'node:test';
import assert from 'node:assert/strict';

import { isScienceUrl, isSiteUrl, htmlToText, htmlTitle, findAccessions, geoUrl, clip } from '../lib/page.js';
import { classify, tenxPrefix, assess, MAX_TABLE_BYTES } from '../lib/files.js';
import { createBudget } from '../lib/budget.js';
import { DEFAULTS, mergeConfig } from '../lib/config.js';
import { originAllowed } from '../lib/origin.js';
import { describeStats, pagePrompt, runPrompt, askPrompt, ANSWER_SCHEMA } from '../lib/prompts.js';

const HOSTS = DEFAULTS.scienceHosts;

test('science pages are recognized by host, subdomains included', () => {
  assert.equal(isScienceUrl('https://pubmed.ncbi.nlm.nih.gov/35123456/', HOSTS), true);
  assert.equal(isScienceUrl('https://www.nature.com/articles/s41586-024-0001', HOSTS), true);
  assert.equal(isScienceUrl('https://www.biorxiv.org/content/10.1101/2024.01.01', HOSTS), true);
  assert.equal(isScienceUrl('https://mail.google.com/mail/u/0/', HOSTS), false);
  assert.equal(isScienceUrl('https://notnature.com/', HOSTS), false, 'a host that merely ends in the same letters');
  assert.equal(isScienceUrl('file:///Users/x/paper.html', HOSTS), false);
  assert.equal(isScienceUrl('not a url', HOSTS), false);
});

test('the visualizer itself is not treated as a paper', () => {
  const site = 'https://afphelps-wq.github.io/tsne-from-scratch/';
  assert.equal(isSiteUrl('https://afphelps-wq.github.io/tsne-from-scratch/index.html#umap', site), true);
  assert.equal(isSiteUrl('https://afphelps-wq.github.io/other/', site), false);
});

test('htmlToText drops scripts and markup and decodes entities', () => {
  const html = '<html><head><title>CAFs &amp; B cells</title><style>p{}</style></head><body><nav>Menu</nav><script>var x=1</script><p>Single-cell RNA-seq of 24&nbsp;PDAC tumors.</p><p>Data: GSE154778 &#8211; see methods.</p></body></html>';
  const text = htmlToText(html);
  assert.ok(text.includes('Single-cell RNA-seq of 24 PDAC tumors.'));
  assert.ok(text.includes('GSE154778 – see methods.'));
  assert.ok(!text.includes('var x'));
  assert.ok(!text.includes('Menu'));
  assert.equal(htmlTitle(html), 'CAFs & B cells');
});

test('findAccessions finds each kind once, in order', () => {
  const found = findAccessions('Raw data are at GSE154778 and GSE155698 (samples GSM4679532, GSM4679532). Also E-MTAB-6149, PRJNA123456, SRP123456, 10.5281/zenodo.1234567. GSE154778 again.');
  assert.deepEqual(found.geo, ['GSE154778', 'GSE155698']);
  assert.deepEqual(found.geoSample, ['GSM4679532']);
  assert.deepEqual(found.arrayExpress, ['E-MTAB-6149']);
  assert.deepEqual(found.bioproject, ['PRJNA123456']);
  assert.deepEqual(found.sra, ['SRP123456']);
  assert.deepEqual(found.zenodo, ['10.5281/zenodo.1234567']);
  assert.deepEqual(findAccessions('nothing here, not even GSE12'), {});
  assert.equal(geoUrl('GSE154778'), 'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE154778');
});

test('clip says when it cut', () => {
  assert.deepEqual(clip('abc', 5), { text: 'abc', clipped: false });
  assert.deepEqual(clip('abcdef', 3), { text: 'abc', clipped: true });
});

test('classify knows what the upload box takes', () => {
  assert.equal(classify('GSM1_matrix.mtx.gz'), 'mtx');
  assert.equal(classify('barcodes.tsv'), 'barcodes');
  assert.equal(classify('GSM1_features.tsv.gz'), 'features');
  assert.equal(classify('genes.tsv'), 'features');
  assert.equal(classify('counts.csv'), 'table');
  assert.equal(classify('pdac.h5ad'), 'h5ad');
  assert.equal(classify('GSE154778_RAW.tar'), 'archive');
  assert.equal(classify('paper.pdf'), null);
  assert.equal(classify('counts.csv.crdownload'), null, 'a download still in progress');
  assert.equal(classify('.DS_Store'), null);
  assert.equal(tenxPrefix('GSM1_matrix.mtx.gz'), 'gsm1_');
  assert.equal(tenxPrefix('matrix.mtx'), '');
});

test('assess waits for all three 10x files of one sample', () => {
  const folder = [
    { name: 'GSM1_matrix.mtx.gz', size: 10 },
    { name: 'GSM1_barcodes.tsv.gz', size: 10 },
    { name: 'GSM2_features.tsv.gz', size: 10 },
  ];
  const partial = assess('GSM1_barcodes.tsv.gz', folder);
  assert.equal(partial.ready, false);
  assert.match(partial.note, /features\.tsv/);

  folder.push({ name: 'GSM1_features.tsv.gz', size: 10 });
  const full = assess('GSM1_features.tsv.gz', folder);
  assert.equal(full.ready, true);
  assert.deepEqual(full.files.sort(), ['GSM1_barcodes.tsv.gz', 'GSM1_features.tsv.gz', 'GSM1_matrix.mtx.gz']);
});

test('assess: tables, size limit, h5ad and archives', () => {
  assert.equal(assess('x.csv', [{ name: 'x.csv', size: 100 }]).ready, true);
  assert.equal(assess('big.csv', [{ name: 'big.csv', size: MAX_TABLE_BYTES + 1 }]).ready, false);
  assert.match(assess('a.h5ad', [{ name: 'a.h5ad', size: 1 }]).note, /export/);
  assert.match(assess('GSE1_RAW.tar', [{ name: 'GSE1_RAW.tar', size: 1 }]).note, /unpack/);
  assert.equal(assess('notes.docx', [{ name: 'notes.docx', size: 1 }]), null);
});

test('budget: daily cap, minimum gap, urgent skips only the gap, new day resets', () => {
  let t = new Date(2026, 11, 2, 10, 0, 0).getTime();
  const budget = createBudget({ dailyCap: 3, minGapMs: 1000, now: () => t });
  assert.equal(budget.allow(), true);
  assert.equal(budget.allow(), false, 'too soon');
  assert.equal(budget.allow({ urgent: true }), true, 'a click goes through');
  t += 2000;
  assert.equal(budget.allow(), true);
  t += 2000;
  assert.equal(budget.allow({ urgent: true }), false, 'cap reached');
  t = new Date(2026, 11, 3, 9, 0, 0).getTime();
  assert.equal(budget.allow(), true, 'a new day');
});

test('mergeConfig keeps defaults, takes known keys of the right type', () => {
  const merged = mergeConfig(DEFAULTS, { port: 5000, model: 7, unknown: 1, scienceHosts: ['example.org'] });
  assert.equal(merged.port, 5000);
  assert.equal(merged.model, DEFAULTS.model);
  assert.equal('unknown' in merged, false);
  assert.deepEqual(merged.scienceHosts, ['example.org']);
});

test('only listed origins may connect', () => {
  assert.equal(originAllowed('https://afphelps-wq.github.io', DEFAULTS.allowedOrigins), true);
  assert.equal(originAllowed('https://afphelps-wq.github.io/', DEFAULTS.allowedOrigins), true);
  assert.equal(originAllowed('https://evil.example', DEFAULTS.allowedOrigins), false);
  assert.equal(originAllowed(undefined, DEFAULTS.allowedOrigins), false);
});

const SNAPSHOT = {
  dataset: { name: 'PBMC3k', source: 'builtin', n: 2638, d: 50, notes: [], label: { name: 'Cell types', categories: [{ name: 'B', count: 342 }, { name: 'NK', count: 154 }] } },
  tab: {
    id: 't-sne', label: 't-SNE', runId: 2, phase: 'done',
    options: { perplexity: 30, iterations: 1000 },
    frame: { iter: 1000, kl: 1.2345 },
    trustworthiness: 0.9012, k: 10,
    preservation: { mean: 0.61, k: 10, byLabel: [{ name: 'B', mean: 0.7 }, { name: 'NK', mean: 0.4 }] },
    clusters: [{ name: 'B', count: 342, cx: 1.5, cy: -2, spread: 3.2 }],
    runtimeMs: 41000,
  },
  compare: [{ id: 'umap', label: 'UMAP', trustworthiness: 0.88, preservation: 0.5, runtimeMs: 9000 }],
};

test('describeStats puts every number in the prompt', () => {
  const text = describeStats(SNAPSHOT);
  for (const piece of ['PBMC3k', '2638 cells', 'B 342', 'perplexity=30', 'kl=1.23', 'Trustworthiness: 0.901 (k=10)', 'NK 0.4', 'spread 3.2', 'UMAP trust 0.88', '41.0 s']) {
    assert.ok(text.includes(piece), `missing "${piece}" in:\n${text}`);
  }
  assert.match(describeStats(null), /not loaded/);
  assert.match(runPrompt(SNAPSHOT), /just finished/);
  assert.match(askPrompt(SNAPSHOT, { title: 'A paper', url: 'https://pubmed.ncbi.nlm.nih.gov/1/' }), /A paper/);
});

test('pagePrompt fences the page and says when it was clipped', () => {
  const page = { title: 'T', url: 'https://x.org', text: 'a'.repeat(50), accessions: { geo: ['GSE1'] } };
  const short = pagePrompt(page, 100);
  assert.match(short, /<page>\na{50}\n<\/page>/);
  assert.match(short, /geo: GSE1/);
  assert.match(pagePrompt(page, 10), /the first 10 characters of 50/);
});

test('the answer schema is strict, as structured outputs require', () => {
  assert.equal(ANSWER_SCHEMA.additionalProperties, false);
  assert.deepEqual([...ANSWER_SCHEMA.required].sort(), Object.keys(ANSWER_SCHEMA.properties).sort());
});

import { VOICE, KEY_WINDOW, pick } from '../lib/voice.js';

test('every canned line is short, filled in, and calm', () => {
  const lines = [];
  for (const value of Object.values(VOICE)) {
    if (Array.isArray(value)) lines.push(...value);
  }
  for (let i = 0; i < 20; i++) lines.push(VOICE.newData('PBMC3k', '2,638'), VOICE.capHit(150));
  lines.push(...Object.values(KEY_WINDOW));
  for (const line of lines) {
    assert.equal(typeof line, 'string');
    assert.ok(line.length > 0 && line.length <= 200, `too long: ${line}`);
    assert.ok(!line.includes('!'), `nonchalant elephants do not use exclamation marks: ${line}`);
    assert.ok(!line.includes('undefined'), line);
  }
  assert.ok(VOICE.newData('PBMC3k', '2,638').includes('PBMC3k'));
  assert.ok(VOICE.capHit(150).includes('150'));
  assert.equal(pick(['a', 'b', 'c'], () => 0.99), 'c');
});

import { isGoAway } from '../lib/voice.js';
import { chatMessages } from '../lib/prompts.js';

test('"go away" and friends are caught before any Claude call', () => {
  for (const text of ['go away', 'Go away pls', 'leave me alone', 'please go away', 'bye', 'byeee', 'shoo', 'go hide', 'shut up lol']) {
    assert.equal(isGoAway(text), true, text);
  }
  for (const text of ['why did the B cells go away', 'what is perplexity', 'hidden layers?', 'byebye_cells.csv is weird', 'hide the legend', 'leave it running']) {
    assert.equal(isGoAway(text), false, text);
  }
});

test('chatMessages puts what Ellie sees now in the latest message only', () => {
  const history = [{ role: 'user', content: 'hi' }, { role: 'assistant', content: '{"say":"hey"}' }];
  const messages = chatMessages(history, 'is my run ok?', SNAPSHOT, { title: 'A paper', url: 'https://x.org' });
  assert.equal(messages.length, 3);
  assert.deepEqual(messages.slice(0, 2), history);
  assert.match(messages[2].content, /Trustworthiness: 0.901/);
  assert.match(messages[2].content, /A paper/);
  assert.match(messages[2].content, /She says: is my run ok\?/);
});
