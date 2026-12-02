// src/ingestWorker.js in Node. The file expects the two things a Worker gives
// it: self.onmessage (page -> worker) and self.postMessage (worker -> page).
// As in the other worker tests, a stand-in `self` is installed before the
// worker file is imported, and messages are sent by calling self.onmessage.
//
// The pipeline itself is tested in test/ingest.test.js; this file checks the
// message protocol around it.

import { test, after } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { checkDataset } from '../src/dataset.js';
import { PHASES } from '../src/ingest.js';

const fixturePath = (path) => new URL(`./fixtures/${path}`, import.meta.url);
const fixture = (path, name = path.split('/').pop()) => new File([readFileSync(fixturePath(path))], name);
const tiny10x = () => [fixture('tiny_10x/matrix.mtx.gz'), fixture('tiny_10x/features.tsv.gz'), fixture('tiny_10x/barcodes.tsv.gz'), fixture('tiny_10x/metadata.csv')];

// runControl.js keeps a MessageChannel open so it can yield between steps.
// In Node an open port keeps the process alive, so remember each one and
// close it when the tests are done.
const channels = [];
const NodeMessageChannel = globalThis.MessageChannel;
globalThis.MessageChannel = class extends NodeMessageChannel {
  constructor() { super(); channels.push(this); }
};
after(() => {
  send({ type: 'stop' });
  for (const { port1, port2 } of channels) { port1.close(); port2.close(); }
  globalThis.MessageChannel = NodeMessageChannel;
});

// Every message the worker posts lands in inbox, with its transfer list.
const inbox = [];
let cursor = 0;
let notify = null;
Object.defineProperty(globalThis, 'self', {
  configurable: true,
  writable: true,
  value: {
    onmessage: null,
    postMessage(message, transfer = []) {
      inbox.push({ ...message, transferred: transfer });
      if (notify) { const wake = notify; notify = null; wake(); }
    },
  },
});

await import('../src/ingestWorker.js');

const send = (message) => self.onmessage({ data: message });
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

// Read messages in order until one matches; returns every message read.
async function readUntil(match) {
  const seen = [];
  for (;;) {
    while (cursor < inbox.length) {
      const message = inbox[cursor++];
      seen.push(message);
      if (match(message)) return seen;
    }
    await new Promise((resolve) => { notify = resolve; });
  }
}
const ended = (runId) => (message) => message.runId === runId && (message.type === 'error' || (message.type === 'status' && (message.phase === 'done' || message.phase === 'stopped')));
const phasesOf = (messages) => messages.filter((message) => message.type === 'status').map((message) => message.phase).filter((phase, at, all) => phase !== all[at - 1]);

test("'ingest' reports each phase, hands over the Dataset with its buffers transferred, and ends with 'done'", async () => {
  send({ type: 'ingest', runId: 1, files: [fixture('tiny_counts.csv')], plan: null, options: { name: 'From the worker' } });
  const messages = await readUntil(ended(1));
  assert.ok(messages.every((message) => message.runId === 1), 'every message carries its runId');
  assert.deepEqual(phasesOf(messages), ['reading', 'parsing', 'subsampling', 'qc', 'normalizing', 'selecting genes', 'scaling', 'pca', 'done']);
  for (const message of messages) {
    if (message.type !== 'status') continue;
    assert.ok(PHASES.includes(message.phase) || message.phase === 'done');
    assert.ok(message.progress === null || (message.progress >= 0 && message.progress <= 1));
  }

  const answers = messages.filter((message) => message.type === 'dataset');
  assert.equal(answers.length, 1);
  const { dataset, transferred } = answers[0];
  assert.equal(checkDataset(dataset), dataset);
  assert.equal(dataset.name, 'From the worker');
  assert.equal(dataset.n, 300);
  assert.ok(transferred.length >= 5, 'components, labels and the three count arrays at least');
  assert.ok(transferred.includes(dataset.pca.buffer));
  assert.equal(new Set(transferred).size, transferred.length, 'no buffer listed twice');
  // The Dataset comes before 'done'.
  assert.ok(messages.indexOf(answers[0]) < messages.length - 1);
  assert.equal(messages[messages.length - 1].phase, 'done');
});

test("'inspect' answers with what the selection is, without loading it", async () => {
  send({ type: 'inspect', runId: 2, files: tiny10x() });
  const messages = await readUntil(ended(2));
  const answers = messages.filter((message) => message.type === 'inspection');
  assert.equal(answers.length, 1);
  assert.equal(answers[0].inspection.kind, '10x');
  assert.equal(answers[0].inspection.cells, 300);
  assert.equal(answers[0].inspection.labels[0].name, 'cell_type');
  assert.equal(messages.filter((message) => message.type === 'dataset').length, 0);
  assert.equal(messages[messages.length - 1].phase, 'done');
});

test("a problem with the files arrives as an 'error' with the parser's message", async () => {
  send({ type: 'ingest', runId: 3, files: [new File(['id,x,y\na,1,2\nb,3\n'], 'ragged.csv')], plan: { delimiter: ',', hasHeader: true, orientation: 'cellsAsRows', idColumn: 0, featureColumns: [1, 2], labelColumns: [], missing: 'reject' }, options: {} });
  const messages = await readUntil(ended(3));
  const last = messages[messages.length - 1];
  assert.equal(last.type, 'error');
  assert.match(last.message, /^ragged\.csv, line 3: this line has 2 fields, but the first line has 3\. Look at that line/);
  assert.equal(messages.filter((message) => message.type === 'dataset').length, 0);
});

test("'stop' ends a load: 'stopped', and no Dataset afterwards", async () => {
  send({ type: 'ingest', runId: 4, files: tiny10x(), plan: null, options: {} });
  await readUntil((message) => message.runId === 4 && message.type === 'status' && message.phase === 'pca');
  send({ type: 'stop' });
  const messages = await readUntil(ended(4));
  assert.equal(messages[messages.length - 1].phase, 'stopped');
  await sleep(300);                           // time for anything that was still on its way
  const late = inbox.slice(cursor).filter((message) => message.runId === 4);
  assert.deepEqual(late.filter((message) => message.type === 'dataset' || message.phase === 'done'), [], 'nothing arrives for a stopped load');
  cursor = inbox.length;
});

test('a new job replaces the one that is running: only the new one answers', async () => {
  send({ type: 'ingest', runId: 5, files: tiny10x(), plan: null, options: {} });
  await readUntil((message) => message.runId === 5 && message.type === 'status' && message.phase === 'qc');
  send({ type: 'ingest', runId: 6, files: [fixture('tiny_numeric.csv')], plan: null, options: {} });
  const messages = await readUntil(ended(6));
  const datasets = messages.filter((message) => message.type === 'dataset');
  assert.deepEqual(datasets.map((message) => message.runId), [6]);
  assert.equal(datasets[0].dataset.d, 20);
  assert.equal(datasets[0].dataset.counts, null);
  assert.ok(!messages.some((message) => message.runId === 5 && message.phase === 'done'), 'the replaced load never reports done');
  // After all that, the worker still works.
  send({ type: 'inspect', runId: 7, files: [fixture('tiny_numeric.csv')] });
  const after7 = await readUntil(ended(7));
  assert.equal(after7.filter((message) => message.type === 'inspection')[0].inspection.kind, 'table');
});
