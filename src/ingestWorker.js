// Web Worker: turns the visitor's files into a Dataset (src/ingest.js) off
// the main thread, reporting each phase and stopping when asked.
//
// The files never leave the browser: a File handed to a worker is read from
// the visitor's disk by that worker, in this tab. No request is made.
//
// The shared part of the protocol (cancelling by runId, checkpoints, 'done'
// and 'stopped') is src/runControl.js, as for the algorithm workers. What is
// specific to this worker:
//
//   page -> worker
//     { type: 'inspect', runId, files, overrides }
//         files: File[]. A quick look, for the upload panel: what the
//         selection is, how many cells, which columns could be labels. Reads
//         the small files only, never the matrix.
//         overrides: optional { delimiter, hasHeader } for a table whose
//         delimiter or header the visitor corrected.
//     { type: 'ingest', runId, files, plan, options }
//         files:   File[]: the three 10x files (plus, optionally, a metadata
//                  table), or one table.
//         plan:    for a table, the plan parseCsv follows (src/parsers/csv.js);
//                  null for a 10x folder.
//         options: any of DEFAULT_OPTIONS in src/ingest.js (cap, seed,
//                  stratify, labelColumn, kmeansK, name, ...).
//     { type: 'stop' }
//         Cancels whatever is running. A new 'inspect' or 'ingest' does too.
//
//   worker -> page   (every message carries the runId it belongs to)
//     { type: 'status', runId, phase, progress }
//         phase: 'reading' | 'parsing' | 'subsampling' | 'qc' | 'normalizing' |
//                'selecting genes' | 'scaling' | 'pca' | 'clustering'
//                (PHASES in src/ingest.js; a numeric table skips 'qc' to
//                'scaling', and 'clustering' only happens without labels),
//                then 'done'; or 'stopped' after a 'stop'.
//         progress: 0..1 during 'reading', 'parsing' and 'pca'; null otherwise.
//     { type: 'inspection', runId, inspection }
//         The answer to 'inspect' (see inspect() in src/ingest.js), followed
//         by a 'status' with phase 'done'.
//     { type: 'dataset', runId, dataset }
//         The answer to 'ingest': a Dataset (src/dataset.js). Its typed
//         arrays are transferred, not copied. Followed by 'done'.
//     { type: 'error', runId, message }
//         A problem with the files or the data, in words for the visitor
//         (the parsers name the file, the line and what to do).
//
// 'pause' and 'resume' are not offered: a load is short, and can be cancelled.

import { createRunControl } from './runControl.js';
import { ingest, inspect, datasetTransferList } from './ingest.js';

// Cancels the reading of a file. runControl's checkpoints stop a run between
// steps; this stops it inside one, between two chunks of a large file.
let reading = null;

createRunControl({
  setData() {},                           // this worker is never sent 'data': its input comes with each job
  async run(job, control) {
    reading = new AbortController();
    const { signal } = reading;
    if (job.job === 'inspect') {
      const inspection = await inspect(job.files, job.overrides || {});
      if (!signal.aborted) control.post({ type: 'inspection', inspection });
      return;
    }
    const dataset = await ingest(job.files, job.plan || null, job.options || {}, {
      status: (phase, progress) => control.status(phase, progress),
      checkpoint: () => control.checkpoint(),
      signal,
    });
    if (dataset) control.post({ type: 'dataset', dataset }, datasetTransferList(dataset));
    // A cancelled load returns null: runControl then says nothing more ('stopped' was already sent).
  },
});

// runControl speaks 'start'; this worker's two jobs arrive under their own
// names. Translate, and cancel any reading that is under way.
const handle = self.onmessage;
self.onmessage = (event) => {
  const message = event.data;
  if (message.type === 'inspect' || message.type === 'ingest') {
    if (reading) reading.abort();
    handle({ data: { ...message, type: 'start', job: message.type } });
  } else {
    if (message.type === 'stop' && reading) reading.abort();
    handle(event);
  }
};
