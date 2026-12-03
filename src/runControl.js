// Run control for the workers written after worker.js (UMAP, scvis, ZIFA):
// the message protocol, cancelling, pausing and yielding, written once.
//
// worker.js (t-SNE) has the same logic inline and is deliberately left alone
// (its behavior is pinned bit for bit by test/worker.test.js). This file is
// that logic lifted out, so the newer workers do not each carry a copy.
//
// The protocol is the one documented at the top of worker.js:
//
//   page -> worker
//     { type: 'data', ... }      the data, sent once (what is in it is up to the worker)
//     { type: 'start', runId, ...options }
//     { type: 'pause' }   { type: 'resume' }   { type: 'stop' }
//
//   worker -> page   (every message carries the runId it belongs to)
//     { type: 'status', runId, phase, progress, note }
//         phase: the worker's own phases, then 'done'; or 'paused' / 'stopped'
//         progress: 0..1 where the worker knows it, otherwise null
//         note: optional. One line of plain text about this run that the page
//         shows under the status line until the next run starts, for example
//         "The spectral start did not converge, so the layout starts from PCA."
//     { type: 'frame', runId, iter, positions, dims, ... }   (dims: 2 or 3; see "Frames" in data/README.md)
//     { type: 'metrics', runId, ... }
//     { type: 'error', runId, message }
//
// How a worker uses it:
//
//   createRunControl({
//     setData(message) { ... },          // 'data' arrived: keep what runs will need.
//                                        // May throw: the error is reported by the next 'start'.
//     async run(options, control) {      // one whole run; options = the 'start' message
//       control.status('neighbors', 0);
//       for (...) {
//         ...a slice of work, a few tens of milliseconds...
//         if (!(await control.checkpoint())) return;   // cancelled: just return
//       }
//       control.post({ type: 'frame', iter, positions }, [positions.buffer]);
//     },                                 // returning normally reports phase 'done'
//   });
//
// Why checkpoints: a worker cannot receive a message while a function is
// running. So the work is cut into slices, and between slices the run awaits
// control.checkpoint(), which lets queued messages (pause, stop, a new start)
// be handled, waits while paused, and says whether this run is still wanted.

// createRunControl({ setData, run })
// What it is for: wires self.onmessage to the protocol above and owns all the
//   state that pausing and cancelling need, so a worker file is only its
//   algorithm.
// Input:  setData(message) and run(options, control), described above.
// Output: nothing. It installs self.onmessage.
// Cost:   O(1) per message and per checkpoint; no allocation that grows with
//   the data.
export function createRunControl({ setData, run }) {
  let activeRun = null;   // runId being worked on; a run with any other id has been cancelled
  let paused = false;
  let unpause = null;     // resolves the promise a paused run is waiting on
  let lastStatus = null;  // re-sent on resume so the page shows the right phase again
  let previous = Promise.resolve();   // settles once the last run has let go of its memory
  let dataProblem = null; // what setData threw, kept for the next 'start' to report

  // One zero-delay turn of the event loop, so queued messages get handled.
  // setTimeout(fn, 0) is clamped to 4 ms once it nests; a MessageChannel is not.
  const channel = new MessageChannel();
  let wake = null;
  channel.port1.onmessage = () => { const resume = wake; wake = null; if (resume) resume(); };
  const tick = () => new Promise((resolve) => { wake = resolve; channel.port2.postMessage(0); });

  function releasePause() {
    paused = false;
    if (unpause) { const resume = unpause; unpause = null; resume(); }
  }

  function postStatus(runId, phase, progress = null, note) {
    if (phase !== 'paused') lastStatus = { phase, progress, note };
    const message = { type: 'status', runId, phase, progress };
    if (note !== undefined) message.note = note;    // left out when there is none, as worker.js does
    self.postMessage(message);
  }

  // What run() is handed: the three things it may do, bound to its own runId.
  function controlFor(runId) {
    return {
      runId,
      // Called between slices of work. Lets pending messages run, waits here
      // while paused, and reports whether this run is still the one the page wants.
      async checkpoint() {
        await tick();
        while (paused && runId === activeRun) {
          await new Promise((resolve) => { unpause = resolve; });
        }
        return runId === activeRun;
      },
      status(phase, progress = null, note) {
        postStatus(runId, phase, progress, note);
      },
      // Post any other message ('frame', 'metrics', ...); the runId is added.
      // `transfer` lists buffers to hand over without copying.
      post(message, transfer = []) {
        self.postMessage({ ...message, runId }, transfer);
      },
    };
  }

  function start(options) {
    const runId = options.runId;
    activeRun = runId;                      // cancels whatever was running
    releasePause();
    let earlier = previous;
    previous = (async () => {
      await earlier;                        // the old run has returned, so its memory is free
      earlier = null;                       // don't keep a chain of every past run
      if (runId !== activeRun) return;      // replaced again while waiting
      try {
        if (dataProblem) throw dataProblem;
        await run(options, controlFor(runId));
      } catch (err) {
        if (runId !== activeRun) return;    // a cancelled run's error is nobody's business
        activeRun = null;
        self.postMessage({ type: 'error', runId, message: err.message });
        return;
      }
      if (runId !== activeRun) return;      // cancelled: run() returned early, say nothing
      activeRun = null;
      postStatus(runId, 'done');
    })();
  }

  self.onmessage = ({ data: message }) => {
    switch (message.type) {
      case 'data':
        activeRun = null;                   // a run on the old data, if any, stops at its next checkpoint
        releasePause();
        dataProblem = null;
        try { setData(message); } catch (err) { dataProblem = err; }
        break;
      case 'start':
        start(message);
        break;
      case 'pause':
        if (activeRun !== null && !paused) {
          paused = true;                    // the run stops at its next checkpoint
          postStatus(activeRun, 'paused');
        }
        break;
      case 'resume':
        if (activeRun !== null && paused) {
          releasePause();
          postStatus(activeRun, lastStatus.phase, lastStatus.progress, lastStatus.note);
        }
        break;
      case 'stop':
        if (activeRun !== null) {
          const runId = activeRun;
          activeRun = null;                 // the run sees this at its next checkpoint and returns
          releasePause();
          postStatus(runId, 'stopped');
        }
        break;
    }
  };
}

// readMatrix({ n, d, values })
// What it is for: the check every worker makes on the 'data' message, and the
//   conversion from the flat float32 file layout to the N rows of doubles
//   that tsne.js indexes as X[i][k].
// Input:  n, d = positive integers; values = Float32Array(n * d), row after row.
// Output: Array of n Float64Array(d). Throws an Error that says what is wrong.
// Cost:   O(n d) time and memory (8 bytes per number: 1 MB for pca50).
export function readMatrix({ n, d, values }) {
  const whole = (v) => Number.isInteger(v) && v > 0;
  if (!whole(n) || !whole(d)) throw new Error(`n and d must be positive integers, got ${n} and ${d}`);
  if (!(values instanceof Float32Array) || values.length !== n * d) {
    throw new Error(`expected ${n} x ${d} = ${n * d} numbers, got ${values ? values.length : 0}`);
  }
  if (!values.every(Number.isFinite)) throw new Error('the data contains a value that is not a finite number');
  return Array.from({ length: n }, (_, i) => Float64Array.from(values.subarray(i * d, (i + 1) * d)));
}
