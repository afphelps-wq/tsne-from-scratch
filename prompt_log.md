# Prompt log

Prompts are quoted verbatim, typos included. Lines marked **[AI-written summary]** were written by the AI to note what each answer gave me; they are not my words.

## Tools and models

| Tool | Model | Job |
|---|---|---|
| Claude (claude.ai Projects) | <fill in model> | Project ideation and concept Q&A about t-SNE |
| Claude Code (desktop app, on my Mac) | <fill in model> | Repo skeleton, CI workflow, GitHub Pages setup, writing this log, the data prep script, the web worker, the WebGL renderer, the page (`index.html`, `style.css`, `main.js`) and their tests |

No algorithm code has been written by AI. `computeP` and the other t-SNE functions are mine to implement. The helper-function design below came from my own outline, refined by AI.

## Day 1 — Mon 11/30 (times ET)

**2:53pm** (Claude)
> [assignment spec pasted] I first need to decide on a creative idea. so that is what the chat is about for now.

**[AI-written summary]** Brainstormed project ideas that fit the Project 3 requirements.

**5:10pm** (Claude)
> what about a seurat object explorer that uses a sophisticated algorithm to do it

**[AI-written summary]** Discussed the Seurat explorer idea and what algorithm it could be built around.

**5:11pm** (Claude)
> actually scratch that I want to build something off of a cool algorthm

**[AI-written summary]** Suggested algorithm-centered project options.

**5:12pm** (Claude)
> what is t SNE

**[AI-written summary]** Explained t-SNE at a high level.

**5:13pm** (Claude)
> how is t SNE better than UMAP

**[AI-written summary]** Compared t-SNE and UMAP strengths and weaknesses.

**5:14pm** (Claude)
> how does the algorithms differ mathematically

**[AI-written summary]** Walked through the mathematical differences between t-SNE and UMAP.

**5:15pm** (Claude)
> is there a way I could create my own algortithm that is better than both

**[AI-written summary]** Discussed whether a new algorithm was realistic in the project timeframe.

**5:20pm** (Claude) — chose "t-SNE from scratch" from the options offered (button choice).

**5:21pm** (Claude)
> ok whats the first step

**[AI-written summary]** Laid out the first steps, starting with a repo skeleton and CI.

**5:22pm** (Claude, handed to Claude Code)
> set up a repo skeleton and CI

**[AI-written summary]** Claude Code created this repo: placeholder `index.html`, a `computeP` stub with a TODO, one entropy test (expected to fail until I implement `computeP`), a GitHub Actions CI workflow, heading-only README and REFLECTION, this log, and GitHub Pages.

**5:41pm** (Claude)
> ok now I'm going to ask some clarifying questions so I know how to implement this. First of all the definition of tSNE is to take a high dimensional dataset and reduce it into a low dimensional graph. And then preserve clustering through the reduction into lower dimensions. My first question is how the high dimensional dataset is implemeneted? Is it a graph?

**[AI-written summary]** Corrected my framing: the output is an embedding, and t-SNE preserves local neighborhoods rather than clustering. The input is an N×D matrix, usually reduced with PCA to about 50 dimensions first.

**5:44pm** (Claude)
> ok so I have an Nx D matrix show me an example of how I can visualize that

**[AI-written summary]** Showed an example N×D matrix (cells by genes).

**5:45pm** (Claude)
> what does the number mean

**[AI-written summary]** Explained what each entry in the matrix represents.

**5:47pm** (Claude)
> ok so then the next step of t-SNE once I have this input is to determine the similarity of each point. So this would involve measuring the distance between each cell using the distance matrix? And then ploting each cell with another cell on a normal curve then drawing a line from the point to the curve to get the unscaled similarity and then once you've gotten all the similarity scores, scale so it sums up to 1?

**[AI-written summary]** Corrected: each point gets its own σᵢ found by binary search on perplexity, each row is normalized separately, and the matrix is symmetrized afterwards.

**5:52pm** (Claude)
> what is target in the binary search calculation

**[AI-written summary]** Explained that the target is the entropy log2(perplexity).

**5:53pm** (Claude)
> how does a user pick perplexity

**[AI-written summary]** Explained typical perplexity ranges and how it trades local versus broader structure.

**6:00pm** (Claude)
> ok then after caluclating do you randomely project the unscaled similarity scores onto a matrix and recaluclate similarity scores for each point and use a t-distribution to find unscaled similarity scores and scale them and then slowly make moves through attractions and repulsions that were calculated from the similarity score?

**[AI-written summary]** Corrected: Y is randomly initialized (the scores are not projected), P stays fixed, Q is normalized globally, and points move by gradient descent with momentum and early exaggeration.

**6:03pm** (Claude)
> ok so now in order to implement this I'm trying to outline all the helper functions I need. I'm assuming I need something that passes in the high dimensional matrix NxD and the calculates the similarity of all the points in it which should end up with a matrix of similarityies and maybe a seperate helper function that implements the binary search approach? ANd then a seperate function that intitializes Y as a Nx2 matrix with random positions and then allows for the repeated calcualation of similarity scores using a t-distribution?

**[AI-written summary]** Refined my outline into a list of helper functions.

**6:04pm** (Claude)
> for each helper function add a lot more detail for the parameters and what the function does and the out put

**[AI-written summary]** Expanded each helper with its parameters, behavior and output.

**6:08pm** (Claude)
> what is a Float64Array(N) and what does it mean to have H be the entropy of it

**[AI-written summary]** Explained JavaScript typed arrays and the entropy of a probability row.

**6:09pm** (Claude)
> what if I did this all in C instead of javascript

**[AI-written summary]** Advised against it because of the WebAssembly toolchain cost; noted it as a possible stretch goal.

**6:23pm** (Claude)
> could I do this all in python?

**[AI-written summary]** Gave options (Pyodide, Streamlit, Flask). I chose to stay in JavaScript.

**6:28pm** (Claude, handed to Claude Code)
> add these prompts so far into a prompt log

> add to the project directory

**[AI-written summary]** Claude Code wrote this file.


**8:10pm**(Claude)
>so now how that I have this written should I add these function: Metrics (test 5 and the stretch slider) 14. knnIndices(Dsq, k)In: any distance matrix and k.Does: finds the k nearest neighbors of each point, excluding the point itself.Out: N arrays of k indices.15. trustworthiness(Dhigh, Dlow, k = 10)In: high-D and 2D distances.Does: penalizes 2D neighbors that aren't high-D neighbors, by their high-D rank. It's the same formula as scikit-learn's.Out: a number in [0, 1].16. knnPreservation(Dhigh, Dlow, k = 10)In: the same two distance matrices.Does: the average share of each point's k neighbors that are kept in 2D.

**[AI-written summary]** Explained how to implement functions

**8:41pm** (Claude Code)
> [the whole prompt was pasted; it is shown below exactly as sent]

```text
I'm building a static web page that runs t-SNE (written from scratch in src/tsne.js, attached) on 2,638 PBMC cells and animates the embedding with raw WebGL. Read tsne.js, the data contract, the repo layout, and the scope below. Do not write code yet.

Constraints: static GitHub Pages site, no build step, no frameworks, no rendering libraries, raw WebGL 1, ES modules. src/tsne.js is frozen: do not modify it; import from it.

Reply with: (1) the message protocol you'd use between main.js and worker.js, (2) the public API of a renderer.js module, (3) anything in tsne.js or the data contract that will cause problems for a worker or for WebGL. Keep it under 300 words.
```

**[AI-written summary]** Claude Code read `tsne.js` and replied with a message protocol for `main.js` and `worker.js`, a renderer API, and a list of problems: `runTSNE` cannot be stopped by a message, positions are Float64 but WebGL needs Float32, coordinates are not normalized, the data must be cut into rows, memory use, and long blocking calls. No code was written.

**8:45pm** (Claude Code)
> handle all the problems

**[AI-written summary]** Claude Code moved `tsne.js` into `src/` and committed it as frozen, then wrote `src/worker.js`, `src/renderer.js`, `src/main.js`, a new `index.html` and tests for the worker, and checked the page in Chrome with stand-in data.

**9:10pm** (Claude Code)
> make sure the above is completed

**[AI-written summary]** Sent while that work was still running. Claude Code finished it and reported what was done, and that the real data files did not exist yet.

**9:44pm** (Claude Code)
> install scanpy

**[AI-written summary]** Claude Code created a Python virtual environment in `.venv` and installed scanpy 1.13.0 into it.

**10:05pm** (Claude Code)
> is the prep script written if not write it

**[AI-written summary]** It was not written. Claude Code wrote `prep/prepare_pbmc3k.py`, tested it on synthetic data, and asked before downloading the dataset.

**10:10pm** (Claude Code) — chose "Run it now" when asked whether to run the prep script, which downloads the PBMC3k dataset (button choice).

**[AI-written summary]** Claude Code ran the script, which wrote `data/pca50.bin`, `data/meta.json` and `data/test_reference.json`, and checked the page in Chrome with the real cells.

**10:22pm** (Claude Code)
> complete these prompts one at a time. dont move on to the next until you are done with the previous
>
> [five prompts were pasted with it; they are shown below exactly as sent]

```text
Prompt 2: WebGL renderer
Write src/renderer.js in raw WebGL 1 (no libraries). Export: createRenderer(canvas) -> { setColors(rgbFloat32), setPositions(xyFloat32), draw(), fitToData(), resize() }

Requirements:

One ARRAY_BUFFER for positions (2N floats, DYNAMIC_DRAW, updated with bufferSubData) and one for colors (3N floats, STATIC_DRAW, set once).
Vertex shader maps data space to clip space with uniforms u_center (vec2), u_scale (vec2), plus u_pointSize. Fragment shader draws round points: discard where length(gl_PointCoord - 0.5) > 0.5, with a 1px soft edge.
fitToData() computes the bounding box of current positions and sets center/scale with 5% padding, preserving aspect ratio.
Handles devicePixelRatio so points are crisp on Retina; resize() is safe to call on window resize.
If WebGL is unavailable, throw a clear Error that main.js can show to the user.
Comment every WebGL call with one line saying what it does. I need to explain this code in person.
Done when: a test page (renderer-demo.html) draws 2,638 random points in 5 colors and redraws at 60fps while positions jitter. Report the frame time.

Prompt 3: Pan, zoom, hover
Add interaction to renderer.js (keep the API from Prompt 2, add these): enableInteraction({ onHover(index | null, clientX, clientY) }) setAutoFit(bool) // true while t-SNE runs, false once the user pans or zooms

Wheel zooms toward the cursor (the data point under the cursor stays under the cursor).
Drag pans. Touch: one-finger pan and pinch zoom.
Hover: convert the mouse position to data space and find the nearest point by linear scan over N; return it only if it's within 8 CSS pixels, else null. Throttle to one lookup per animation frame.
Any user pan/zoom calls setAutoFit(false). Double-click calls fitToData() and setAutoFit(true).
Done when: the demo page zooms toward the cursor correctly at 3 different zoom levels and hover reports the right index (show me how you verified it).

Prompt 4: The page
Write index.html, style.css, src/main.js to wire everything together.

main.js:

fetch data/pca50.bin (as Float32Array) and data/meta.json; build per-point colors from meta.labels + meta.colors.
Start the worker with perplexity 30, learning rate auto (omit it), seed 42.
On each 'frame': renderer.setPositions, fitToData if auto-fit is on, draw. Show iter and KL.
Controls: perplexity slider (5 to 50, step 1), learning-rate slider (10 to 500, plus an "auto" checkbox), Restart, Pause/Resume. Changing a slider restarts the run after a 300 ms debounce.
Legend from meta.labelNames + colors; hover tooltip shows the cell type name.
Status line shows the worker's status messages ("Computing neighbors..."); errors show in a visible banner, not just the console.
Design: keep the UI basic and functional for now. I will restyle it myself later, so build it to be easy to modify:

All colors, fonts, spacing, radii and the plot background live as CSS custom properties in one :root block at the top of style.css. No hard-coded colors anywhere else, including in JS (the renderer reads its background color from the CSS variable).
Layout uses one CSS grid with named areas (controls, plot, legend, status), so I can rearrange panels by editing grid-template-areas only. Controls go beside the plot on desktop and below it on phones.
No inline styles and no styling done from JS; JS only toggles classes. Use plain, descriptive class names.
Define the sliders as a data array in main.js (id, label, min, max, step, default), and generate the controls from it, so adding or changing a control is one line.
Put renderer appearance settings (point size, hover highlight size, padding) in one exported config object at the top of renderer.js.
Keep every DOM lookup in one place at the top of main.js.
Must work at 375px width with no horizontal scroll.
Done when: opening index.html through a local static server (python3 -m http.server) shows clusters forming within ~30 s, sliders restart cleanly, and there are no console errors. Give me the exact command to run it.

Prompt 5: Verify before deploy
Audit the front end before I deploy to GitHub Pages. Do not add features. Check and report (pass/fail with evidence):

All paths are relative so it works under https://<user>.github.io/<repo>/.
No console errors or warnings on load, on restart, and after 3 rapid slider changes.
Memory: restarting 5 times doesn't grow memory unboundedly (old runs are stopped, buffers reused).
Works at 375px wide, and in Safari (WebGL 1 only, no WebGL2 calls).
A friendly message appears if WebGL is unavailable.
npm test still passes and tsne.js is unchanged (git diff). Fix only what fails, then list every file you changed.
Prompt P: Prep script (send BEFORE Prompt 0)
Write prep/prepare_pbmc3k.py and prep/requirements.txt. It runs once on my laptop and writes static files that a browser-only t-SNE page and its Node tests will load. Python 3.11+, scanpy, scikit-learn, numpy only.

Steps:

Load sc.datasets.pbmc3k_processed(). Use X = adata.obsm['X_pca'] (2638 x 50) and labels = adata.obs['louvain'] (categorical). Assert the shape is (2638, 50) and there are no NaNs.
Write data/pca50.bin: X as little-endian float32, row-major (X.astype('<f4').tofile). No header.
Write data/meta.json: { "n": 2638, "d": 50, "labels": [int code per cell, in row order], "labelNames": [category names in code order], "colors": ["#rrggbb" per category] } Use adata.uns['louvain_colors'] if present and the right length, otherwise a fixed colorblind-safe palette.
Write data/test_reference.json for the Node tests:
"indices": 600 row indices chosen with numpy.random.default_rng(0) without replacement, sorted ascending
"perplexity": 30, "k": 10
"sklearn_embedding": TSNE(n_components=2, perplexity=30, init='pca', method='exact', random_state=0, learning_rate='auto') fit on X[indices] (as float64), as a list of [x, y]
"sklearn_kl": the fitted model's kl_divergence_
"sklearn_trustworthiness": sklearn.manifold.trustworthiness(X[indices], embedding, n_neighbors=10) method='exact' matters: my JS implementation is exact t-SNE, so comparing against scikit-learn's default Barnes-Hut would not be a fair test.
Print: n, d, number of labels with their counts, each file's size in KB, sklearn_kl, sklearn_trustworthiness.
Rules: create data/ if missing; overwrite files; deterministic (running twice gives byte-identical pca50.bin and meta.json). Keep it under ~80 lines, with a comment on each step. Don't write any JavaScript.

Done when: you've run it and shown me the printed summary, and a 5-line Node snippet that reads pca50.bin into a Float32Array gets the same first 3 values as X[0, :3] in Python.
```

**[AI-written summary]** Claude Code did them in the order P, 2, 3, 4, 5. It rewrote the prep script to the Prompt P spec; rewrote `src/renderer.js` and added `renderer-demo.html`; added pan, zoom and hover; wrote `index.html`, `style.css` and `src/main.js`, and changed `src/worker.js` to take the data by message and accept a learning rate; then ran the audit in Chrome and Safari. All of the code for these prompts was written by AI.

## Day 2 — Tue 12/1 (times ET)

**9:47am** (Claude Code)
> commit everything

**[AI-written summary]** Claude Code made five commits on the `webgl-page` branch, grouped by component.

**9:51am** (Claude Code)
> push and merge

**[AI-written summary]** Claude Code pushed the branch, opened pull request #3, merged it into `main` after CI passed, and checked the live GitHub Pages site.

**10:12am** (Claude Code)
> add thse prompts to the rpompt log

**[AI-written summary]** Claude Code added the entries from 8:41pm on 11/30 to this one, taking the wording and times from the session record.

**10:45am** (Claude Code)
> [the whole prompt was pasted; it is shown below exactly as sent]

```text
❯ source /Users/anabellaphelps
  /Documents/GitHub/tsne-from-
  scratch/tsne-from-scratch/.v
  env/bin/activate
```

**[AI-written summary]** Claude Code checked that the Python virtual environment in `.venv` works (Python 3.13.15, scanpy 1.13.0). Nothing was changed.

**10:46am** (Claude Code)
> [the whole prompt was pasted; it is shown below exactly as sent]

```text
Run these in this order, one agent session per prompt: A → B → C → D. Each prompt starts on a fresh branch from main. Merge each one before you start the next, because B and C both edit the worker's start message and D edits score().

Before you send each prompt, paste the Shared context block above it. Afterwards, copy your prompt into prompt_log.md word for word. The course requires this, and the agent must not write the log for you.

Rough build time, if nothing goes wrong: A 1 h, B 45 min, C 2 h, D 1.5 h. That's about 5 hours in total. Do the required items first (README, REFLECTION, finishing the log, the video and the form). Then run these in order and stop wherever your time runs out. Each one ships on its own.

Shared context (paste above every prompt)
Repo: afphelps-wq/tsne-from-scratch (static GitHub Pages site, no build step, ES modules).
Read these files fully before changing anything: src/main.js, src/worker.js, src/renderer.js
(top 140 lines + exports), src/tsne.js (step, knnIndices, trustworthiness), index.html,
style.css, test/worker.test.js, data/README.md.

How the page works:
- main.js loads data/pca50.bin (2638 x 50 float32, PCA coordinates, so column 0 is PC1 and
  column 1 is PC2) and data/meta.json, then talks to src/worker.js with the messages
  documented at the top of worker.js.
- The worker streams { type: 'frame', runId, iter, kl, positions } once per iteration.
  kl is recomputed every 25 iterations (KL_EVERY) and repeated in between; null before 25.
- renderer.js draws with WebGL 1. renderer.setColors(Float32Array of r,g,b in 0..1 per point)
  recolors all points.
- main.js conventions: every DOM lookup lives in the `dom` object; all styling in style.css
  (main.js only toggles classes, except data-driven custom properties); controls are
  declared as data (the SLIDERS array) and built by code; layout uses grid-template-areas.

Hard rules:
- Do NOT edit src/tsne.js or src/tsne0.2.js. They are the author's frozen algorithm code.
  Get new behavior by passing options to step() (it accepts learningRate, exaggeration,
  exaggerationIters, momentumEarly, momentumLate, minGain) or by new code in worker.js/main.js.
- With the new option left at its default, behavior must be byte-identical to today:
  test/worker.test.js checks that the worker ends exactly where runTSNE ends. Keep it passing.
- Keep the UI basic and easy to modify: new controls declared as data, new styles in
  style.css using the existing custom properties, no inline styles, no new libraries.
- Works at 375px wide with no horizontal scroll.
- Work on a new branch from main, commit in small steps, run `npm test` before every commit,
  and open a PR. Do not merge it.
- Do not edit prompt_log.md, README.md or REFLECTION.md.

When done, reply with: what you changed (file by file, one line each), the npm test
summary line, and anything you were unsure about.
A. KL-over-time chart
Add a small line chart of KL divergence against iteration, so a viewer can watch the
optimizer work.

- Put a <canvas class="kl-chart"> in the status panel, under the readouts, full panel width,
  about 120px tall (a CSS custom property for the height). Plain Canvas 2D is fine. Do not
  use WebGL or a library for it.
- In main.js, record one point per new KL value: on each 'frame' whose kl is not null and
  whose iter is a multiple of 25 or equals ITERATIONS. Clear the series in start().
- X axis: 0 to ITERATIONS. Y axis: 0 to the largest KL seen so far in this run, with a
  little headroom. Label the axes "iteration" and "KL" in small text, and show the current
  value at the right end of the line.
- Draw a dashed vertical line at iteration 250, labelled "early exaggeration ends". That is
  where step() drops exaggeration from 12 to 1 (its exaggerationIters default). Put the 250
  in a named constant next to ITERATIONS, with a comment saying it must match tsne.js.
- Colors come from CSS custom properties read once with getComputedStyle (the same way
  renderer.js reads --plot-background). Redraw on resize, and scale the canvas by
  devicePixelRatio so it is sharp on Retina.
- Put the drawing code in its own small module, src/klChart.js, exporting
  createKlChart(canvas) with methods reset(), add(iter, kl), and resize(). Keep the
  pure part (mapping data to pixel coordinates) in an exported function with a unit test
  in test/klChart.test.js. That test must run in Node without a DOM.

Done when: the chart fills in live during a run, resets on Restart, shows the 250 marker,
npm test passes, and nothing else on the page changed.
B. Start from PCA toggle
Add a choice of starting layout: "Random" (today's behavior, the default) or "PCA".

- Worker: accept an optional `init` field on the 'start' message, 'random' (default) or
  'pca'. Reject anything else with the existing error message path, and document it in the
  message list at the top of worker.js.
- For 'pca', build the initial Y in worker.js (not tsne.js) from the cached X: Y[2i] = X[i][0],
  Y[2i+1] = X[i][1], then center each axis and scale both by the same factor so the PC1
  column has standard deviation 1e-4. That is the scale initY uses and what scikit-learn
  does for init='pca'. Then the optimize loop runs unchanged. Keep `random` going through
  initY(N, seed) exactly as now.
- The worker already posts a frame before the first step(), so the PCA starting picture
  appears first. Hold that first frame on screen for about 1 second before optimizing
  starts, only when init is 'pca', so viewers can see the PCA layout. Do this with a
  cancellable wait that goes through checkpoint(), so Pause/Restart still work during it.
  Put the delay in a named constant.
- Page: a two-option control labelled "Start from" (Random | PCA) declared as data next to
  SLIDERS, for example a SEGMENTED array or a { type: 'choice' } entry, built by code. Use
  radio buttons styled as a segmented control in style.css. Changing it restarts, like
  sliders do.
- Show "Starting layout (PCA)" as the status text while the PCA frame is held: add a phase
  'initial' to STATUS_TEXT and have the worker send it.
- Tests in test/worker.test.js: (1) init omitted gives exactly today's result (the existing
  test already covers this; keep it); (2) init 'pca' gives a first frame whose points are
  ordered like PC1 (the point with the largest X[i][0] has the largest x) and whose x
  standard deviation is 1e-4 within 1%; (3) init 'banana' returns an error message.

Done when: switching to PCA shows the PCA picture for about 1 s and then t-SNE pulls it
apart, Random is unchanged, and npm test passes.
C. Exaggeration slider ("how clumpy")
Add a slider that keeps exaggeration on after the early phase, so the viewer can push the
final picture from t-SNE toward tighter, UMAP-like clusters. Background: Böhm, Berens &
Kobak (2022, JMLR) show that t-SNE with exaggeration around 4 looks like UMAP, and around
30 looks like Laplacian eigenmaps.

- Today step() uses exaggeration 12 for iterations < 250 and 1 after. The new option
  `lateExaggeration` (default 1) is the value used after iteration 250. Do NOT change
  tsne.js. In worker.js's optimize loop, call step() with different options per phase:
    iter < 250: step(P, state, stepOptions), exactly as today
    iter >= 250 and lateExaggeration !== 1:
      step(P, state, { ...stepOptions, exaggeration: lateExaggeration,
                       exaggerationIters: Infinity, momentumEarly: 0.8 })
  (exaggerationIters: Infinity makes step treat every iteration as "early", so it uses
  `exaggeration` and momentumEarly. Setting momentumEarly to 0.8 keeps the late-phase
  momentum correct.) When lateExaggeration is 1, take the exact old path so the
  byte-identical test still passes.
- Validate it on 'start' (finite, 1 to 30), document it at the top of worker.js, and keep
  reporting KL against plain P, as the worker already does.
- Page: add one line to SLIDERS: { id: 'lateExaggeration', label: 'Cluster tightness
  (exaggeration)', min: 1, max: 30, step: 0.5, default: 1 }. Under the slider, add a short
  hint whose text changes with the value: "1 = standard t-SNE", "about 4 = UMAP-like",
  "30+ = very tight clusters". Declare the thresholds and text as data.
- Note in a comment that KL rises when exaggeration is above 1. That is expected: the
  layout is no longer minimizing plain KL.
- Tests: lateExaggeration omitted or 1 gives today's exact result. lateExaggeration 4 on a
  small synthetic dataset (3 Gaussian blobs, 60 points, seed fixed) gives a smaller average
  within-cluster spread relative to between-cluster distance than lateExaggeration 1.
  Values 0 or 50 return an error message.

Done when: dragging the slider to about 4 and letting the run finish gives visibly tighter
clusters, 1 is unchanged, and npm test passes.
D. Color by neighbor preservation
Read this before running D. It is the feature closest to your own code (knnIndices). The core function is about 15 lines. The prompt tells the agent to leave it as a stub with failing tests, so you write it yourself, and that gives you something to defend in the oral exam. If you're out of time, delete the line marked (STUB) and the agent will write it. In that case, log it as AI-written.

Add a "Color by" control: "Cell type" (default, today's colors) or "Neighbor
preservation", which colors each cell by how many of its 10 nearest neighbors in the
50-D data are also among its 10 nearest neighbors in the 2D picture.

- New exported function in a NEW file src/preservation.js (do not touch tsne.js):
    perCellPreservation(knnHigh, knnLow) -> Float64Array(N)
    value i = |knnHigh[i] ∩ knnLow[i]| / k, so 0 = all neighbors lost, 1 = all kept.
  (STUB) Leave the body as `throw new Error('TODO: implement')` with a comment describing
  the input, output and what it does. Write the tests for it in
  test/preservation.test.js: a hand-made 4-point example with known answers, k = 1 and
  k = 3, and a check that the mean over cells equals the knnPreservation-style average.
  Those tests are expected to fail until the author implements it. Mark them with
  { todo: true } so CI stays green, and say so in your reply.
- Worker, in score(): after the trustworthiness call, compute
  knnHigh = knnIndices(Dhigh, 10) and knnLow = knnIndices(Dlow, 10) (both from tsne.js),
  call perCellPreservation, and post { type: 'preservation', runId, values: Float32Array }
  (transferred), plus its mean. If perCellPreservation throws, post nothing and let the
  run finish normally, so the page works while the function is a stub. Document the
  message at the top of worker.js. Keep the "never more than two N x N matrices alive"
  memory rule: Dhigh and Dlow are already alive there, and knn arrays are N x 10.
- Page: a "Color by" segmented control (Cell type | Neighbor preservation), declared as data,
  disabled until a 'preservation' message has arrived for the current run, and re-disabled
  and reset to Cell type on start(). When it is on:
    renderer.setColors(...) with a sequential ramp from low (warm, e.g. #d7301f) to
    high (light gray, #d9d9d9), so the lost-neighbor cells stand out. Define the two end
    colors as CSS custom properties and read them once.
    The legend panel swaps to a gradient bar labelled "0 of 10 kept" to "10 of 10 kept",
    and the panel title shows the mean, e.g. "Neighbors kept (mean 0.62)".
    The tooltip shows "CD4 T cells · 7 of 10 neighbors kept".
  Switching back restores the cell-type colors and legend.
- Add a "Mean neighbors kept" readout next to Trustworthiness.

Done when: after a run finishes and the function is implemented, switching to Neighbor
preservation recolors the plot and the cells on cluster borders show up warm. With the
stub, the control stays disabled and nothing breaks. npm test passes.
```

**[AI-written summary]** Claude Code did prompt A only, because the plan says to merge each prompt before starting the next. It added a KL-over-time chart to the status panel (`src/klChart.js`, `test/klChart.test.js`, and changes to `src/main.js`, `index.html` and `style.css`) and opened pull request #4. All of the code for prompt A was written by AI.

**10:59am** (Claude Code)
> update

**[AI-written summary]** Claude Code reported that prompt A was finished and pull request #4 was open with CI passing, waiting for me to merge it. Nothing was changed.

**11:00am** (Claude Code)
> merge and start prompt B

**[AI-written summary]** Claude Code merged pull request #4 and did prompt B: a "Start from" choice (Random or PCA), with the PCA starting layout built in `src/worker.js`, the control in `src/main.js` and tests, opened as pull request #5. It also reported that prompt A's change to the plot size makes the status readouts wrap in short windows. All of the code for prompt B was written by AI.

**11:44am** (Claude Code)
> merge and start C

**[AI-written summary]** Claude Code merged pull request #5 and did prompt C: a "Cluster tightness (exaggeration)" slider that keeps exaggeration on after iteration 250 by passing options to `step()`, with tests, opened as pull request #6. `src/tsne.js` was not edited. It reported that on this dataset the slider is much stronger than its hint text says, and that one of its own tests failed in CI and was fixed. All of the code for prompt C was written by AI.

**3:53pm** (Claude Code)
> merge and start D

**[AI-written summary]** Claude Code merged pull request #6 and did prompt D: a "Color by" control (Cell type or Neighbor preservation), a `'preservation'` message from the worker, a gradient legend, a longer tooltip and a "Mean neighbors kept" readout, opened as pull request #7 and not merged. `perCellPreservation` in `src/preservation.js` was left as a stub that throws, for me to write, and its four tests are marked todo. Everything else for prompt D was written by AI, including two layout fixes that were not in the prompt (the readouts and the tooltip). To check the page it used a throwaway implementation of the stub in a scratch folder, which was deleted and is not in the repo. It reported that the mean on this dataset is 0.21, so the picture comes out mostly red.

## Day 3 — Wed 12/2 (times ET)

**12:54pm** (Claude Code)
> make sure all these prompts are logged

**[AI-written summary]** Claude Code added the entries from 10:45am on 12/1 to this one, taking the wording and times from the session record.
