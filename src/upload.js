// The upload panel: a dialog in which a visitor chooses their own files,
// checks how the page reads them, and loads them as the dataset every tab
// works on.
//
//   const upload = createUpload(parts, { onDataset, deviceMemory });
//   upload.open();
//
// Nothing the visitor chooses is sent anywhere. The files are handed to a
// Web Worker of this page (src/ingestWorker.js), which reads them from the
// visitor's disk; the only thing that comes back is the Dataset.
//
// The steps, top to bottom in the dialog:
//   1. Files     a drop zone and two buttons (files, or a whole folder). As
//                soon as something is chosen the worker takes a quick look
//                ('inspect') and the panel says what it recognized.
//   2. Preview   for a table: its first lines, its delimiter and header
//                (which can be corrected, and the look is taken again), its
//                layout, and what each column is. For a 10x folder: its size
//                and what the metadata file offers.
//   3. Labels    which column colors the cells, or k-means if none should.
//   4. Size      how many cells will be kept, and how they are chosen.
//   then "Load dataset": the worker runs the pipeline ('ingest'), the panel
//   shows a progress bar per phase and a Cancel button, and a problem with
//   the files appears in place, with the form still there to correct.
//
// How this file treats looks and structure: as main.js does. main.js looks
// up every element (they are handed over as `parts`); the controls are
// declared as data in src/uploadPlan.js and built here; all styling is in
// style.css, and this file only adds and removes classes. The functions that
// turn the form into a plan and options are pure and live in
// src/uploadPlan.js, where they are tested.
//
// Keyboard and screen readers: the dialog is a <dialog> opened with
// showModal(), which keeps focus inside it and closes on Escape. Every
// control is a native input, button or select with a label. Problems are
// written into elements with role="alert", so they are read out when they
// appear. Each phase's progress is a <progress> with a <label>.

import { labelsOfSniff } from './ingest.js';
import { filesFromDataTransfer } from './parsers/files.js';
import {
  TABLE_CONTROLS, SIZE_CONTROLS, ROLES, PHASE_LABELS, SAMPLE_FILES, NO_LABELS,
  defaultCap, capText, capWarning, rolesForOrientation, planFromForm, editableColumns, previewColumns,
  labelSummary, optionsFromForm,
} from './uploadPlan.js';

const WORKER = 'src/ingestWorker.js';   // relative to index.html
const DEFAULT_SEED = 42;
const DEFAULT_K = 8;

// createUpload(parts, { onDataset, deviceMemory })
// What it is for: wires the upload dialog's elements and returns the function
//   that opens it.
// Input:  parts = the dialog's elements, looked up by main.js:
//           dialog, closeButton, dropZone, fileInput, folderInput, sampleButton,
//           sampleList, recognized, problems,
//           previewSection, previewSummary, tableControls, previewTable, roleList,
//           labelSection, labelChoices, sizeSection, sizeText, sizeControls,
//           error, progressList, loadButton, cancelButton
//         onDataset(dataset) = called with the loaded Dataset (src/dataset.js).
//         deviceMemory = navigator.deviceMemory (GB), or undefined.
// Output: { open(), openWith(files) }: openWith opens the panel and takes
//         those files, as if they had been chosen in it.
// Cost:   the worker is created the first time something is chosen, not before.
export function createUpload(parts, { onDataset, deviceMemory }) {
  let worker = null;
  let runId = 0;               // id of the job the panel is waiting for; answers to older jobs are ignored
  let files = [];              // what the visitor chose
  let inspection = null;       // the worker's quick look at them (inspect() in src/ingest.js)
  let roles = [];              // for a table: one role per column
  let running = false;         // is a load under way?
  let looking = false;         // is the worker looking at the files (a first look, or after a change of delimiter or header)?
  let lastPhase = null;        // the phase whose progress bar is filling
  const bars = new Map();      // phase -> its <progress>

  const tableControls = buildControls(TABLE_CONTROLS, parts.tableControls, onTableControl);
  const sizeControls = buildControls(SIZE_CONTROLS, parts.sizeControls, onSizeControl);
  sizeControls.cap.set(defaultCap(deviceMemory));
  sizeControls.seed.set(DEFAULT_SEED);
  let sampling = 'stratified'; // what the visitor wants; the control shows 'uniform' while there is no label to stratify by
  tableControls.missing.set('reject');
  let labelChoice = NO_LABELS; // the label picker's selected value
  let kmeansK = DEFAULT_K;

  buildSampleLinks();
  parts.fileInput.addEventListener('change', () => choose(Array.from(parts.fileInput.files)));
  parts.folderInput.addEventListener('change', () => choose(Array.from(parts.folderInput.files)));
  parts.sampleButton.addEventListener('click', loadSample);
  parts.loadButton.addEventListener('click', load);
  parts.cancelButton.addEventListener('click', cancel);
  parts.closeButton.addEventListener('click', () => parts.dialog.close());
  parts.dialog.addEventListener('close', () => { if (running) cancel(); });   // Escape, or the Close button, during a load

  // The drop zone. dragover must be cancelled, or the browser will not
  // deliver the drop (and would open the file instead).
  parts.dropZone.addEventListener('dragover', (event) => { event.preventDefault(); parts.dropZone.classList.add('is-over'); });
  parts.dropZone.addEventListener('dragleave', () => parts.dropZone.classList.remove('is-over'));
  parts.dropZone.addEventListener('drop', async (event) => {
    event.preventDefault();
    parts.dropZone.classList.remove('is-over');
    choose(await filesFromDataTransfer(event.dataTransfer));
  });
  // Files dropped anywhere else on the dialog count as dropped on the zone,
  // rather than being opened by the browser in place of the page.
  parts.dialog.addEventListener('dragover', (event) => event.preventDefault());
  parts.dialog.addEventListener('drop', async (event) => {
    if (event.defaultPrevented) return;              // the drop zone has taken it
    event.preventDefault();
    choose(await filesFromDataTransfer(event.dataTransfer));
  });

  render();

  /**********************************************
   *            Talking to the worker           *
   **********************************************/

  function post(message) {
    if (!worker) {
      worker = new Worker(WORKER, { type: 'module' });
      worker.onmessage = ({ data }) => onWorkerMessage(data);
      worker.onerror = (event) => {
        worker.terminate();
        worker = null;                               // the next job gets a fresh worker
        fail(event.message || 'The background worker could not start.');
      };
    }
    if (message.type === 'inspect') looking = true;
    runId += 1;
    worker.postMessage({ ...message, runId });
  }

  function onWorkerMessage(message) {
    if (message.runId !== runId) return;             // an answer to a job that has been replaced
    switch (message.type) {
      case 'inspection':
        looking = false;
        inspection = message.inspection;
        adopt();
        render();
        break;
      case 'status':
        if (running && message.phase in PHASE_LABELS) showProgress(message.phase, message.progress);
        break;
      case 'dataset':
        running = false;
        finishProgress();
        parts.dialog.close();
        render();
        onDataset(message.dataset);
        break;
      case 'error':
        fail(message.message);
        break;
    }
  }

  // New files: forget what was known about the old ones and take a look.
  function choose(chosen) {
    if (running) return;
    files = chosen;
    inspection = null;
    roles = [];
    showError(null);
    parts.fileInput.value = '';                      // so that choosing the same file again fires 'change'
    parts.folderInput.value = '';
    render();
    if (files.length > 0) post({ type: 'inspect', files, overrides: {} });
  }

  // The worker's look has arrived: start the form from what it found.
  function adopt() {
    const { sniffed, labels } = inspection;
    if (sniffed) {
      tableControls.delimiter.set(sniffed.delimiter);
      tableControls.hasHeader.set(sniffed.hasHeader);
      // Keep a layout the visitor has already chosen for these files.
      if (roles.length === 0) tableControls.orientation.set(sniffed.orientation);
      roles = rolesForOrientation(sniffed, tableControls.orientation.get());
    }
    const candidates = currentLabels();
    labelChoice = candidates.length > 0 ? candidates[0].name : NO_LABELS;
    if (labels.length === 0 && !sniffed) labelChoice = NO_LABELS;
  }

  // A control of the preview step changed.
  function onTableControl(id) {
    if (!inspection || !inspection.sniffed) return;
    if (id === 'delimiter' || id === 'hasHeader') {
      // The columns themselves change: the worker has to look again.
      post({ type: 'inspect', files, overrides: { delimiter: tableControls.delimiter.get(), hasHeader: tableControls.hasHeader.get() } });
      render();                                      // Load waits for the new look (render reads `looking`)
      return;
    }
    if (id === 'orientation') {
      roles = rolesForOrientation(inspection.sniffed, tableControls.orientation.get());
      const candidates = currentLabels();
      labelChoice = candidates.length > 0 ? candidates[0].name : NO_LABELS;
    }
    render();
  }

  // A control of the size step changed.
  function onSizeControl(id) {
    if (id === 'sampling') sampling = sizeControls.sampling.get();
    renderSize();
  }

  // The candidate label columns, as the picker shows them.
  function currentLabels() {
    if (!inspection) return [];
    if (!inspection.sniffed) return inspection.labels;                 // a 10x folder: the metadata's columns
    if (tableControls.orientation.get() === 'cellsAsColumns') return [];
    const columns = roles.map((role, index) => (role === 'label' ? index : -1)).filter((index) => index >= 0);
    return labelsOfSniff(inspection.sniffed, columns);
  }

  function load() {
    if (running || !inspection) return;
    const options = optionsFromForm({ cap: sizeControls.cap.get(), seed: sizeControls.seed.get(), sampling, labelChoice, kmeansK });
    const plan = inspection.sniffed ? currentPlan().plan : null;
    running = true;
    showError(null);
    parts.progressList.replaceChildren();
    bars.clear();
    lastPhase = null;
    render();
    post({ type: 'ingest', files, plan, options });
  }

  function cancel() {
    if (!running) return;
    worker.postMessage({ type: 'stop' });
    runId += 1;                                      // whatever the cancelled load still sends is ignored
    running = false;
    render();
  }

  // A load (or a look) could not go on: say why, and give the form back.
  function fail(message) {
    running = false;
    looking = false;
    render();
    showError(message);
  }

  // The plan for the table as the form stands, and what is wrong with it.
  function currentPlan() {
    return planFromForm({
      delimiter: tableControls.delimiter.get(), hasHeader: tableControls.hasHeader.get(),
      orientation: tableControls.orientation.get(), roles, missing: tableControls.missing.get(),
    });
  }

  // The sample 10x folder, fetched from this site and put through the same
  // path as files from the visitor's disk.
  async function loadSample() {
    if (running) return;
    try {
      const folder = SAMPLE_FILES[0].files;
      const fetched = await Promise.all(folder.map(async ({ name, url }) => {
        const response = await fetch(url);
        if (!response.ok) throw new Error(`Could not fetch ${url} (HTTP ${response.status}).`);
        return new File([await response.blob()], name);
      }));
      choose(fetched);
    } catch (error) {
      showError(error.message);
    }
  }


  /**********************************************
   *                 Drawing                    *
   **********************************************/

  // Everything from the current state. Called after every change.
  function render() {
    renderFiles();
    renderPreview();
    renderLabels();
    renderSize();
    const planProblems = inspection && inspection.sniffed ? currentPlan().problems : [];
    const ready = Boolean(inspection) && inspection.kind !== 'none' && inspection.problems.length === 0 && planProblems.length === 0;
    parts.loadButton.disabled = running || looking || !ready;   // not while a new look is on its way: the form would not match it
    parts.loadButton.textContent = running ? 'Loading...' : 'Load dataset';
    parts.cancelButton.classList.toggle('is-hidden', !running);
    parts.progressList.classList.toggle('is-hidden', !running);
    // While a load runs the steps cannot be changed (inert: not clickable, not focusable).
    for (const section of [parts.dropZone, parts.previewSection, parts.labelSection, parts.sizeSection]) section.inert = running;
  }

  // Step 1: what was recognized, and what stops a load.
  function renderFiles() {
    if (files.length === 0) {
      parts.recognized.replaceChildren();
    } else if (!inspection) {
      // Looking, or the look failed (its error is shown under the form).
      parts.recognized.replaceChildren(...(looking ? [element('li', 'recognized-item', 'Looking at the files...')] : []));
    } else {
      parts.recognized.replaceChildren(...inspection.files.map(({ name, text }) => {
        const item = element('li', 'recognized-item');
        item.append(element('span', 'recognized-name', name), `: ${text}`);
        return item;
      }));
    }
    const planProblems = inspection && inspection.sniffed ? currentPlan().problems : [];
    const problems = inspection ? [...inspection.problems, ...planProblems, ...inspection.warnings] : [];
    parts.problems.textContent = problems.join(' ');
    parts.problems.classList.toggle('is-hidden', problems.length === 0);
  }

  // Step 2.
  function renderPreview() {
    const show = Boolean(inspection) && inspection.kind !== 'none' && (inspection.sniffed || inspection.cells !== null);
    parts.previewSection.classList.toggle('is-hidden', !show);
    if (!show) return;
    const count = (value) => value.toLocaleString('en-US');
    const { sniffed } = inspection;
    parts.tableControls.classList.toggle('is-hidden', !sniffed);
    parts.previewTable.parentElement.classList.toggle('is-hidden', !sniffed);
    parts.roleList.classList.toggle('is-hidden', !sniffed);

    if (!sniffed) {
      // A 10x folder: its size, and what the metadata offers.
      const lines = [`${count(inspection.cells)} cells in the folder.`];
      if (inspection.metadata) {
        const { matched, unmatched, skipped } = inspection.metadata;
        lines.push(`The metadata file has a line for ${count(matched)} of them${unmatched > 0 ? ` (${count(unmatched)} without one will be labeled "(no metadata)")` : ''}.`);
        if (inspection.labels.length > 0) lines.push(`Columns that can color the cells: ${inspection.labels.map((label) => label.name).join(', ')}.`);
        if (skipped.length > 0) lines.push(`Not usable as labels: ${skipped.map((column) => `${column.name} (${column.reason})`).join('; ')}.`);
      } else {
        lines.push('No metadata file: add a CSV with a barcode column to the selection to color the cells by its columns.');
      }
      parts.previewSummary.textContent = lines.join(' ');
      return;
    }

    parts.previewSummary.textContent = `${count(sniffed.nColumns)} columns. The first ${sniffed.rows.length} data lines:`;
    // The table: the header and the first lines, wide tables cut in the middle.
    const { shown, hidden } = previewColumns(sniffed.nColumns);
    const gapAfter = hidden > 0 ? shown.findIndex((column, at) => at > 0 && column !== shown[at - 1] + 1) : -1;
    const row = (cells, tag, gapText) => {
      const tr = element('tr', 'preview-row');
      shown.forEach((column, at) => {
        if (at === gapAfter) tr.append(element(tag, 'preview-gap', gapText));
        const cell = element(tag, 'preview-cell', cells[column] === undefined ? '' : cells[column]);
        if (tag === 'th') cell.scope = 'col';
        tr.append(cell);
      });
      return tr;
    };
    const head = element('thead', 'preview-head');
    head.append(row(sniffed.header, 'th', `... ${count(hidden)} more ...`));
    const body = element('tbody', 'preview-body');
    body.append(...sniffed.rows.map((cells) => row(cells, 'td', '...')));
    parts.previewTable.replaceChildren(head, body);

    // The roles.
    const byColumns = tableControls.orientation.get() === 'cellsAsColumns';
    if (byColumns) {
      parts.roleList.replaceChildren(element('p', 'role-note', `Each column after the first is one cell (${count(Math.max(0, sniffed.nColumns - 1))} cells); each line is one gene or measurement, named by its first field.`));
      return;
    }
    const { columns, unlisted } = editableColumns(sniffed, roles);
    const rows = columns.map((index) => {
      const column = sniffed.columns[index];
      const id = `upload-role-${index}`;
      const label = element('label', 'role-label', column.name);
      label.htmlFor = id;
      const about = column.type === 'text' ? `text, ${count(column.distinct)} different values` : (column.type === 'empty' ? 'empty' : `${column.type === 'integer' ? 'whole numbers' : 'numbers'}`);
      const select = element('select', 'role-select');
      select.id = id;
      for (const { value, label: text } of ROLES) select.append(new Option(text, value, false, roles[index] === value));
      select.addEventListener('change', () => {
        roles[index] = select.value;
        if (!currentLabels().some((candidate) => candidate.name === labelChoice)) {
          const candidates = currentLabels();
          labelChoice = candidates.length > 0 ? candidates[0].name : NO_LABELS;
        }
        render();                                    // rebuilds this list: put the keyboard focus back where it was
        const again = document.getElementById(id);
        if (again) again.focus();
      });
      const item = element('div', 'role');
      item.append(label, element('span', 'role-about', about), select);
      return item;
    });
    if (unlisted > 0) rows.push(element('p', 'role-note', `${count(unlisted)} more columns of numbers: features.`));
    parts.roleList.replaceChildren(...rows);
  }

  // Step 3: one radio button per candidate column, and one for "no labels".
  function renderLabels() {
    const show = Boolean(inspection) && inspection.kind !== 'none';
    parts.labelSection.classList.toggle('is-hidden', !show);
    if (!show) return;
    const candidates = currentLabels();
    if (labelChoice !== NO_LABELS && !candidates.some((candidate) => candidate.name === labelChoice)) labelChoice = NO_LABELS;
    const choices = candidates.map((candidate, at) => {
      const { text, warning } = labelSummary(candidate);
      return labelOption(`upload-label-${at}`, candidate.name, candidate.name, text, warning);
    });

    // "No labels": k-means, with its k.
    const none = labelOption('upload-label-none', NO_LABELS, 'No labels: cluster with k-means', 'The cells are grouped by how close they are; the groups are a first guess, not cell types.', null);
    const kInput = element('input', 'kmeans-input');
    Object.assign(kInput, { id: 'upload-kmeans-k', type: 'number', min: 2, max: 20, step: 1, value: kmeansK });
    kInput.addEventListener('change', () => { kmeansK = Number(kInput.value); });
    const kLabel = element('label', 'kmeans-label', 'Number of groups (k)');
    kLabel.htmlFor = kInput.id;
    const kRow = element('div', 'kmeans');
    kRow.append(kLabel, kInput);
    none.append(kRow);
    parts.labelChoices.replaceChildren(...choices, none);
  }

  // One option of the label picker.
  function labelOption(id, value, title, detail, warning) {
    const input = element('input', 'label-input');
    Object.assign(input, { id, type: 'radio', name: 'upload-label', value, checked: labelChoice === value });
    input.addEventListener('change', () => { labelChoice = value; renderSize(); });
    const label = element('label', 'label-title', title);
    label.htmlFor = id;
    const text = element('p', 'label-detail', detail);
    text.id = `${id}-detail`;
    input.setAttribute('aria-describedby', text.id);
    const option = element('div', 'label-option');
    option.append(input, label, text);
    if (warning) option.append(element('p', 'label-warning', warning));
    return option;
  }

  // Step 4.
  function renderSize() {
    const show = Boolean(inspection) && inspection.kind !== 'none';
    parts.sizeSection.classList.toggle('is-hidden', !show);
    if (!show) return;
    let cells = inspection.cells;
    let exact = inspection.cellsExact;
    if (inspection.sniffed) {
      // The layout decides what a cell is: a line, or a column.
      const byColumns = tableControls.orientation.get() === 'cellsAsColumns';
      cells = byColumns ? roles.filter((role) => role === 'feature').length : inspection.sniffed.estimatedRows;
      exact = byColumns || inspection.sniffed.complete;
    }
    const warning = capWarning(sizeControls.cap.get(), deviceMemory);
    parts.sizeText.textContent = `${capText(cells, sizeControls.cap.get(), exact)}.${warning ? ` ${warning}` : ''}`;
    // Stratifying needs a label column to stratify by. Without one the
    // control shows "uniform"; the visitor's own choice comes back with a label.
    const noLabel = labelChoice === NO_LABELS;
    sizeControls.sampling.disable('stratified', noLabel);
    sizeControls.sampling.set(noLabel ? 'uniform' : sampling);
  }

  // The progress bars: one per phase, added when the phase starts.
  function showProgress(phase, progress) {
    if (phase !== lastPhase) {
      if (lastPhase) bars.get(lastPhase).value = 1;          // the phase before this one is complete
      const id = `upload-progress-${phase.replace(/\s+/g, '-')}`;
      const label = element('label', 'progress-label', PHASE_LABELS[phase]);
      label.htmlFor = id;
      const bar = element('progress', 'progress-bar');
      bar.id = id;
      bar.max = 1;                                           // no value yet: the bar shows "busy"
      const item = element('li', 'progress-item');
      item.append(label, bar);
      parts.progressList.append(item);
      bars.set(phase, bar);
      lastPhase = phase;
    }
    if (progress !== null && progress !== undefined) bars.get(phase).value = progress;
  }

  function finishProgress() {
    if (lastPhase) bars.get(lastPhase).value = 1;
  }

  function showError(message) {
    parts.error.textContent = message || '';
    parts.error.classList.toggle('is-hidden', !message);
  }

  // The links to the sample files.
  function buildSampleLinks() {
    parts.sampleList.replaceChildren(...SAMPLE_FILES.map((group) => {
      const list = element('ul', 'sample-links');
      list.append(...group.files.map((file) => {
        const link = element('a', 'sample-link', file.name);
        link.href = file.url;
        link.download = file.name;
        const item = element('li', 'sample-item');
        item.append(link, file.note ? ` (${file.note})` : '');
        return item;
      }));
      const block = element('div', 'sample-group');
      block.append(element('p', 'sample-title', group.title), list);
      return block;
    }));
  }

  return {
    open() {
      if (!parts.dialog.open) parts.dialog.showModal();
    },
    openWith(chosen) {
      if (!parts.dialog.open) parts.dialog.showModal();
      if (chosen.length > 0) choose(chosen);
    },
  };
}


/**********************************************
 *        Controls, built from data           *
 **********************************************/

// buildControls(configs, container, onChange)
// What it is for: builds one form control per entry of a list such as
//   TABLE_CONTROLS (src/uploadPlan.js) and puts them in `container`.
// Input:  onChange(id) = called when the visitor changes a control.
// Output: { [id]: { get(), set(value), disable(optionValue, off) } }.
//   get/set work in the control's own terms: a string for a select or a
//   choice, true/false for a checkbox, a number for a range or number input.
//   disable() greys out one option of a choice.
function buildControls(configs, container, onChange) {
  const controls = {};
  for (const config of configs) {
    const id = `upload-${config.id}`;
    const row = element('div', 'field');
    const changed = () => onChange(config.id);

    if (config.kind === 'select') {
      const label = element('label', 'field-label', config.label);
      label.htmlFor = id;
      const select = element('select', 'field-select');
      select.id = id;
      for (const option of config.options) select.append(new Option(option.label, option.value));
      select.addEventListener('change', changed);
      row.append(label, select);
      controls[config.id] = { get: () => select.value, set: (value) => { select.value = value; } };
    } else if (config.kind === 'checkbox') {
      const input = element('input', 'field-checkbox');
      Object.assign(input, { id, type: 'checkbox' });
      input.addEventListener('change', changed);
      const label = element('label', 'field-label');
      label.append(input, config.label);              // the box inside its label: clicking the text ticks it
      row.append(label);
      controls[config.id] = { get: () => input.checked, set: (value) => { input.checked = Boolean(value); } };
    } else if (config.kind === 'choice') {
      // Radio buttons in a fieldset, whose legend names the group.
      const group = element('fieldset', 'field-choice');
      group.append(element('legend', 'field-label', config.label));
      const inputs = config.options.map((option) => {
        const input = element('input', 'field-radio');
        Object.assign(input, { id: `${id}-${option.value}`, type: 'radio', name: id, value: option.value });
        input.addEventListener('change', changed);
        const label = element('label', 'field-option');
        label.append(input, option.label);
        group.append(label);
        return input;
      });
      row.append(group);
      controls[config.id] = {
        get: () => (inputs.find((input) => input.checked) || inputs[0]).value,
        set: (value) => { for (const input of inputs) input.checked = input.value === value; },
        disable(value, off) { inputs.find((candidate) => candidate.value === value).disabled = off; },
      };
    } else {
      // 'range' and 'number': a number, with the current value of a range shown next to it.
      const label = element('label', 'field-label', config.label);
      label.htmlFor = id;
      const input = element('input', config.kind === 'range' ? 'slider-input' : 'field-number');
      Object.assign(input, { id, type: config.kind, min: config.min, max: config.max, step: config.step });
      const output = config.kind === 'range' ? element('output', 'slider-value') : null;
      if (output) output.htmlFor = id;
      const show = () => { if (output) output.textContent = Number(input.value).toLocaleString('en-US'); };
      input.addEventListener('input', () => { show(); changed(); });
      const header = element('div', 'slider-header');
      header.append(label, ...(output ? [output] : []));
      row.append(header, input);
      controls[config.id] = { get: () => Number(input.value), set: (value) => { input.value = value; show(); } };
    }
    if (config.hint) {
      const hint = element('p', 'field-hint', config.hint);
      row.append(hint);
    }
    container.append(row);
  }
  return controls;
}

// A new element with a class and, optionally, text.
function element(tag, className, text = '') {
  const node = document.createElement(tag);
  node.className = className;
  node.textContent = text;
  return node;
}
