/*
  replay.js - turns an agent `log` (one entry per tool call) into a timed sequence of
  scene animations and HUD updates: iteration tracker, status line, speed selector, the
  "step card" (the current tool call, in HTML so the camera can never hide it) and the
  "Results" summary that stays visible after the replay.
  It also formats one log entry as a short line of text, used by the chat's "Agent trace".
*/
import * as scene from './scene.js';

const STEP_HOLD_MS = 3000;  // each tool call stays on screen at least this long (at 1x speed)
const MAX_ITERATIONS = 5;   // same as MAX_ITERATIONS in agent/graph.py
const MAX_TEXT = 48;        // shorten long inputs in the status line
const TOOL_KIND = {
  predict_performance: 'ML',
  search_study_resources: 'Vector DB',
  query_learning_graph: 'Graph DB',
};

const statusEl = document.getElementById('status');
const slotEls = [...document.querySelectorAll('#slots .slot')];
const limitBadgeEl = document.getElementById('limit-badge');
const speedEl = document.getElementById('speed');
const panelEl = document.getElementById('step-panel');

let speed = 1;  // playback speed chosen in the HUD: 0.5, 1 or 2
// Each replay gets a number. Starting a new replay makes the older one stop at its next step.
let latestReplay = 0;

speedEl.addEventListener('change', () => {
  speed = Number(speedEl.value);
  scene.setPlaybackSpeed(speed);
});

// ---------------------------------------------------------------------------------------
// HUD: status line and iteration tracker
// ---------------------------------------------------------------------------------------
export function setStatus(text, isError = false) {
  statusEl.textContent = text;
  statusEl.classList.toggle('error', isError);
}

function resetHud() {
  slotEls.forEach((slot) => slot.classList.remove('done', 'active'));
  limitBadgeEl.hidden = true;
}

/** Slots before the current iteration are "done", the current one is "active". */
function markIteration(iteration) {
  slotEls.forEach((slot, index) => {
    slot.classList.toggle('done', index < iteration - 1);
    slot.classList.toggle('active', index === iteration - 1);
  });
}

/** Stop any running replay and clear the scene, the HUD and the results panel
    (called when a new question is sent, and by "New chat"). */
export function clearReplay() {
  latestReplay++;
  scene.clearEffects();
  scene.setActiveTool(null);
  resetHud();
  panelEl.hidden = true;
}

// ---------------------------------------------------------------------------------------
// Text for one log entry, e.g.  query_learning_graph(prerequisites, "Calculus I") → 3 results
// ---------------------------------------------------------------------------------------
function shorten(text, length = MAX_TEXT) {
  const value = String(text);
  return value.length > length ? value.slice(0, length - 1) + '…' : value;
}

/** tool_output is normally an object; accept JSON text too, just in case. */
function outputOf(entry) {
  const output = entry.tool_output;
  if (typeof output !== 'string') return output || {};
  try {
    return JSON.parse(output);
  } catch {
    return {};
  }
}

function shortInput(action, input) {
  if (!input || typeof input !== 'object') return '';
  if (action === 'query_learning_graph') return `${input.query_type}, "${input.name}"`;
  if (action === 'search_study_resources') return `"${shorten(input.query, 36)}"`;
  const pairs = Object.entries(input).map(([key, value]) => `${key}=${value}`);
  return shorten(pairs.join(', '));
}

function resultSummary(action, output) {
  if (output.status === 'error') return `${output.error_type}: ${output.message}`;
  if (output.status !== 'success') return 'no result';
  if (action === 'predict_performance') return `${output.predicted_score} / 100`;
  const count = (output.results || []).length;
  if (action === 'search_study_resources' && count === 0) return 'nothing relevant found';
  return count === 1 ? '1 result' : `${count} results`;
}

/** One readable line for a log entry, plus whether the tool call failed. */
export function describeStep(entry) {
  const output = outputOf(entry);
  return {
    text: `${entry.action}(${shortInput(entry.action, entry.tool_input)}) → ${resultSummary(entry.action, output)}`,
    isError: output.status !== 'success',
  };
}

/** The key result of a call as a list of short lines (shown in the step card and summary). */
function resultLines(entry) {
  const output = outputOf(entry);
  if (output.status !== 'success') return [resultSummary(entry.action, output)];
  if (entry.action === 'predict_performance') return [`${output.predicted_score} / 100`];
  const results = output.results || [];
  if (results.length === 0) {
    return [entry.action === 'search_study_resources' ? 'nothing relevant found' : 'no results'];
  }
  if (entry.action === 'search_study_resources') {
    return results.map((r) => `${r.source} · ${typeof r.score === 'number' ? r.score.toFixed(2) : '?'}`);
  }
  return results.map(String);  // graph results are names (or "Title (type) - url")
}

// ---------------------------------------------------------------------------------------
// Step card and Results summary (both in #step-panel). Built with textContent only.
// ---------------------------------------------------------------------------------------
function makeElement(tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
}

/** The card for the tool call being played: iteration, tool, input and its key result. */
function showStepCard(entry, stepNumber, stepCount) {
  const failed = describeStep(entry).isError;
  const head = makeElement('div', 'step-head');
  head.append(
    makeElement('span', 'step-iteration', `Iteration ${entry.iteration}`),
    makeElement('span', 'step-count', `step ${stepNumber} of ${stepCount}`),
  );
  const tool = makeElement('div', `step-tool tool-${entry.action}`, entry.action);
  tool.appendChild(makeElement('small', '', TOOL_KIND[entry.action] || ''));
  const input = makeElement('div', 'step-input', `input: ${shortInput(entry.action, entry.tool_input)}`);

  const lines = resultLines(entry);
  let result;
  if (failed) {
    result = makeElement('div', 'step-error', lines[0]);
  } else if (entry.action === 'predict_performance') {
    result = makeElement('div', 'step-score', lines[0]);
  } else {
    result = makeElement('ul', 'step-results');
    lines.forEach((line) => result.appendChild(makeElement('li', '', line)));
  }
  panelEl.replaceChildren(head, tool, input, result);
  panelEl.classList.remove('summary');
  panelEl.hidden = false;
}

/** After the replay: one line per tool call. Stays until the next question. */
function showSummary(log) {
  const title = makeElement('div', 'step-head');
  title.appendChild(makeElement('span', 'step-iteration', 'Results'));
  const list = makeElement('ol', 'summary-list');
  if (log.length === 0) list.appendChild(makeElement('li', '', 'No tools needed'));
  for (const entry of log) {
    const item = makeElement('li', describeStep(entry).isError ? 'error-text' : '');
    item.append(
      makeElement('span', 'summary-iteration', `[${entry.iteration}] `),
      makeElement('span', `summary-tool tool-${entry.action}`, entry.action),
      document.createTextNode(` → ${resultLines(entry).join(', ')}`),
    );
    list.appendChild(item);
  }
  panelEl.replaceChildren(title, list);
  panelEl.classList.add('summary');
  panelEl.hidden = false;
}

// ---------------------------------------------------------------------------------------
// Playing a log
// ---------------------------------------------------------------------------------------
function wait(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/** The animation for one tool call: camera home (so the tools are in view), beam to the tool,
    then what the tool found. `holdMs` = how long the cards / score stay visible. */
async function playStep(entry, holdMs) {
  const output = outputOf(entry);
  const failed = output.status !== 'success';
  await scene.returnCamera();
  await scene.fireTool(entry.action, failed);
  if (failed) return;
  if (entry.action === 'query_learning_graph') await scene.showGraphQuery(output.name, output.results || []);
  if (entry.action === 'search_study_resources') scene.showSearchCards(output.results || [], holdMs);
  if (entry.action === 'predict_performance') await scene.showScore(output.predicted_score, holdMs);
}

/**
 * Play a whole log, one tool call after the other. Each call stays at least
 * STEP_HOLD_MS / speed on screen. `doneText` is shown in the status line at the end.
 */
export async function playLog(log, doneText = 'Answer ready') {
  clearReplay();
  const thisReplay = latestReplay;
  if (!log || log.length === 0) {
    setStatus('No tools needed');
    showSummary([]);
    return;
  }
  let lastError = null;  // kept so the error is still visible after the replay ends
  for (const [index, entry] of log.entries()) {
    if (thisReplay !== latestReplay) return;  // a newer replay started: stop this one
    const step = describeStep(entry);
    if (step.isError) lastError = step.text;
    markIteration(entry.iteration);
    setStatus(`Iteration ${entry.iteration} · ${step.text}`, step.isError);
    showStepCard(entry, index + 1, log.length);
    scene.setActiveTool(entry.action);
    const holdMs = STEP_HOLD_MS / speed;
    await Promise.all([playStep(entry, holdMs), wait(holdMs)]);
  }
  if (thisReplay !== latestReplay) return;
  scene.setActiveTool(null);
  const lastIteration = log[log.length - 1].iteration;
  if (lastIteration >= MAX_ITERATIONS) limitBadgeEl.hidden = false;
  slotEls.forEach((slot, index) => {
    slot.classList.toggle('done', index < lastIteration);
    slot.classList.remove('active');
  });
  await scene.returnCamera();
  showSummary(log);  // stays, and the lit graph nodes keep glowing, until the next question
  if (lastError) setStatus(`${doneText} · last error: ${lastError}`, true);
  else setStatus(doneText);
}
