/*
  main.js - wires everything together: creates the 3D scene, loads the graph and the
  list of saved runs, connects the chat to the replay, and shows the info card when a
  node is clicked.
*/
import * as scene from './scene.js';
import * as chat from './chat.js';
import { playLog, setStatus, clearReplay } from './replay.js';

// Sensible "Ask about this" questions, one per node type (the tool has no subject query).
const ASK_TEMPLATES = {
  course: (name) => `What do I need to learn before ${name}?`,
  topic: (name) => `Which resources teach ${name}?`,
  resource: (name) => `How can I use ${name} to study?`,
};

const infoCardEl = document.getElementById('info-card');
const runSelectEl = document.getElementById('run-select');
let savedRuns = [];

const hasWebGL = scene.initScene(document.getElementById('scene'), { onNodeClick: showInfoCard });
if (!hasWebGL) {
  document.body.classList.add('no-webgl');
  document.getElementById('no-webgl-note').hidden = false;
}

/** Without WebGL there is nothing to animate, so the replay finishes at once. */
function replay(log, doneText) {
  return hasWebGL ? playLog(log, doneText) : Promise.resolve();
}

chat.initChat({
  onThinking(on) {
    if (hasWebGL) scene.setThinking(on);
    if (on && hasWebGL) clearReplay();  // a new question: remove the previous results and glow
    if (on) setStatus('Thinking…');
  },
  onError(message) {
    setStatus(`Error: ${message}`, true);
  },
  replay: (log) => replay(log, 'Answer ready'),
});

document.getElementById('new-chat').addEventListener('click', async () => {
  showInfoCard(null);
  if (hasWebGL) clearReplay();
  await chat.newChat();
  setStatus('New chat started.');
});

runSelectEl.addEventListener('change', () => {
  const name = runSelectEl.value;
  runSelectEl.value = '';  // back to "Replay saved run…" so the same run can be chosen again
  if (name) playSavedRun(name);
});

async function getJson(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url} answered ${response.status}`);
  return response.json();
}

async function loadGraph() {
  try {
    scene.loadGraph(await getJson('/api/graph'));
  } catch (error) {
    setStatus(`Could not load the knowledge graph: ${error.message}`, true);
  }
}

async function loadRuns() {
  try {
    savedRuns = await getJson('/api/runs');
  } catch (error) {
    setStatus(`Could not load the saved runs: ${error.message}`, true);
    return;
  }
  for (const run of savedRuns) {
    const option = document.createElement('option');
    option.value = run.name;
    option.textContent = run.title;
    runSelectEl.appendChild(option);
  }
}

/** Replay a saved scenario from logs/test_runs/ (works without any API key). */
async function playSavedRun(name) {
  const run = savedRuns.find((item) => item.name === name);
  try {
    const log = await getJson(`/api/runs/${encodeURIComponent(name)}`);
    const question = run.question ? `Question: ${run.question}` : '';
    chat.addSystemNote(`Saved run · ${run.title}`, question, log);
    await replay(log, 'Saved run finished');
  } catch (error) {
    setStatus(`Could not load the saved run: ${error.message}`, true);
  }
}

// ---------------------------------------------------------------------------------------
// Info card (click on a node). Built with textContent so no text from data runs as HTML.
// ---------------------------------------------------------------------------------------
function addField(list, name, value) {
  if (value === undefined || value === null || value === '') return;
  const term = document.createElement('dt');
  term.textContent = name;
  const description = document.createElement('dd');
  if (value instanceof Node) description.appendChild(value);
  else description.textContent = value;
  list.append(term, description);
}

function makeLink(url) {
  if (!/^https?:\/\//.test(url)) return url;  // only real web links become clickable
  const link = document.createElement('a');
  link.href = url;
  link.target = '_blank';
  link.rel = 'noopener noreferrer';
  link.textContent = url;
  return link;
}

function showInfoCard(node) {
  if (!node) {
    infoCardEl.hidden = true;
    return;
  }
  infoCardEl.replaceChildren();
  const type = document.createElement('div');
  type.className = 'type';
  type.style.color = `var(--${node.type})`;
  type.textContent = node.type;
  const title = document.createElement('h3');
  title.textContent = node.label;

  const fields = document.createElement('dl');
  addField(fields, 'Code', node.code);
  addField(fields, 'Level', node.level);
  addField(fields, 'Credits', node.credits);
  addField(fields, 'Subject', node.subject);
  addField(fields, 'Course', node.course);
  addField(fields, 'About', node.description);
  addField(fields, 'Kind', node.resource_type);
  addField(fields, 'Teaches', node.topics ? node.topics.join(', ') : '');
  if (node.url) addField(fields, 'URL', makeLink(node.url));

  const buttons = document.createElement('div');
  buttons.className = 'card-buttons';
  const template = ASK_TEMPLATES[node.type];
  if (template) {
    const ask = document.createElement('button');
    ask.type = 'button';
    ask.textContent = 'Ask about this';
    ask.addEventListener('click', () => chat.fillInput(template(node.label)));  // fills, never sends
    buttons.appendChild(ask);
  }
  const close = document.createElement('button');
  close.type = 'button';
  close.textContent = 'Close';
  close.addEventListener('click', () => showInfoCard(null));
  buttons.appendChild(close);

  infoCardEl.append(type, title, fields, buttons);
  infoCardEl.hidden = false;
}

if (hasWebGL) loadGraph();
loadRuns();
