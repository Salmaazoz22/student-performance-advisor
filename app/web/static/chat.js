/*
  chat.js - the chat panel: message bubbles, example questions, sending a question to
  POST /api/chat, showing the answer (with a short typing effect), the "Replay" button
  and the collapsible "Agent trace" under every answer.
*/
import { marked } from 'marked';
import DOMPurify from 'dompurify';
import { describeStep } from './replay.js';

const EXAMPLES = [
  'What do I need to learn before Calculus I?',
  'What are good techniques to prepare for a math exam?',
  'I study 20 hours a week, attend 85% of classes, scored 70 last time, have 1 tutoring session a month, sleep 7 hours and my motivation is medium. What score should I expect?',
];
const TYPING_MS_PER_CHAR = 6;
const MAX_TYPING_MS = 1500;
const REDUCED_MOTION = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const ERROR_HINT = 'Hint: check your .env (API key), your internet connection, and that AuraDB is running.';

const messagesEl = document.getElementById('messages');
const examplesEl = document.getElementById('examples');
const formEl = document.getElementById('chat-form');
const inputEl = document.getElementById('chat-input');
const sendEl = document.getElementById('send');

let sessionId = makeSessionId();
let busy = false;
let handlers = null;  // { onThinking(on), onError(message), replay(log) } given by main.js

/** A random id for this chat. The server keeps the chat history under this id. */
function makeSessionId() {
  if (window.crypto && crypto.randomUUID) return crypto.randomUUID();
  return Date.now().toString(36) + Math.random().toString(36).slice(2);
}

export function initChat(callbacks) {
  handlers = callbacks;
  formEl.addEventListener('submit', (event) => {
    event.preventDefault();  // stop the browser from reloading the page
    send();
  });
  inputEl.addEventListener('keydown', (event) => {
    if (event.key === 'Enter' && !event.shiftKey) {  // Enter sends, Shift+Enter = new line
      event.preventDefault();
      send();
    }
  });
  showExamples();
}

/** Put a question in the input box without sending it (used by the examples and the info card). */
export function fillInput(text) {
  inputEl.value = text;
  inputEl.focus();
}

/** "New chat": a new session id, an empty panel, and the server forgets the old history. */
export async function newChat() {
  const oldId = sessionId;
  sessionId = makeSessionId();
  messagesEl.replaceChildren();
  showExamples();
  try {
    await postJson('/api/reset', { session_id: oldId });
  } catch {
    // Not important: the new session id already starts with an empty history.
  }
}

function showExamples() {
  examplesEl.replaceChildren();
  for (const question of EXAMPLES) {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = question;
    button.addEventListener('click', () => fillInput(question));
    examplesEl.appendChild(button);
  }
}

async function postJson(url, body) {
  const response = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = typeof data.detail === 'string' ? data.detail : `Server error ${response.status}`;
    throw new Error(detail);
  }
  return data;
}

// ---------------------------------------------------------------------------------------
// Sending a question
// ---------------------------------------------------------------------------------------
async function send() {
  const question = inputEl.value.trim();
  if (!question || busy) return;
  inputEl.value = '';
  examplesEl.replaceChildren();
  addBubble('student', question);
  setBusy(true);
  const waiting = addBubble('system', 'The advisor is thinking');
  waiting.classList.add('thinking-dots');
  handlers.onThinking(true);
  try {
    const result = await postJson('/api/chat', { session_id: sessionId, message: question });
    waiting.remove();
    handlers.onThinking(false);
    await handlers.replay(result.log);  // first the 3D replay of what the agent did...
    await addAnswer(result);            // ...then the answer
  } catch (error) {
    waiting.remove();
    handlers.onThinking(false);
    handlers.onError(error.message);
    const bubble = addBubble('system', `${error.message}\n${ERROR_HINT}`);
    bubble.classList.add('error');
    bubble.style.whiteSpace = 'pre-wrap';
  } finally {
    setBusy(false);
  }
}

function setBusy(on) {
  busy = on;
  sendEl.disabled = on;
}

// ---------------------------------------------------------------------------------------
// Rendering messages
// ---------------------------------------------------------------------------------------
/** Add a bubble. Text is set with textContent, so it can never run as HTML. */
function addBubble(kind, text) {
  const bubble = document.createElement('div');
  bubble.className = `bubble ${kind}`;
  if (kind === 'advisor') {
    const role = document.createElement('span');
    role.className = 'role';
    role.textContent = 'Advisor';
    bubble.appendChild(role);
  }
  const body = document.createElement('div');
  body.textContent = text;
  bubble.appendChild(body);
  messagesEl.appendChild(bubble);
  scrollDown();
  return bubble;
}

function scrollDown() {
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

/** Markdown -> HTML, then DOMPurify removes anything dangerous (scripts, onclick=...). */
function renderMarkdown(text) {
  return DOMPurify.sanitize(marked.parse(text));
}

async function addAnswer({ answer, iterations, log }) {
  const bubble = addBubble('advisor', '');
  const body = bubble.lastChild;
  await typeText(body, answer);
  body.innerHTML = renderMarkdown(answer);  // after typing, show the formatted version
  bubble.appendChild(makeTrace(log, iterations));
  scrollDown();
}

/** Show the text a few characters at a time (plain text; the markdown is rendered after). */
function typeText(element, text) {
  if (REDUCED_MOTION) return Promise.resolve();
  const duration = Math.min(MAX_TYPING_MS, text.length * TYPING_MS_PER_CHAR);
  const start = performance.now();
  return new Promise((resolve) => {
    function step(now) {
      const shown = Math.ceil(text.length * Math.min(1, (now - start) / duration));
      element.textContent = text.slice(0, shown);
      scrollDown();
      if (shown < text.length) requestAnimationFrame(step);
      else resolve();
    }
    requestAnimationFrame(step);
  });
}

/** The "Replay" button + the collapsible "Agent trace" (one line per tool call). */
function makeTrace(log, iterations) {
  const box = document.createElement('div');
  const tools = document.createElement('div');
  tools.className = 'answer-tools';
  const replayButton = document.createElement('button');
  replayButton.type = 'button';
  replayButton.textContent = '↻ Replay';
  replayButton.addEventListener('click', () => handlers.replay(log));
  tools.appendChild(replayButton);
  box.appendChild(tools);

  const details = document.createElement('details');
  details.className = 'trace';
  const summary = document.createElement('summary');
  const calls = log.length === 1 ? '1 tool call' : `${log.length} tool calls`;
  summary.textContent = iterations === null
    ? `Agent trace · ${calls}`
    : `Agent trace · ${iterations} iteration(s), ${calls}`;
  details.appendChild(summary);
  const list = document.createElement('ol');
  for (const entry of log) {
    const step = describeStep(entry);
    const item = document.createElement('li');
    item.textContent = `[${entry.iteration}] ${step.text}`;
    if (step.isError) item.classList.add('error-text');
    list.appendChild(item);
  }
  if (log.length === 0) list.textContent = 'No tools were used.';
  details.appendChild(list);
  box.appendChild(details);
  return box;
}

/** A system note, e.g. which saved run is being replayed. With a log it also gets a trace. */
export function addSystemNote(title, detail = '', log = null) {
  const bubble = addBubble('system', title);
  bubble.firstChild.style.fontWeight = '600';
  if (detail) {
    const extra = document.createElement('div');
    extra.textContent = detail;
    bubble.appendChild(extra);
  }
  if (log) bubble.appendChild(makeTrace(log, null));
  examplesEl.replaceChildren();
  scrollDown();
}
