/*
  scene.js - everything Three.js: scene, camera, renderer, the knowledge graph, the agent
  core, the three tool satellites, the replay effects (beams, glows, cards, score gauge)
  and the animation loop. Other files only call the functions marked "export".
*/
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { CSS2DRenderer, CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';

// ---------------------------------------------------------------------------------------
// Constants (the same colours as style.css)
// ---------------------------------------------------------------------------------------
export const REDUCED_MOTION = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
// Reduced motion makes the MOVEMENTS shorter. How long a result stays on screen is decided
// by replay.js and is never shortened, so it can always be read.
const MOTION_FACTOR = REDUCED_MOTION ? 0.5 : 1;

const COLORS = {
  background: 0x04060f, stars: 0x8899cc, core: 0x7c9cff, error: 0xff4d5e,
  subject: 0xffb347, course: 0x4fd1ff, topic: 0xa98bff, resource: 0x86efac,
};
// One colour, one shape and one starting angle on the orbit per tool.
const TOOLS = {
  predict_performance:    { color: 0xff5c8a, kind: 'ML',        angle: 0 },
  search_study_resources: { color: 0xffe066, kind: 'Vector DB', angle: (2 * Math.PI) / 3 },
  query_learning_graph:   { color: 0xe8f0ff, kind: 'Graph DB',  angle: (4 * Math.PI) / 3 },
};
const NODE_RADIUS = { subject: 3.2, course: 2.2, topic: 1.3, resource: 0.9 };
const ALWAYS_LABELED = new Set(['subject', 'course']);
// Structure links are dim; "what comes before what" links are clearer.
const LINK_STYLE = {
  BELONGS_TO:       { color: COLORS.subject,  opacity: 0.12 },
  TEACHES:          { color: COLORS.resource, opacity: 0.12 },
  COVERS:           { color: COLORS.course,   opacity: 0.2 },
  REQUIRES:         { color: COLORS.topic,    opacity: 0.45 },
  HAS_PREREQUISITE: { color: COLORS.course,   opacity: 0.6 },
};
const GLOW = { base: 0.5, hover: 1.1, lit: 1.6 };  // emissiveIntensity of a node
const LAYOUT = {
  subjectRadius: 60,     // ring of subjects around the core
  courseRadius: 92,      // ring of courses
  courseSpread: 0.38,    // angle (radians) between two courses of the same subject
  topicStep: 22,         // topics are this much further out than their course/subject
  topicHeight: 9,        // vertical gap between topics of the same parent
  resourceStep: 16,      // resources are this much further out than their topic
  resourceSpread: 0.07,  // angle between two resources next to the same topic
};
const CORE_RADIUS = 6;
// Small enough that the tools stay well inside the ring of subjects, so labels do not collide.
const SATELLITE_ORBIT = 17;
// A tool's label goes on the side away from the core (above it when the tool is higher on the
// screen than the core, below it otherwise), so it never covers the core or its neighbours.
const LABEL_ABOVE = 1.6;
const LABEL_BELOW = -0.6;
const POPUP_Z_INDEX = 100000;  // cards and the score gauge are drawn above every label
const SATELLITE_SPEED = 0.15;  // radians per second
const CAMERA_START = new THREE.Vector3(0, 90, 185);
const CHAT_PANEL_WIDTH = 420;  // same as --chat-width in style.css
const NARROW_SCREEN = 900;     // below this width the chat is under the scene (style.css)
const TIMING = { beam: 700, flare: 1000, camera: 900, score: 1400, fade: 800 };  // milliseconds at 1x

// ---------------------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------------------
let renderer, labelRenderer, composer, bloomPass, scene, camera, controls, container;
let core, coreShell;
let thinking = false;
let corePhase = 0;
let cameraMoving = false;
let cameraHome = null;  // where the camera was before the replay moved it
let playbackSpeed = 1;  // 0.5, 1 or 2: chosen in the HUD
const popups = [];      // HTML cards / gauges shown next to a tool: { toolName, object }
const projected = new THREE.Vector3();  // reused every frame to find screen positions
const timer = new THREE.Timer();
const satellites = {};       // tool name -> { group, mesh }
const nodes = new Map();     // node id -> { data, mesh, label, neighbors: Set of ids }
let nodeMeshes = [];         // the meshes the raycaster can hit
let hoveredId = null;
const litIds = new Set();    // nodes lit by the replay
const effects = new THREE.Group();  // beams and pulses of the current replay
const tweens = [];           // running animations (see tween())

// ---------------------------------------------------------------------------------------
// Setup
// ---------------------------------------------------------------------------------------
/** Create everything. Returns false when WebGL is unavailable (the page then shows only the chat). */
export function initScene(element, { onNodeClick }) {
  container = element;
  try {
    renderer = new THREE.WebGLRenderer({ antialias: true });
  } catch (error) {
    console.warn('WebGL unavailable:', error);
    return false;
  }
  const { width, height } = containerSize();
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(width, height);
  container.appendChild(renderer.domElement);

  // A second, HTML "renderer" on top of the canvas for the text labels.
  labelRenderer = new CSS2DRenderer();
  labelRenderer.setSize(width, height);
  Object.assign(labelRenderer.domElement.style, { position: 'absolute', top: '0', pointerEvents: 'none' });
  container.appendChild(labelRenderer.domElement);

  scene = new THREE.Scene();
  scene.background = new THREE.Color(COLORS.background);
  scene.fog = new THREE.FogExp2(COLORS.background, 0.0018);
  camera = new THREE.PerspectiveCamera(55, width / height, 0.1, 3000);
  camera.position.copy(CAMERA_START);
  centerViewBesideChat(width, height);

  scene.add(new THREE.AmbientLight(0xffffff, 0.5));
  const keyLight = new THREE.DirectionalLight(0xffffff, 1.2);
  keyLight.position.set(50, 100, 80);
  scene.add(keyLight);
  scene.add(effects);

  // Post-processing: draw the scene, add a soft glow (bloom) around bright pixels, output.
  composer = new EffectComposer(renderer);
  composer.addPass(new RenderPass(scene, camera));
  bloomPass = new UnrealBloomPass(new THREE.Vector2(width, height), 0.9, 0.5, 0.2);
  composer.addPass(bloomPass);
  composer.addPass(new OutputPass());

  controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.autoRotate = !REDUCED_MOTION;
  controls.autoRotateSpeed = 0.35;
  controls.maxDistance = 600;
  controls.addEventListener('start', () => { controls.autoRotate = false; });         // user drags
  controls.addEventListener('end', () => { controls.autoRotate = !REDUCED_MOTION; });  // user lets go

  addStars();
  addCore();
  addSatellites();
  listenToPointer(onNodeClick);
  window.addEventListener('resize', onResize);
  renderer.setAnimationLoop(animate);
  return true;
}

function containerSize() {
  return { width: container.clientWidth, height: container.clientHeight };
}

/** The chat panel covers the left of the canvas, so shift the picture right by half the
    panel's width: the core then appears in the middle of the part you can see. */
function centerViewBesideChat(width, height) {
  const shift = width > NARROW_SCREEN ? CHAT_PANEL_WIDTH / 2 : 0;
  camera.setViewOffset(width, height, -shift, 0, width, height);
}

function onResize() {
  const { width, height } = containerSize();
  camera.aspect = width / height;
  centerViewBesideChat(width, height);  // also updates the projection matrix
  renderer.setSize(width, height);
  labelRenderer.setSize(width, height);
  composer.setSize(width, height);
  bloomPass.resolution.set(width, height);
}

/** A faint star field. Points on spheres spread with the golden angle: even and deterministic. */
function addStars() {
  const count = 1500;
  const goldenAngle = Math.PI * (3 - Math.sqrt(5));
  const positions = [];
  for (let i = 0; i < count; i++) {
    const y = 1 - (2 * (i + 0.5)) / count;        // from top (1) to bottom (-1)
    const ringRadius = Math.sqrt(1 - y * y);
    const distance = 700 + (i % 7) * 40;          // a few layers so it is not one flat shell
    positions.push(Math.cos(i * goldenAngle) * ringRadius * distance, y * distance,
                   Math.sin(i * goldenAngle) * ringRadius * distance);
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  const material = new THREE.PointsMaterial({ color: COLORS.stars, size: 1.6, transparent: true, opacity: 0.7, fog: false });
  scene.add(new THREE.Points(geometry, material));
}

/** The agent itself: a glowing icosahedron inside a wireframe shell. */
function addCore() {
  core = new THREE.Mesh(
    new THREE.IcosahedronGeometry(CORE_RADIUS, 1),
    new THREE.MeshStandardMaterial({ color: COLORS.core, emissive: COLORS.core, emissiveIntensity: 0.8, flatShading: true }),
  );
  coreShell = new THREE.Mesh(
    new THREE.IcosahedronGeometry(CORE_RADIUS * 1.6, 1),
    new THREE.MeshBasicMaterial({ color: COLORS.core, wireframe: true, transparent: true, opacity: 0.18 }),
  );
  scene.add(core, coreShell);  // no label on the core: the legend explains it (no overlap)
}

/** The three tools: a different shape and colour each, on one orbit around the core. */
function addSatellites() {
  const shapes = {
    predict_performance: new THREE.OctahedronGeometry(2.2),
    search_study_resources: new THREE.TorusGeometry(1.7, 0.55, 12, 32),
    query_learning_graph: new THREE.DodecahedronGeometry(2),
  };
  for (const [name, tool] of Object.entries(TOOLS)) {
    const mesh = new THREE.Mesh(shapes[name], new THREE.MeshStandardMaterial({
      color: tool.color, emissive: tool.color, emissiveIntensity: 0.8, flatShading: true,
    }));
    const group = new THREE.Group();  // the group moves on the orbit, the mesh spins inside it
    group.add(mesh);
    const label = makeLabel(`<b>${tool.kind}</b><small>${name}</small>`, 'tool-label', LABEL_ABOVE);
    label.element.style.color = toCss(tool.color);
    group.add(label);
    scene.add(group);
    satellites[name] = { group, mesh, label };
  }
  // A thin circle that shows the orbit.
  const orbitPoints = new THREE.EllipseCurve(0, 0, SATELLITE_ORBIT, SATELLITE_ORBIT).getPoints(96);
  const orbit = new THREE.LineLoop(
    new THREE.BufferGeometry().setFromPoints(orbitPoints),
    new THREE.LineBasicMaterial({ color: COLORS.core, transparent: true, opacity: 0.2 }),
  );
  orbit.rotation.x = Math.PI / 2;  // the curve is drawn in the XY plane; lay it flat
  scene.add(orbit);
}

/** An HTML label that follows a 3D object. `anchorY` moves it up or down: 0.5 = centred on the
    object, 1 = just above it, larger = higher, negative = below. (CSS2DRenderer sets the
    element's CSS transform itself, so we cannot move it with CSS.) Only our own constant
    text goes into innerHTML; names from the data are set with textContent. */
function makeLabel(html, className, anchorY) {
  const div = document.createElement('div');
  div.className = className;
  div.innerHTML = html;
  const label = new CSS2DObject(div);
  label.center.set(0.5, anchorY);
  return label;
}

function toCss(hex) {
  return '#' + hex.toString(16).padStart(6, '0');
}

// ---------------------------------------------------------------------------------------
// Knowledge graph
// ---------------------------------------------------------------------------------------
/** Spread `count` items around 0: 3 items -> -1, 0, 1; 2 items -> -0.5, 0.5. */
function centered(index, count) {
  return index - (count - 1) / 2;
}

/** Turn (distance from the centre, angle around it, height) into an x, y, z position. */
function polarToVector({ radius, angle, height }) {
  return new THREE.Vector3(radius * Math.cos(angle), height, radius * Math.sin(angle));
}

/*
  The layout formula (no randomness, no physics). Every node gets a polar place
  { radius, angle, height } around the core:
    subject i of N:  radius 60, angle = i * 360°/N, height 0          (an even ring)
    course j of k:   radius 92, angle = subject angle + centered(j, k) * 0.38, height 0
    topic m of n:    radius = parent radius + 22, angle = parent angle,
                     height = centered(m, n) * 9                        (a small column)
                     (parent = the topic's first course, or its subject if it has none)
    resource q of c: radius = topic radius + 16, angle = topic angle + centered(q, c) * 0.07,
                     height = topic height  (topic = the first topic the resource teaches)
  "of k / of n / of c" counts the siblings that share the same parent, so siblings sit
  side by side and never on top of each other.
*/
function computeLayout(graphNodes) {
  const place = new Map();
  const ofType = (type) => graphNodes.filter((node) => node.type === type);

  const subjects = ofType('subject');
  subjects.forEach((subject, i) => {
    place.set(subject.id, { radius: LAYOUT.subjectRadius, angle: (i * 2 * Math.PI) / subjects.length, height: 0 });
  });

  placeChildren(place, ofType('course'), (course) => course.subject, (parent, j, k) => ({
    radius: LAYOUT.courseRadius, angle: parent.angle + centered(j, k) * LAYOUT.courseSpread, height: 0,
  }));
  placeChildren(place, ofType('topic'), (topic) => topic.course || topic.subject, (parent, m, n) => ({
    radius: parent.radius + LAYOUT.topicStep, angle: parent.angle, height: centered(m, n) * LAYOUT.topicHeight,
  }));
  placeChildren(place, ofType('resource'), (resource) => resource.topics[0], (parent, q, c) => ({
    radius: parent.radius + LAYOUT.resourceStep, angle: parent.angle + centered(q, c) * LAYOUT.resourceSpread,
    height: parent.height,
  }));
  return place;
}

/** Group `children` by their parent id, then give child i of n the place makePlace(parent, i, n). */
function placeChildren(place, children, parentIdOf, makePlace) {
  const byParent = new Map();
  for (const child of children) {
    const parentId = parentIdOf(child);
    if (!byParent.has(parentId)) byParent.set(parentId, []);
    byParent.get(parentId).push(child);
  }
  for (const [parentId, siblings] of byParent) {
    const parent = place.get(parentId);
    siblings.forEach((child, i) => place.set(child.id, makePlace(parent, i, siblings.length)));
  }
}

/** Draw the graph from /api/graph: one sphere per node, one line per link. */
export function loadGraph(graph) {
  const place = computeLayout(graph.nodes);
  const geometries = {};
  for (const type of Object.keys(NODE_RADIUS)) geometries[type] = new THREE.SphereGeometry(NODE_RADIUS[type], 24, 16);

  for (const data of graph.nodes) {
    const material = new THREE.MeshStandardMaterial({
      color: COLORS[data.type], emissive: COLORS[data.type], emissiveIntensity: GLOW.base,
      roughness: 0.4, transparent: true,
    });
    const mesh = new THREE.Mesh(geometries[data.type], material);
    mesh.position.copy(polarToVector(place.get(data.id)));
    mesh.userData.id = data.id;  // so the raycaster can tell which node was hit
    const label = makeLabel('', `node-label ${data.type}`, 1.5);
    label.element.textContent = data.label;  // textContent: names are shown as text, never as HTML
    mesh.add(label);
    scene.add(mesh);
    nodes.set(data.id, { data, mesh, label, neighbors: new Set() });
  }
  nodeMeshes = [...nodes.values()].map((node) => node.mesh);

  // One LineSegments object per link type (fewer draw calls than one line per link).
  const pointsByType = {};
  for (const link of graph.links) {
    const source = nodes.get(link.source);
    const target = nodes.get(link.target);
    source.neighbors.add(link.target);
    target.neighbors.add(link.source);
    if (!pointsByType[link.type]) pointsByType[link.type] = [];
    pointsByType[link.type].push(source.mesh.position, target.mesh.position);
  }
  for (const [type, points] of Object.entries(pointsByType)) {
    const style = LINK_STYLE[type];
    const material = new THREE.LineBasicMaterial({ color: style.color, transparent: true, opacity: style.opacity });
    scene.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(points), material));
  }
  updateNodeStyles();
}

/** Recompute every node's glow, size, transparency and label from the hover + replay state. */
function updateNodeStyles() {
  const hovered = hoveredId ? nodes.get(hoveredId) : null;
  for (const [id, node] of nodes) {
    const isLit = litIds.has(id);
    const nearHover = hovered !== null && (id === hoveredId || hovered.neighbors.has(id));
    node.mesh.material.emissiveIntensity = isLit ? GLOW.lit : nearHover ? GLOW.hover : GLOW.base;
    node.mesh.material.opacity = hovered && !nearHover && !isLit ? 0.25 : 1;
    node.mesh.scale.setScalar(isLit || id === hoveredId ? 1.4 : 1);
    node.label.visible = ALWAYS_LABELED.has(node.data.type) || nearHover || isLit;
  }
}

/** Find a node by name, ignoring case. resources_for_topic gives "Title (type) - url", so
    for resources we also accept a text that starts with the title (the longest title wins). */
function findNodeId(name) {
  const wanted = String(name).trim().toLowerCase();
  let bestId = null;
  for (const [id, node] of nodes) {
    const title = id.toLowerCase();
    if (title === wanted) return id;
    const isPrefix = node.data.type === 'resource' && wanted.startsWith(title);
    if (isPrefix && (bestId === null || title.length > bestId.length)) bestId = id;
  }
  return bestId;
}

// ---------------------------------------------------------------------------------------
// Mouse: hover highlights a node and its neighbours, click opens the info card
// ---------------------------------------------------------------------------------------
function listenToPointer(onNodeClick) {
  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();
  const canvas = renderer.domElement;
  let downX = 0;
  let downY = 0;

  function nodeUnderPointer(event) {
    const rect = canvas.getBoundingClientRect();
    // Convert the mouse position to "normalized device coordinates" (-1 .. +1).
    pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
    pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.setFromCamera(pointer, camera);
    const hits = raycaster.intersectObjects(nodeMeshes, false);
    return hits.length > 0 ? hits[0].object.userData.id : null;
  }

  canvas.addEventListener('pointermove', (event) => {
    const id = nodeUnderPointer(event);
    if (id !== hoveredId) {
      hoveredId = id;
      canvas.style.cursor = id ? 'pointer' : 'default';
      updateNodeStyles();
    }
  });
  canvas.addEventListener('pointerdown', (event) => { downX = event.clientX; downY = event.clientY; });
  canvas.addEventListener('pointerup', (event) => {
    const moved = Math.hypot(event.clientX - downX, event.clientY - downY);
    if (moved > 5) return;  // that was a drag to rotate the view, not a click
    const id = nodeUnderPointer(event);
    onNodeClick(id ? nodes.get(id).data : null);
  });
}

// ---------------------------------------------------------------------------------------
// Small animation system: tween(duration, update) calls update(t) every frame with t going
// from 0 to 1, and returns a Promise that resolves when it is done (so the replay can await it).
// ---------------------------------------------------------------------------------------
function tween(durationMs, update) {
  const duration = (durationMs * MOTION_FACTOR) / playbackSpeed;
  return new Promise((resolve) => {
    tweens.push({ start: performance.now(), duration, update, resolve });
  });
}

function runTweens(now) {
  for (let i = tweens.length - 1; i >= 0; i--) {
    const item = tweens[i];
    const t = Math.min(1, (now - item.start) / item.duration);
    item.update(t);
    if (t === 1) {
      tweens.splice(i, 1);
      item.resolve();
    }
  }
}

function easeInOut(t) {
  return t < 0.5 ? 2 * t * t : 1 - ((-2 * t + 2) ** 2) / 2;
}

// ---------------------------------------------------------------------------------------
// Replay effects (called by replay.js)
// ---------------------------------------------------------------------------------------
/** The core pulses faster while we wait for the server. */
export function setThinking(on) {
  thinking = on;
}

/** 0.5 = slower, 1 = normal, 2 = faster (the HUD speed selector). */
export function setPlaybackSpeed(speed) {
  playbackSpeed = speed;
}

/** Make the label of the tool being used bigger and brighter (null = no tool). */
export function setActiveTool(toolName) {
  for (const [name, satellite] of Object.entries(satellites)) {
    satellite.label.element.classList.toggle('active', name === toolName);
  }
}

/** Remove everything the previous replay left behind (called when a new question starts). */
export function clearEffects() {
  for (const object of [...effects.children]) {
    effects.remove(object);
    object.geometry.dispose();
  }
  while (popups.length > 0) {
    const popup = popups.pop();
    satellites[popup.toolName].group.remove(popup.object);
  }
  litIds.clear();
  updateNodeStyles();
}

/** A curved line from `from` to `to` (raised in the middle) with a glowing pulse travelling
    along it. The line stays in `effects`; the pulse is removed at the end. */
async function sendBeam(from, to, color) {
  const middle = from.clone().add(to).multiplyScalar(0.5);
  middle.y += 6 + from.distanceTo(to) * 0.15;
  const curve = new THREE.QuadraticBezierCurve3(from.clone(), middle, to.clone());
  const line = new THREE.Line(
    new THREE.BufferGeometry().setFromPoints(curve.getPoints(40)),
    new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0 }),
  );
  const pulse = new THREE.Mesh(new THREE.SphereGeometry(1, 12, 8), new THREE.MeshBasicMaterial({ color }));
  effects.add(line, pulse);
  await tween(TIMING.beam, (t) => {
    line.material.opacity = 0.8 * t;
    pulse.position.copy(curve.getPoint(easeInOut(t)));
  });
  effects.remove(pulse);
  pulse.geometry.dispose();
  return line;
}

/** Pulse from the core to a tool; the tool then flashes: it swells and glows, and a bright
    shock-wave sphere grows around it and fades (red if the call failed). Resolves when the
    pulse arrives; the flash finishes on its own. */
export async function fireTool(toolName, isError) {
  const satellite = satellites[toolName];
  if (!satellite) return;  // an unknown tool name: nothing to animate
  const color = isError ? COLORS.error : TOOLS[toolName].color;
  const line = await sendBeam(core.position, satellite.group.position, color);
  const material = satellite.mesh.material;
  if (isError) material.emissive.setHex(COLORS.error);
  const wave = new THREE.Mesh(
    new THREE.SphereGeometry(1, 24, 16),
    new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.6, depthWrite: false }),
  );
  wave.position.copy(satellite.group.position);
  effects.add(wave);
  const flareMs = isError ? TIMING.flare * 2 : TIMING.flare;  // keep the red longer so it is noticed
  tween(flareMs, (t) => {
    const bump = Math.sin(Math.PI * t);  // 0 -> 1 -> 0
    satellite.mesh.scale.setScalar(1 + 1.6 * bump);
    material.emissiveIntensity = 0.8 + 6 * bump;
    wave.scale.setScalar(2 + 7 * t);
    wave.material.opacity = 0.6 * (1 - t);
    line.material.opacity = 0.8 * (1 - t);
  }).then(() => {
    material.emissive.setHex(TOOLS[toolName].color);
    effects.remove(wave);
    wave.geometry.dispose();
  });
}

/** query_learning_graph: light up the asked node, beam to every result, frame them with the
    camera. The lit nodes keep glowing until clearEffects() (the next question). */
export async function showGraphQuery(name, results) {
  const sourceId = findNodeId(name);
  const resultIds = results.map(findNodeId).filter((id) => id !== null);
  if (sourceId === null) return;
  litIds.add(sourceId);
  updateNodeStyles();
  const from = nodes.get(sourceId).mesh.position;
  const color = COLORS[nodes.get(sourceId).data.type];
  await Promise.all(resultIds.map((id) => sendBeam(from, nodes.get(id).mesh.position, color)));
  resultIds.forEach((id) => litIds.add(id));
  updateNodeStyles();
  if (!REDUCED_MOTION) await frameNodes([sourceId, ...resultIds]);
}

/** Fly the camera close to the given nodes. The first time, remember where it was
    (cameraHome) so returnCamera() can bring it back. */
async function frameNodes(ids) {
  // Two moves at once would fight over the camera: only the first one moves it.
  if (cameraMoving) return;
  cameraMoving = true;
  const center = new THREE.Vector3();
  ids.forEach((id) => center.add(nodes.get(id).mesh.position));
  center.divideScalar(ids.length);
  let spread = 0;
  ids.forEach((id) => { spread = Math.max(spread, nodes.get(id).mesh.position.distanceTo(center)); });

  if (cameraHome === null) cameraHome = { position: camera.position.clone(), target: controls.target.clone() };
  // Keep looking from the same direction, just closer: distance grows with the spread of the nodes.
  const direction = cameraHome.position.clone().sub(cameraHome.target).normalize();
  const closePosition = center.clone().add(direction.multiplyScalar(Math.max(70, spread * 3.5)));
  controls.autoRotate = false;
  await moveCamera(camera.position.clone(), controls.target.clone(), closePosition, center);
  cameraMoving = false;
}

/** Ease the camera back to where it was before frameNodes() moved it (if it moved).
    replay.js calls this before EVERY step, so the core and the tools are always in view
    when a beam is fired (otherwise a step after a graph step happened off-screen). */
export async function returnCamera() {
  if (cameraHome === null || cameraMoving) return;
  cameraMoving = true;
  await moveCamera(camera.position.clone(), controls.target.clone(), cameraHome.position, cameraHome.target);
  cameraHome = null;
  controls.autoRotate = !REDUCED_MOTION;
  cameraMoving = false;
}

function moveCamera(fromPosition, fromTarget, toPosition, toTarget) {
  return tween(TIMING.camera, (t) => {
    const k = easeInOut(t);
    camera.position.lerpVectors(fromPosition, toPosition, k);
    controls.target.lerpVectors(fromTarget, toTarget, k);
  });
}

/** Show an HTML element to the right of a tool satellite for `visibleMs` (decided by
    replay.js, not shortened by reduced motion), then fade it out and remove it. */
function showNearTool(toolName, element, visibleMs) {
  const object = new CSS2DObject(element);
  object.center.set(-0.12, 0.5);  // anchor on the left edge: the element appears right of the tool
  satellites[toolName].group.add(object);
  const popup = { toolName, object };
  popups.push(popup);
  setTimeout(() => {
    element.classList.add('fading');
    setTimeout(() => {
      satellites[toolName].group.remove(object);
      const index = popups.indexOf(popup);
      if (index >= 0) popups.splice(index, 1);
    }, TIMING.fade);
  }, visibleMs);
}

/** search_study_resources: cards "file name · score" that float next to the tool. */
export function showSearchCards(results, visibleMs) {
  const column = document.createElement('div');
  column.className = 'search-cards';
  for (const result of results) {
    const card = document.createElement('div');
    card.className = 'search-card';
    const score = typeof result.score === 'number' ? result.score.toFixed(2) : '?';
    card.textContent = `${result.source} · ${score}`;  // textContent: data never runs as HTML
    column.appendChild(card);
  }
  if (results.length === 0) {
    column.innerHTML = '<div class="search-card">nothing relevant found</div>';
  }
  showNearTool('search_study_resources', column, visibleMs);
}

/** predict_performance: a big number that counts up to the score inside a 0-100 ring gauge. */
export async function showScore(score, visibleMs) {
  const size = 150;
  const radius = 62;
  const circumference = 2 * Math.PI * radius;
  const gauge = document.createElement('div');
  gauge.className = 'score-gauge';
  gauge.innerHTML = `
    <svg width="${size}" height="${size}" viewBox="0 0 ${size} ${size}">
      <circle cx="75" cy="75" r="${radius}" fill="rgba(20,4,12,0.6)" stroke="rgba(255,92,138,0.2)" stroke-width="10"/>
      <circle class="arc" cx="75" cy="75" r="${radius}" fill="none" stroke="currentColor" stroke-width="10"
              stroke-linecap="round" transform="rotate(-90 75 75)"
              stroke-dasharray="${circumference}" stroke-dashoffset="${circumference}"/>
    </svg>
    <div class="number"><span class="value">0</span><small>/ 100</small></div>`;
  const arc = gauge.querySelector('.arc');
  const number = gauge.querySelector('.value');
  showNearTool('predict_performance', gauge, visibleMs);
  await tween(TIMING.score, (t) => {
    const value = score * easeInOut(t);
    number.textContent = value.toFixed(1);
    arc.setAttribute('stroke-dashoffset', circumference * (1 - value / 100));
  });
}

// ---------------------------------------------------------------------------------------
// Animation loop: runs about 60 times per second
// ---------------------------------------------------------------------------------------
function animate(now) {
  timer.update(now);
  const deltaSeconds = timer.getDelta();
  const seconds = timer.getElapsed();
  runTweens(now);

  // Core: the "phase" advances faster while thinking, so the pulse speeds up smoothly.
  corePhase += deltaSeconds * (thinking ? 7 : 1.5);
  const pulseSize = REDUCED_MOTION ? 0.02 : thinking ? 0.12 : 0.05;
  core.scale.setScalar(1 + pulseSize * Math.sin(corePhase * 2));
  core.material.emissiveIntensity = thinking ? 1.2 + 0.6 * Math.sin(corePhase * 2) : 0.8;
  core.rotation.y += deltaSeconds * (thinking ? 1.2 : 0.25);
  coreShell.rotation.y -= deltaSeconds * 0.1;
  coreShell.rotation.x += deltaSeconds * 0.05;

  // Satellites move along their orbit (with a small up-and-down wave) and spin.
  // project() turns a 3D position into screen coordinates (y: -1 bottom .. +1 top).
  const coreScreenY = projected.copy(core.position).project(camera).y;
  for (const [name, satellite] of Object.entries(satellites)) {
    const angle = TOOLS[name].angle + seconds * SATELLITE_SPEED;
    satellite.group.position.set(SATELLITE_ORBIT * Math.cos(angle), 1.5 * Math.sin(angle * 2),
                                 SATELLITE_ORBIT * Math.sin(angle));
    satellite.mesh.rotation.y += deltaSeconds * 0.8;
    const satelliteScreenY = projected.copy(satellite.group.position).project(camera).y;
    satellite.label.center.y = satelliteScreenY >= coreScreenY ? LABEL_ABOVE : LABEL_BELOW;
  }

  controls.update();
  composer.render();
  labelRenderer.render(scene, camera);
  // CSS2DRenderer gives every label a z-index by distance on each render; put the replay
  // cards and gauge back on top so no node or tool label can cover them.
  for (const popup of popups) popup.object.element.style.zIndex = POPUP_Z_INDEX;
}
