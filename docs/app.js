// Abalone in the browser: draws the board, turns clicks into moves, and talks to
// the WebAssembly engine running in worker.js.
//
// Coordinates are the engine's (and the Python project's) axial ones: row r = 0..8
// (0 is row I at the top), column c = 0..8, with 4 <= r + c <= 12. Direction index
// d = 0..5 is clock 1, 3, 5, 7, 9, 11.
"use strict";

const DIR_DR = [-1, 0, 1, 1, 0, -1];
const DIR_DC = [1, 1, 0, -1, -1, 0];
const ROWS = "IHGFEDCBA";
const S = 56;                 // distance between neighbouring cells
const CX = 320, CY = 290;     // board centre in the SVG
const H = Math.sqrt(3) / 2;
const MARBLE_R = 24;
const NS = "http://www.w3.org/2000/svg";

const onBoard = (r, c) => r >= 0 && r <= 8 && c >= 0 && c <= 8 && r + c >= 4 && r + c <= 12;
const key = (r, c) => `${r},${c}`;
const px = (r, c) => [CX + (c - 4) * S + (r - 4) * S / 2, CY + (r - 4) * S * H];
const unit = (d) => {
  const dx = DIR_DC[d] + DIR_DR[d] / 2, dy = DIR_DR[d] * H;
  const len = Math.hypot(dx, dy);
  return [dx / len, dy / len];
};
const cellName = (r, c) => `${ROWS[r]}${c + 1}`;

// ---------- engine worker ----------

function startEngine() {
  const worker = new Worker("worker.js");
  let nextId = 1;
  const pending = new Map();
  worker.onmessage = (e) => {
    const { id, result, error } = e.data;
    const p = pending.get(id);
    pending.delete(id);
    if (error) p.reject(new Error(error));
    else p.resolve(result);
  };
  return (cmd, args = {}) => new Promise((resolve, reject) => {
    const id = nextId++;
    pending.set(id, { resolve, reject });
    worker.postMessage({ id, cmd, args });
  });
}
const call = startEngine();     // plays the game
const analyst = startEngine();  // scores positions for the evaluation bar, without delaying the game

// ---------- game state ----------

let state = null;          // latest state from the engine
let settings = null;       // settings of the current game
let selection = [];        // selected cells, as "r,c" keys
let hoverMove = null;      // move previewed under the mouse
let thinking = false;
let gameId = 0;            // bumped on new game so stale AI replies are ignored
let history = [];          // [{side, text, move}]
let paused = false;        // exhibition match paused
let positions = [];        // every position of the game as text, by moves played
let evals = [];            // its evaluation {black: 0..1, label, text}, once analysed

const $ = (id) => document.getElementById(id);
const svg = $("board");

function readSettings() {
  const f = new FormData($("settings"));
  return {
    layout: f.get("layout"),
    human: f.get("human"),
    time: parseFloat(f.get("time")),
    moveLimit: parseInt(f.get("moveLimit"), 10),
    ai: { b: f.get("aiB"), w: f.get("aiW") },
  };
}

const ENGINE_NAMES = { round4: "Neural network round 4", round3: "Neural network round 3", round2: "Neural network round 2", round1: "Neural network round 1", heuristic: "Heuristic" };
// The engine a side actually uses (the heuristic if its network didn't load).
const engineOf = (side) => {
  const e = settings.ai[side];
  return e !== "heuristic" && state && state.nets && state.nets[e] === false ? "heuristic" : e;
};
const exhibition = () => settings && settings.human === "none";

// Shows the AI choices only for the sides the AI plays.
function syncSettingsForm() {
  const human = new FormData($("settings")).get("human");
  for (const label of document.querySelectorAll(".ai-choice")) {
    label.hidden = human === "both" || human === label.dataset.side;
  }
}

const isHuman = (side) => settings.human === "both" || settings.human === side;

async function newGame() {
  settings = readSettings();
  const id = ++gameId;
  selection = [];
  hoverMove = null;
  history = [];
  paused = false;
  positions = [];
  evals = [];
  setStatus("Starting…");
  analyst("newGame", { layout: settings.layout, moveLimit: settings.moveLimit }).catch(() => {}); // loads the weights
  const s = await call("newGame", { layout: settings.layout, moveLimit: settings.moveLimit });
  if (id !== gameId) return;
  thinking = false;
  update(s, null);
}

// Applies a new engine state and lets the AI move if it's its turn.
function update(s, moverSide) {
  if (moverSide && s.lastMove) {
    history.push({ side: moverSide, text: s.lastMove, move: state.moves.find((m) => m.text === s.lastMove) });
  }
  state = s;
  selection = [];
  hoverMove = null;
  trackEvaluation();
  render();
  maybeAiMove();
}

function maybeAiMove() {
  if (state && !state.over && !thinking && !paused && !isHuman(state.side)) aiMove();
}

async function aiMove() {
  const id = gameId;
  const side = state.side;
  thinking = true;
  render();
  const s = await call("aiMove", { seconds: settings.time, engine: settings.ai[side] });
  if (id !== gameId) return;
  thinking = false;
  update(s, side);
}

async function playMove(move) {
  const index = state.moves.indexOf(move);
  const side = state.side;
  const s = await call("play", { index });
  update(s, side);
}

// Finds the legal move written as in the move list: "i C3 1" or "s C3 C5 11". Case, brackets, quotes
// and commas don't matter, the side may come first ("b i C3 1"), and "s" takes its ends in either order.
function parseMove(text) {
  const t = text.toUpperCase().split(/[^A-Z0-9]+/).filter(Boolean);
  const side = t[0] === "B" || t[0] === "W" ? t.shift().toLowerCase() : state.side;
  const [kind, ...rest] = t;
  if (!(kind === "I" && rest.length === 2) && !(kind === "S" && rest.length === 3)) {
    return { error: "Write a move like i C3 1 or s C3 C5 11." };
  }
  if (side !== state.side) return { error: `It's ${state.side === "b" ? "Black" : "White"}'s turn.` };
  const dir = rest.pop();
  const wanted = [[...rest], [...rest].reverse()].map((cells) => [kind, ...cells, dir].join(" "));
  const move = state.moves.find((m) => wanted.includes(m.text.toUpperCase()));
  return move ? { move } : { error: `${text.trim()} isn't a legal move here.` };
}

async function submitMove(e) {
  e.preventDefault();
  const input = $("move-text");
  if (!input.value.trim()) return;
  const { move, error } = !state ? { error: "The engine is still loading." }
    : state.over ? { error: "The game is over." }
    : !canInteract() ? { error: "It's not your turn yet." }
    : parseMove(input.value);
  if (error) return showMoveMessage(error, true);
  input.value = "";
  await playMove(move);
}

function showMoveMessage(text, isError = false) {
  $("move-message").textContent = text;
  $("move-message").classList.toggle("error", isError);
}

async function undo() {
  if (thinking || !state.canUndo) return;
  // Against the AI, go back to your previous turn: if it's your move now, the AI moved
  // last, so take back its reply and your move. Two humans undo one move at a time.
  let n = settings.human !== "both" && isHuman(state.side) ? 2 : 1;
  n = Math.min(n, state.turn - 1);
  const s = await call("undo", { n });
  history.splice(history.length - n, n);
  state = s;
  selection = [];
  trackEvaluation();
  render();
  maybeAiMove();
}

function togglePause() {
  paused = !paused;
  render();
  maybeAiMove();
}

// ---------- evaluation ----------

const ANALYSIS_SECONDS = 0.3;
const STRENGTH = ["heuristic", "round1", "round2", "round3", "round4"];
// Score scale per engine: a score s means a 1 / (1 + exp(-s / scale)) chance of winning (a draw
// counts as half). Fitted to the self-play data in data/.
const SCORE_SCALE = { heuristic: 600, round1: 450, round2: 450, round3: 450, round4: 450 };
// What one marble is worth, all else being equal (measured by tools/marble_value.py).
const MARBLE = { round1: 1073, round2: 1085, round3: 1110, round4: 1201, heuristic: { standard: 910, belgian: 1320, german: 1020 } };

// The model that judges the game: the AI that is playing (the stronger one if there are two), or
// the strongest network when two people play.
function evalEngine() {
  const playing = ["b", "w"].filter((side) => !isHuman(side)).map(engineOf);
  const best = STRENGTH.filter((e) => !playing.length || playing.includes(e)).pop();
  return state.nets && state.nets[best] === false ? "heuristic" : best;
}

// "+0.6": black is better by 0.6 marbles; "−0.6": white is.
function signed(x, digits) {
  const t = Math.abs(x).toFixed(digits);
  return Number(t) === 0 ? t : (x > 0 ? "+" : "−") + t;
}

// score: search units, from black's point of view. black: black's winning chance, for the bar.
function describeScore(score, engine) {
  const who = score > 0 ? "Black" : "White";
  const black = score > 0 ? 1 : 0;
  const size = Math.abs(score);
  if (size > 999000) {
    const n = Math.ceil((1000000 - size) / 2);
    return { black, label: "Win", text: `${who} wins in ${n} move${n === 1 ? "" : "s"}` };
  }
  if (size > 250000) return { black, label: "Win", text: `${who} wins at the move limit` };
  const marbles = score / (engine === "heuristic" ? MARBLE.heuristic[settings.layout] : MARBLE[engine]);
  return { black: 1 / (1 + Math.exp(-score / SCORE_SCALE[engine])), label: signed(marbles, 1), text: signed(marbles, 2) };
}

// Records the current position and asks the analyst about it (once per position).
async function trackEvaluation() {
  const ply = state.turn - 1, id = gameId;
  const text = `${state.side} ${state.cells.map(([r, c, color]) => cellName(r, c) + color).join(",")}`;
  if (positions[ply] !== text) evals.length = Math.min(evals.length, ply);
  positions.length = evals.length = ply + 1;
  positions[ply] = text;
  if (evals[ply]) return;
  if (state.over) {
    const black = { b: 1, w: 0, draw: 0.5 }[state.winner];
    evals[ply] = state.winner === "draw" ? { black, label: "Draw", text: "Draw" }
      : { black, label: "Won", text: `${state.winner === "b" ? "Black" : "White"} won` };
    return;
  }
  const engine = evalEngine();
  try {
    const r = await analyst("analyse", {
      positions: positions.slice(0, ply + 1), turn: state.turn, moveLimit: state.moveLimit, seconds: ANALYSIS_SECONDS, engine,
    });
    if (id !== gameId || positions[ply] !== text || r.error) return;
    evals[ply] = describeScore(r.score, engine);
    renderEvaluation();
  } catch (err) {
    console.warn(`position not evaluated: ${err.message}`);
  }
}

function renderEvaluation() {
  const graph = $("eval-graph");
  graph.innerHTML = "";
  const known = evals.map((e, ply) => ({ ...e, ply })).filter((e) => e.text);
  const last = known[known.length - 1];
  const black = last ? last.black : 0.5;
  $("eval-black").style.height = `${100 * black}%`;
  const label = $("eval-label");
  label.textContent = last ? last.label : "";
  label.className = `eval-label ${black >= 0.5 ? "black" : "white"}`;
  $("eval-bar").title = last ? last.text : "";
  $("eval-info").textContent = !last ? "" : state.over ? last.text : `${last.text} (${ENGINE_NAMES[evalEngine()]})`;

  const W = 260, HT = 64, step = W / Math.max(evals.length - 1, 20);
  const y = (e) => HT * (1 - e.black);
  if (last) {
    const line = known.map((e) => `L${e.ply * step},${y(e)}`).join(" ");
    el("path", { d: `M${known[0].ply * step},${HT} ${line} L${last.ply * step},${HT} Z`, class: "area" }, graph);
  }
  el("line", { x1: 0, x2: W, y1: HT / 2, y2: HT / 2, class: "mid" }, graph);
  for (const e of known) {
    const hit = el("rect", { x: (e.ply - 0.5) * step, y: 0, width: step, height: HT, class: "hit" }, graph);
    el("title", {}, hit).textContent = `${e.ply ? `After move ${e.ply}` : "Start"}: ${e.text}`;
  }
}

// ---------- selection ----------

const sameSet = (a, b) => a.length === b.length && a.every((x) => b.includes(x));
const moveKeys = (m) => m.marbles.map(([r, c]) => key(r, c));

// Legal moves that use exactly the selected marbles, by direction.
function movesForSelection() {
  const byDir = new Map();
  if (!selection.length) return byDir;
  for (const m of state.moves) if (sameSet(moveKeys(m), selection)) byDir.set(m.dir, m);
  return byDir;
}

function clickMarble(k) {
  if (!canInteract()) return;
  let next;
  if (selection.includes(k)) next = selection.filter((x) => x !== k);
  else next = [...selection, k];
  // Keep the selection only if it can still be part of a legal move; otherwise start over.
  const possible = (sel) => sel.length === 0 || state.moves.some((m) => sel.every((x) => moveKeys(m).includes(x)));
  selection = possible(next) ? next : (possible([k]) ? [k] : []);
  hoverMove = null;
  render();
}

const canInteract = () => state && !state.over && !thinking && isHuman(state.side);

// ---------- drawing ----------

function el(name, attrs = {}, parent = svg) {
  const e = document.createElementNS(NS, name);
  for (const [a, v] of Object.entries(attrs)) e.setAttribute(a, v);
  parent.appendChild(e);
  return e;
}

function marble(g, x, y, color, extraClass = "") {
  const grp = el("g", { class: `marble ${extraClass}`.trim() }, g);
  el("circle", { cx: x, cy: y, r: MARBLE_R, fill: `url(#grad-${color})` }, grp);
  return grp;
}

function drawStatic() {
  svg.innerHTML = "";
  const defs = el("defs");
  for (const [name, hi, lo] of [["b", "#5a5654", "#0d0c0b"], ["w", "#ffffff", "#c9c4bc"]]) {
    const g = el("radialGradient", { id: `grad-${name}`, cx: "35%", cy: "30%", r: "70%" }, defs);
    el("stop", { offset: "0%", "stop-color": hi }, g);
    el("stop", { offset: "100%", "stop-color": lo }, g);
  }
  const R = 4 * S + 42;
  const pts = [...Array(6)].map((_, i) => {
    const a = (Math.PI / 3) * i;
    return `${CX + R * Math.cos(a)},${CY + R * Math.sin(a)}`;
  });
  el("polygon", { points: pts.join(" "), class: "board-hex" });
  for (let r = 0; r <= 8; r++)
    for (let c = 0; c <= 8; c++)
      if (onBoard(r, c)) {
        const [x, y] = px(r, c);
        el("circle", { cx: x, cy: y, r: MARBLE_R - 3, class: "hole" });
      }
  // Row letters on the left, column numbers along the lower right.
  for (let r = 0; r <= 8; r++) {
    const [x, y] = px(r, Math.max(0, 4 - r) - 1.05);
    el("text", { x, y, class: "coord" }).textContent = ROWS[r];
  }
  for (let c = 0; c <= 8; c++) {
    const rmax = Math.min(8, 12 - c);
    const [x, y] = px(rmax + 1.05, c);
    el("text", { x, y, class: "coord" }).textContent = String(c + 1);
  }
  return el("g", { id: "layer" });
}

function render() {
  const layer = drawStatic();
  if (!state) return;

  const interact = canInteract();
  const last = history.length ? history[history.length - 1].move : null;
  const moved = last ? drawLastMove(layer, last) : new Set();
  for (const [r, c, color] of state.cells) {
    const [x, y] = px(r, c);
    const k = key(r, c);
    const mine = interact && color === state.side;
    const g = marble(layer, x, y, color, `${mine ? "mine" : ""} ${selection.includes(k) ? "selected" : ""}`);
    if (moved.has(k)) {
      el("circle", { cx: x, cy: y, r: MARBLE_R - 1.5, class: "last" }, g);
      directionArrow(g, x, y, last.dir, 1.2, "last-arrow");
    }
    if (selection.includes(k)) el("circle", { cx: x, cy: y, r: MARBLE_R + 3, class: "ring" }, g);
    if (mine) g.addEventListener("click", () => clickMarble(k));
  }

  // Previews go in their own layer under the arrows, so hovering never rebuilds the arrows.
  const preview = el("g", {}, layer);
  if (interact && selection.length) drawArrows(layer, preview);
  renderPanel();
  renderEvaluation();
}

function directionArrow(g, x, y, d, scale = 1, cls = "") {
  const [ux, uy] = unit(d);
  const deg = (Math.atan2(uy, ux) * 180) / Math.PI;
  el("path", {
    d: "M-9,-3 L1,-3 L1,-8 L10,0 L1,8 L1,3 L-9,3 Z",
    transform: `translate(${x},${y}) rotate(${deg}) scale(${scale})`,
    class: cls,
  }, g);
}

// Marks the cells the last move left empty and a marble it pushed off. Returns the cells its
// marbles, pushed ones included, are on now.
function drawLastMove(layer, move) {
  const dr = DIR_DR[move.dir], dc = DIR_DC[move.dir];
  const from = move.marbles.map(([r, c]) => [r, c]);
  if (move.inline) {
    const [fr, fc] = from[from.length - 1];
    for (let i = 1; i <= move.pushed; i++) from.push([fr + dr * i, fc + dc * i]);
  }
  const to = new Set(from.map(([r, c]) => key(r + dr, c + dc)));
  for (const [r, c] of from) {
    const [x, y] = px(r, c);
    if (!to.has(key(r, c))) el("circle", { cx: x, cy: y, r: MARBLE_R - 3, class: "last-from" }, layer);
    if (!onBoard(r + dr, c + dc)) {
      const [ox, oy] = px(r + dr, c + dc);
      const g = el("g", { class: "last-off" }, layer);
      marble(g, ox, oy, state.side);  // the side to move now is the one that was pushed
      directionArrow(g, ox, oy, move.dir, 1.2);
    }
  }
  return to;
}

function drawArrows(layer, preview) {
  const byDir = movesForSelection();
  const cells = selection.map((k) => k.split(",").map(Number));
  const pts = cells.map(([r, c]) => px(r, c));
  const mx = pts.reduce((a, p) => a + p[0], 0) / pts.length;
  const my = pts.reduce((a, p) => a + p[1], 0) / pts.length;
  for (const [d, move] of byDir) {
    const [ux, uy] = unit(d);
    const reach = Math.max(...pts.map(([x, y]) => (x - mx) * ux + (y - my) * uy));
    const ax = mx + ux * (reach + S * 0.62), ay = my + uy * (reach + S * 0.62);
    const g = el("g", { class: `arrow${move.capture ? " capture" : ""}` }, layer);
    el("circle", { cx: ax, cy: ay, r: 16 }, g);
    directionArrow(g, ax, ay, d);
    const title = el("title", {}, g);
    title.textContent = `${move.text}${move.pushed ? ` (pushes ${move.pushed})` : ""}${move.capture ? ", pushes one off" : ""}`;
    g.addEventListener("mouseenter", () => { preview.innerHTML = ""; drawPreview(preview, move); });
    g.addEventListener("mouseleave", () => { preview.innerHTML = ""; });
    g.addEventListener("click", () => playMove(move));
  }
}

// Shows where the marbles of a move would end up.
function drawPreview(layer, move) {
  const dr = DIR_DR[move.dir], dc = DIR_DC[move.dir];
  const g = el("g", { class: "ghost" }, layer);
  for (const [r, c] of move.marbles) {
    const [x, y] = px(r + dr, c + dc);
    marble(g, x, y, state.side);
  }
  if (move.inline && move.pushed) {
    const [fr, fc] = move.marbles[move.marbles.length - 1];
    const opp = state.side === "b" ? "w" : "b";
    for (let i = 1; i <= move.pushed; i++) {
      const r = fr + dr * (i + 1), c = fc + dc * (i + 1);
      const [x, y] = px(r, c);
      if (onBoard(r, c)) marble(g, x, y, opp);
      else el("circle", { cx: x, cy: y, r: MARBLE_R - 4, fill: "none", class: "ghost-off" }, layer);
    }
  }
}

function setStatus(text, cls = "") {
  const s = $("status");
  s.className = `status ${cls}`;
  s.innerHTML = text;
}

function renderPanel() {
  const name = (side) => (side === "b" ? "Black" : "White");
  $("black-count").textContent = state.black;
  $("white-count").textContent = state.white;
  $("black-off").textContent = `pushed off ${14 - state.white} of 6 white`;
  $("white-off").textContent = `pushed off ${14 - state.black} of 6 black`;
  document.querySelector(".side.black").classList.toggle("to-move", !state.over && state.side === "b");
  document.querySelector(".side.white").classList.toggle("to-move", !state.over && state.side === "w");
  $("turn-info").textContent = state.over
    ? `${state.turn - 1} moves played`
    : `Move ${state.turn}${state.moveLimit > 0 ? ` of ${state.moveLimit}` : ""}`;
  $("ai-info").textContent = state.info ? `AI searched ${state.info}` : "";
  for (const side of ["b", "w"]) {
    $(side === "b" ? "black-engine" : "white-engine").textContent = isHuman(side) ? "(you)" : `(${ENGINE_NAMES[engineOf(side)]})`;
  }

  if (state.over) {
    const result = state.winner === "draw" ? "Draw" : `${name(state.winner)} wins`;
    setStatus(`${result}: ${state.over}`, "over");
    $("hint").textContent = "Start a new game from the panel.";
  } else if (paused && !thinking) {
    setStatus(`Paused: ${name(state.side)} to move`);
    $("hint").textContent = "Press Resume to continue the match.";
  } else if (thinking) {
    setStatus(`<span class="thinking">${name(state.side)} (${ENGINE_NAMES[engineOf(state.side)]}) is thinking</span>`);
    $("hint").textContent = exhibition() ? (paused ? "Pausing after this move." : "Exhibition match: the AIs play each other.") : "";
  } else {
    setStatus(`${name(state.side)} to move`);
    const n = movesForSelection().size;
    $("hint").textContent = !selection.length
      ? "Click your marbles (1 to 3 in a line), then click an arrow to move."
      : n ? "Click an arrow to move, or click marbles to change the selection."
          : "Add marbles to make a line, or click one to deselect it.";
  }

  $("undo").disabled = thinking || !state.canUndo || settings.human === "none";
  $("pause").hidden = !exhibition() || !!state.over;
  $("pause").textContent = paused ? "Resume" : "Pause";
  $("move-form").hidden = exhibition();
  const latest = history[history.length - 1];
  showMoveMessage(latest ? `${name(latest.side)} played ${latest.text}` : "");
  const list = $("history");
  list.innerHTML = "";
  for (const h of history) {
    const li = document.createElement("li");
    li.textContent = `${h.side} ${h.text}`;
    list.appendChild(li);
  }
  list.scrollTop = list.scrollHeight;
}

// ---------- wiring ----------

$("new-game").addEventListener("click", newGame);
$("undo").addEventListener("click", undo);
$("pause").addEventListener("click", togglePause);
$("move-form").addEventListener("submit", submitMove);
$("settings").addEventListener("change", syncSettingsForm);
syncSettingsForm();
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && selection.length) { selection = []; hoverMove = null; render(); }
});
svg.addEventListener("contextmenu", (e) => { e.preventDefault(); selection = []; hoverMove = null; render(); });

drawStatic();
newGame().catch((err) => setStatus(`Could not start the engine: ${err.message}`, "over"));
