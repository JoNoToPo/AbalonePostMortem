// Runs the WebAssembly engine off the main thread so the page stays responsive
// while the AI searches. Messages: {id, cmd, args}; replies: {id, result} or {id, error}.
importScripts("engine.js");

let api = null;
const ready = createEngine().then((m) => {
  api = {
    newGame: m.cwrap("ab_new_game", "string", ["string", "string", "number"]),
    state: m.cwrap("ab_state", "string", []),
    play: m.cwrap("ab_play", "string", ["number"]),
    aiMove: m.cwrap("ab_ai_move", "string", ["number", "number"]),
    undo: m.cwrap("ab_undo", "string", ["number"]),
  };
});

const weightsCache = {};
async function weightsFor(layout) {
  if (!weightsCache[layout]) {
    const res = await fetch(`weights/${layout}_heuristic.json`);
    if (!res.ok) throw new Error(`could not load weights for ${layout}`);
    weightsCache[layout] = await res.text();
  }
  return weightsCache[layout];
}

onmessage = async (e) => {
  const { id, cmd, args } = e.data;
  try {
    await ready;
    let out;
    if (cmd === "newGame") {
      const err = api.newGame(args.layout, await weightsFor(args.layout), args.moveLimit);
      if (err) throw new Error(err);
      out = api.state();
    } else if (cmd === "play") out = api.play(args.index);
    else if (cmd === "aiMove") out = api.aiMove(args.seconds, args.depth || 0);
    else if (cmd === "undo") out = api.undo(args.n);
    else out = api.state();
    postMessage({ id, result: JSON.parse(out) });
  } catch (err) {
    postMessage({ id, error: String(err.message || err) });
  }
};
