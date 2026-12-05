// Runs the WebAssembly engine off the main thread so the page stays responsive
// while the AI searches. Messages: {id, cmd, args}; replies: {id, result} or {id, error}.
importScripts("engine.js");

let api = null;
const ready = createEngine().then((m) => {
  api = {
    newGame: m.cwrap("ab_new_game", "string", ["string", "string", "number"]),
    state: m.cwrap("ab_state", "string", []),
    play: m.cwrap("ab_play", "string", ["number"]),
    aiMove: m.cwrap("ab_ai_move", "string", ["number", "number", "number"]),
    undo: m.cwrap("ab_undo", "string", ["number"]),
    analyse: m.cwrap("ab_analyse", "string", ["string", "number", "number", "number", "number"]),
    loadNet: m.cwrap("ab_load_net", "string", ["array", "number", "number"]),
  };
});

// The neural networks (NNUE), trained by nnue/train.py, each in its own engine slot.
// An AI set to a network that didn't load uses the heuristic.
const NETS = {
  round1: { url: "nets/round1.bin", slot: 0 },
  round2: { url: "nets/round2.bin", slot: 1 },
  round3: { url: "nets/round3.bin", slot: 2 },
  round4: { url: "nets/round4.bin", slot: 3 },
};
const netsReady = ready.then(async () => {
  const loaded = {};
  for (const [name, { url, slot }] of Object.entries(NETS)) {
    try {
      const res = await fetch(url);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const bytes = new Uint8Array(await res.arrayBuffer());
      const err = api.loadNet(bytes, bytes.length, slot);
      if (err) throw new Error(err);
      loaded[name] = true;
    } catch (err) {
      console.warn(`network ${name} not loaded (${err.message || err}); it will use the heuristic`);
      loaded[name] = false;
    }
  }
  return loaded;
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
    const nets = await netsReady;
    const slotOf = (engine) => (NETS[engine] && nets[engine] ? NETS[engine].slot : -1); // -1 = heuristic
    let out;
    if (cmd === "newGame") {
      const err = api.newGame(args.layout, await weightsFor(args.layout), args.moveLimit);
      if (err) throw new Error(err);
      out = api.state();
    } else if (cmd === "play") out = api.play(args.index);
    else if (cmd === "aiMove") out = api.aiMove(args.seconds, args.depth || 0, slotOf(args.engine));
    else if (cmd === "analyse")
      out = api.analyse(args.positions.join("\n"), args.turn, args.moveLimit, args.seconds, slotOf(args.engine));

    else if (cmd === "undo") out = api.undo(args.n);
    else out = api.state();
    postMessage({ id, result: { ...JSON.parse(out), nets } });
  } catch (err) {
    postMessage({ id, error: String(err.message || err) });
  }
};
