// The host of topic "same": moths.ent as WebAssembly. It saves the world
// every 60 ticks and writes down when the lamp was moved. To go back is to
// load the last world before and to run on from it, moving the lamp as then.
(() => {
  const at = id => document.getElementById(id), N = 300, EVERY = 60, MOST = 3000;
  let lib, world, moves, seen, sums, saved, old = null, running = false, note = "", places = 0;
  const now = () => lib._moths_tick(world);
  const sum = () => ((BigInt(lib._moths_sum(world, 1)) << 32n) | BigInt(lib._moths_sum(world, 0) >>> 0)).toString();
  const field = name => new Float32Array(lib.HEAPU8.buffer, lib["_moths_" + name](world), N);

  // What is known of a tick: where the moths are, and the number of it.
  function look() {
    const t = now();
    if (sums[t] !== undefined && sums[t] != sum()) note = "Tick " + t + " is not what it was!";
    sums[t] = sum(); seen[t] = [field("x").slice(), field("y").slice()];
    if (t % EVERY == 0 && !saved.has(t)) { lib._moths_save(world); saved.add(t); }
  }
  function step() {
    const move = moves.get(now());
    if (move) lib._moths_lamp(world, ...move);
    lib._moths_step(world); look();
  }
  function go(to) {
    const from = Math.max(...[...saved].filter(t => t <= to));
    lib._moths_load(world, from);
    while (now() < to) step();
    note = `Loaded the world of tick ${from} and ran ${to - from} ticks forward.`;
  }
  // The lamp is moved now. What was known of later is another future.
  function move(x, y) {
    const t = now();
    if (sums.length > t + 1) {
      old = seen.slice(); note = "From here on another future. The old one is pale.";
      for (const s of [...saved]) if (s > t) { saved.delete(s); lib._moths_forget(s); }
      for (const m of [...moves.keys()]) if (m > t) moves.delete(m);
      sums.length = seen.length = t + 1;
    } else note = "The lamp is moved.";
    moves.set(t, [Math.fround(x), Math.fround(y)]);
  }
  function anew() {
    for (const s of saved ?? []) lib._moths_forget(s);
    if (world) lib._moths_done(world);
    world = lib._moths_new(); moves = new Map(); seen = []; sums = []; saved = new Set(); old = null; note = ""; places = 0; look();
  }
  function draw() {
    const c = at("night"), g = c.getContext("2d"), t = now(), W = c.width, H = c.height;
    const dot = (x, y, r) => g.fillRect(W / 2 + (x - .5) * H * 1.4 - r / 2, y * H - r / 2, r, r);
    g.fillStyle = "#102b37"; g.fillRect(0, 0, W, H);
    if (old?.[t] && old[t][0] !== seen[t][0]) { g.fillStyle = "#4b6b78"; for (let i = 0; i < N; i++) dot(old[t][0][i], old[t][1][i], 4); }
    g.fillStyle = "#fff5da"; for (let i = 0; i < N; i++) dot(seen[t][0][i], seen[t][1][i], 4);
    const lamp = moves.get(t) ?? [lib._moths_lamp_x(world), lib._moths_lamp_y(world)];
    g.fillStyle = "#ff774c"; g.beginPath(); g.arc(W / 2 + (lamp[0] - .5) * H * 1.4, lamp[1] * H, 9, 0, 7); g.fill();
    at("time").max = sums.length - 1; at("time").value = t; at("tick").textContent = t;
    at("play").textContent = running ? "Stop" : "Run";
    at("says").textContent = `Tick ${t}: ${sums[t]}. ${note}`;
  }
  function frame() {
    if (!running) return;
    if (!at("night")?.isConnected || !at("night").offsetParent) { running = false; return; }
    if (now() >= MOST) { running = false; note = "That is enough for tonight."; }
    else {
      const known = sums[now() + 1]; step();
      if (!note.includes("!") && !note.startsWith("From here")) note = known ? "The same number as the first time." : "";
    }
    draw(); requestAnimationFrame(frame);
  }
  let making;
  const ready = () => making ??= import("./moths.mjs").then(m => m.default()).then(m => { lib = m; anew(); draw(); })
    .catch(() => { at("says").textContent = "The world could not be loaded. From a file on your disk a browser does not allow it; from a web server it does."; });
  const act = {
    play: () => { running = !running; if (running) requestAnimationFrame(frame); },
    lamp: () => move(...[[.8, .3], [.2, .7], [.75, .75], [.25, .25]][places++ % 4]),
    anew: () => { running = false; anew(); },
    night: e => { const b = at("night").getBoundingClientRect(), H = b.height * 1.4; move(.5 + (e.clientX - b.left - b.width / 2) / H, (e.clientY - b.top) / b.height); },
  };
  document.addEventListener("click", async e => {
    if (!Object.hasOwn(act, e.target.id)) return;
    await ready(); if (lib) { act[e.target.id](e); draw(); }
  });
  document.addEventListener("input", async e => {
    if (e.target.id != "time") return;
    const to = +e.target.value; await ready(); running = false; go(to); draw();
  });
  const opened = () => { if (location.hash == "#same") ready(); };
  addEventListener("hashchange", opened); opened();
})();
