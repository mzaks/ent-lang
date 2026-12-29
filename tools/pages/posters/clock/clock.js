// The host of topic "land": lander.ent as WebAssembly (lander.mjs, made by
// `ent build --shared --web lander.ent -o lander.mjs`). What fly.py does.
(() => {
  const at = id => document.getElementById(id), N = 1000;
  let lib, world, height, speed, engine, ticks = 0, kept = null, running = false;
  // (The views are made anew where the memory has grown.)
  const field = name => new Float32Array(lib.HEAPU8.buffer, lib["_lander_" + name](world), N);
  const look = () => { height = field("height"); speed = field("speed"); engine = field("engine"); };
  const down = () => height.every(h => h <= 0);

  function tick() {
    const brake = at("brake").value / 10;
    for (let i = 0; i < N; i++)
      engine[i] = speed[i] < Math.fround(-Math.sqrt(2 * brake * height[i])) ? 1 : 0;
    lib._lander_step(world);
    ticks++;
    look();
  }
  function draw() {
    const c = at("moon"), g = c.getContext("2d");
    g.fillStyle = "#102b37"; g.fillRect(0, 0, c.width, c.height);
    g.fillStyle = "#78d4ce"; g.fillRect(0, c.height - 4, c.width, 4);
    let flying = 0;
    for (let i = 0; i < N; i++) {
      if (height[i] > 0) flying++;
      g.fillStyle = height[i] > 0 && engine[i] ? "#ff774c" : "#fff5da";
      g.fillRect(i * c.width / N, c.height - 7 - height[i] / 1100 * (c.height - 14), 2, 3);
    }
    const hardest = Math.max(0, ...Array.from(speed, (s, i) => height[i] > 0 ? 0 : -s));
    at("says").textContent = `Tick ${ticks}. ${flying ? flying + " still in the air." : "All are down."}`
      + (flying < N ? ` The hardest touched the ground at ${hardest.toFixed(1)} m/s.` : "");
    at("run").textContent = running ? "Stop" : "Run";
  }
  function fresh() {
    if (world) lib._lander_free(world);
    world = lib._lander_new(); ticks = 0; look();
  }
  let making;
  const ready = () => making ??= import("./lander.mjs").then(m => m.default()).then(m => { lib = m; fresh(); draw(); })
    .catch(() => { at("says").textContent = "The world could not be loaded. From a file on your disk a browser does not allow it; from a web server it does."; });
  function go() {
    if (!running) return;
    if (!at("moon")?.isConnected || !at("moon").offsetParent) { running = false; return; }
    tick(); if (down()) running = false; draw(); requestAnimationFrame(go);
  }
  const act = {
    tick: () => { running = false; tick(); },
    run: () => { running = !running && !down(); if (running) requestAnimationFrame(go); },
    keep: () => { kept = [height, speed, engine].map(a => a.slice()).concat(ticks); at("back").disabled = false; },
    back: () => { height.set(kept[0]); speed.set(kept[1]); engine.set(kept[2]); ticks = kept[3]; },
    new: () => { running = false; fresh(); },
  };
  document.addEventListener("click", async e => {
    const id = e.target.id;
    if (!Object.hasOwn(act, id)) return;
    await ready(); if (!lib) return;
    act[id](); draw();
  });
  document.addEventListener("input", e => { if (e.target.id == "brake") at("how").textContent = (e.target.value / 10).toFixed(1); });
  const opened = () => { if (location.hash == "#land") ready(); };
  addEventListener("hashchange", opened); opened();
})();
