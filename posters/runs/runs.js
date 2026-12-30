// The host of topic "same": rain.ent as WebAssembly (rain.mjs, made by
// `ent build --shared --web rain.ent host.c -o rain.mjs`). What rain.py does.
(() => {
  const at = id => document.getElementById(id), STEPS = 1000, SHOWN = 2500;
  let lib, world, height, step = 0, spent = 0, running = false, making;
  function draw() {
    const box = at("sky"), pen = box.getContext("2d"), all = height();
    pen.fillStyle = "#e3f0f3"; pen.fillRect(0, 0, box.width, box.height);
    pen.fillStyle = "#0a6b86";
    // Every 397th drop, so that they come from all over the sky.
    for (let i = 0; i < SHOWN; i++) pen.fillRect((i * 397 % 1000) / 1000 * box.width, (1 - all[i * 397] / 997) * box.height, 2, 6);
  }
  function fresh() {
    if (world) lib._rain_free(world);
    world = lib._rain_new(); step = 0; spent = 0;
    height = () => new Float32Array(lib.HEAPU8.buffer, lib._rain_height(world), 1000000);
  }
  function go() {
    if (!at("sky").offsetParent) { running = false; return; }
    const from = performance.now();
    while (step < STEPS && performance.now() - from < 12) { lib._rain_step(world); step++; }
    spent += performance.now() - from;
    draw();
    if (step < STEPS) { at("rains").textContent = `Step ${step} of ${STEPS}.`; requestAnimationFrame(go); return; }
    running = false; at("let").disabled = false;
    const print = String(lib._rain_print(world));
    at("rains").textContent = `A million drops, ${STEPS} steps, ${(spent / 1000).toFixed(2)} s in your browser. Fingerprint ${print}: ${print === "36369303393191069" ? "the same as everywhere else." : "not the one we have. Please tell us which browser this is."}`;
  }
  const ready = () => making ??= import("./rain.mjs").then(m => m.default()).then(m => { lib = m; fresh(); draw(); })
    .catch(() => { at("rains").textContent = "The rain could not be loaded. From a file on your disk a browser does not allow it; from a web server it does."; });
  document.addEventListener("click", async e => {
    if (e.target.id !== "let" || running) return;
    await ready(); if (!lib) return;
    fresh(); running = true; at("let").disabled = true; requestAnimationFrame(go);
  });
  const opened = () => { if (location.hash === "#same") ready(); };
  addEventListener("hashchange", opened); opened();
})();
