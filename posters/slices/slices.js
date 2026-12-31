// The host of topic "stop": view.ent as WebAssembly (view.mjs, made by
// `ent build --shared --web view.ent host.c -o view.mjs`). In every picture
// of the screen it asks for one frame and notes how long that took.
(() => {
  const at = id => document.getElementById(id), BUDGET = [10000, 100000, 1000000, 4194304];
  let lib, world, making, running = false, budget = 100000, search = null, times = [], turn = 0, after_it = 20;
  const say = t => { at("tells").textContent = t; };
  function paint() {
    const from = lib._slice_picture(world);
    at("map").getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(lib.HEAPU8.buffer.slice(from, from + 262144)), 256, 256), 0, 0);
  }
  function bars() {
    at("bars").innerHTML = `<path d="M0 40H480" stroke="#d1431c" stroke-width="2" stroke-dasharray="6 5"/><text x="4" y="34" style="font: 600 13px Barlow" fill="#d1431c">16.7 ms</text>`
      + times.map((t, i) => { const h = Math.min(98, Math.max(1.5, t * 60 / 16.7)); return `<rect x="${i * 6}" y="${100 - h}" width="4.5" height="${h}" fill="${t > 16.7 ? "#d1431c" : "#5b9db0"}"/>`; }).join("");
  }
  function frame() {
    if (location.hash !== "#stop") { running = false; return; }
    const before = lib._slice_next(world), start = performance.now();
    lib._slice_frame(world);
    const took = performance.now() - start, after = lib._slice_next(world);
    // (The bars stand still a moment after a search, so one can look at them.)
    if (search || after_it-- > 0) { times.push(took); if (times.length > 80) times.shift(); }
    at("ball").setAttribute("cx", 14 + lib._slice_ball(world) * 452 / 600);
    bars();
    if (search) {
      if (after !== before || search.frames === 0) { search.frames++; search.longest = Math.max(search.longest, took); if (turn++ % 3 === 0) paint(); }
      else {
        paint();
        say(`${after.toLocaleString("en")} places in ${search.frames} ${search.frames === 1 ? "frame" : "frames"}. The longest frame took ${search.longest.toFixed(1)} ms. The farthest place is ${lib._slice_farthest(world).toLocaleString("en")} steps away.`);
        search = null; after_it = 20;
      }
    }
    requestAnimationFrame(frame);
  }
  function ask(x, y) {
    // (Not on a wall: those are where a room of 128 ends.)
    const inside = v => { v = Math.min(2046, Math.max(1, v)); return v % 128 === 0 ? v + 1 : v; };
    lib._slice_budget(world, budget); lib._slice_ask(world, inside(x), inside(y));
    search = { frames: 0, longest: 0 }; say("Searching ..");
  }
  const mark = () => document.querySelectorAll("[data-budget]").forEach(b => b.setAttribute("aria-pressed", +b.dataset.budget === budget));
  const ready = () => making ??= import("./view.mjs").then(m => m.default()).then(m => { lib = m; world = lib._slice_new(); lib._slice_frame(world); paint(); bars(); mark(); })
    .catch(() => { making = null; say("The program could not be loaded. From a file on your disk a browser does not allow it; from a web server it does."); });
  const go = () => { if (lib && !running) { running = true; requestAnimationFrame(frame); } };
  let spot = [1000, 1000];
  document.addEventListener("click", async e => {
    const b = e.target.closest?.("[data-budget]"), map = e.target.id === "map";
    if (!b && !map) return;
    await ready(); if (!lib) return; go();
    if (b) { budget = +b.dataset.budget; mark(); }
    else { const r = e.target.getBoundingClientRect(); spot = [(e.clientX - r.left) / r.width * 2048 | 0, (e.clientY - r.top) / r.height * 2048 | 0]; }
    ask(...spot);
  });
  const opened = () => { if (location.hash === "#stop") ready().then(go); };
  addEventListener("hashchange", opened); opened();
})();
