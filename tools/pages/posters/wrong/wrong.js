// The host of topic "gone": post.ent as WebAssembly (post.mjs, made by
// `ent build --shared --web post.ent host.c -o post.mjs`). It draws what
// is there, and hands on what the reader does. Where the program stops,
// it shows what the program said.
(() => {
  const at = id => document.getElementById(id);
  let lib, world, making, up = true, stopped = false, running = false, said = [];
  const mail = (x, y, hot) => `<g transform="translate(${x - 13} ${y - 9})"><rect width="26" height="18" fill="#fff" stroke="${hot ? "#d1431c" : "#15191c"}" stroke-width="2"/><path d="M0 0L13 10L26 0" fill="none" stroke="${hot ? "#d1431c" : "#15191c"}" stroke-width="2"/></g>`;
  const word = (x, y, t, f = "#15191c", a = "middle") => `<text x="${x}" y="${y}" text-anchor="${a}" style="font: 600 15px Barlow" fill="${f}">${t}</text>`;
  function draw(things) {
    const houses = new Map(things.filter(t => t.kind === 0).map(t => [t.nr, t]));
    let g = `<path d="M20 130V190H100V130L60 100Z" fill="#15191c"/>` + word(60, 165, "post", "#fff");
    for (let i = 0; i < 6; i++) {
      const x = 360 + i % 2 * 190, y = 50 + (i / 2 | 0) * 100, path = `M${x - 28} ${y - 6}V${y + 32}H${x + 28}V${y - 6}L${x} ${y - 32}Z`;
      g += houses.has(i) ? `<g data-house="${i}" style="cursor: pointer"><path d="${path}" fill="#5b9db0"/>${word(x, y + 18, i + 1, "#fff")}</g>`
        : `<path d="${path}" fill="none" stroke="#aab4b9" stroke-width="2" stroke-dasharray="5 5"/>`;
    }
    const waiting = things.filter(t => t.kind === 3), given = things.filter(t => t.kind === 4);
    for (const t of things) if (t.kind === 1 || t.kind === 2) g += mail(t.x, t.y, t.kind === 2);
    if (waiting.length) g += word(20, 226, `${waiting.length} waiting${waiting.some(t => t.nr) ? ", tried " + Math.max(...waiting.map(t => t.nr)) + "×" : ""}`, "#15191c", "start");
    if (given.length) g += word(20, 248, `${given.length} given up`, "#d1431c", "start");
    at("town").innerHTML = g;
  }
  function tick() {
    const n = lib._post_tick(world), all = new Float32Array(lib.HEAPU8.buffer, lib._post_shown(), n * 4), things = [];
    for (let i = 0; i < n; i++) things.push({ kind: all[i * 4], x: all[i * 4 + 1], y: all[i * 4 + 2], nr: all[i * 4 + 3] });
    return things;
  }
  function tell(things) {
    const air = things.filter(t => t.kind === 1 || t.kind === 2).length;
    at("tells").textContent = `${lib._post_arrived(world)} arrived, ${lib._post_came_back(world)} came back, ${air} in the air (room for 8).`;
  }
  // As long as something is on its way or waits.
  function step() {
    if (!running) return;
    let things;
    try { things = tick(); } catch (e) {
      running = false; stopped = true;
      at("tells").innerHTML = `<b>The program has stopped:</b> <code></code>`;
      at("tells").querySelector("code").textContent = said.join(" ") || String(e);
      at("again").hidden = false;
      return;
    }
    draw(things); tell(things);
    if (things.some(t => t.kind >= 1 && t.kind <= 3)) requestAnimationFrame(step); else running = false;
  }
  const go = () => { if (!running && !stopped) { running = true; requestAnimationFrame(step); } };
  async function start() {
    const m = await import("./post.mjs");
    said = [];
    lib = await m.default({ printErr: t => said.push(t) });
    world = lib._post_new(); lib._post_line(up); stopped = false;
    at("again").hidden = true;
    draw(tick());
  }
  const ready = () => making ??= start().catch(() => { making = null; at("tells").textContent = "The program could not be loaded. From a file on your disk a browser does not allow it; from a web server it does."; });
  document.addEventListener("click", async e => {
    const id = e.target.id, house = e.target.closest?.("#town [data-house]");
    if (!house && !["six", "line", "build", "again"].includes(id)) return;
    await ready(); if (!lib) return;
    if (id === "again") { running = false; making = null; await ready(); at("tells").textContent = "A new world. Send six letters."; return; }
    if (stopped) return;
    if (id === "six") lib._post_letters(world, 6);
    else if (id === "build") lib._post_build(world);
    else if (id === "line") { up = !up; e.target.setAttribute("aria-pressed", !up); lib._post_line(up); }
    else lib._post_tear(world, +house.dataset.house);
    go();
  });
  const opened = () => { if (location.hash === "#gone") ready(); };
  addEventListener("hashchange", opened); opened();
})();
