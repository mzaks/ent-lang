// The page around the game: page.ent as WebAssembly (page.mjs, made by
// `ent build --shared --web page.ent host.c -o page.mjs`). It hands over
// where the player points, 60 times a second, and draws what it gets back.
(() => {
  const at = id => document.getElementById(id), LENGTH = 3600;
  let lib, world, making, playing = false, replay = false, seed = 1, last = null, due = 0, hand = [320, 300];
  const say = t => { at("tells").textContent = t; }, honey = () => lib._game_honey(world);
  const score = h => Math.round(h * 10).toLocaleString("en");
  function draw() {
    const c = at("field").getContext("2d"), n = lib._game_count(), a = new Float32Array(lib.HEAPU8.buffer, lib._game_rows(), 256);
    const disc = (x, y, r, fill) => { c.beginPath(); c.arc(x, y, r, 0, 7); c.fillStyle = fill; c.fill(); };
    c.clearRect(0, 0, 640, 440); c.fillStyle = "#e3f0f3"; c.fillRect(0, 0, 640, 400);
    disc(320, 372, 26, "#d9a400"); c.fillStyle = "#15191c"; c.fillRect(313, 374, 14, 14);
    for (let i = 0; i < n; i++) {
      const [kind, x, y, nectar] = a.subarray(i * 4, i * 4 + 4);
      if (kind === 0) { const r = 4 + nectar * 5; for (let k = 0; k < 5; k++) disc(x + Math.cos(k * 1.257) * r, y + Math.sin(k * 1.257) * r, r * .72, "#d1431c"); disc(x, y, r * .7, "#fff5da"); }
      else { disc(x - 4, y - 8, 5, "#fff"); disc(x + 4, y - 8, 5, "#fff"); c.beginPath(); c.ellipse(x, y, 12, 6, 0, 0, 7); c.fillStyle = "#15191c"; c.fill(); }
    }
    const x = lib._game_x(world), y = lib._game_y(world), r = 7 + lib._game_load(world), dizzy = lib._game_dizzy(world) > 0;
    disc(x - 5, y - r, 6, "#fff"); disc(x + 5, y - r, 6, "#fff"); disc(x, y, r, dizzy ? "#9aa4a9" : "#f0c000");
    c.fillStyle = "#15191c"; c.fillRect(x - r * .75, y - 2.5, r * 1.5, 2); c.fillRect(x - r * .75, y + 2, r * 1.5, 2);
    c.font = "600 20px Barlow"; c.fillText("honey " + score(honey()), 12, 428);
    const left = 1 - lib._game_tick(world) / LENGTH; c.fillStyle = "#d5dde0"; c.fillRect(200, 414, 428, 14); c.fillStyle = "#0a6b86"; c.fillRect(200, 414, 428 * left, 14);
  }
  function frame(now) {
    if (!playing || location.hash !== "#play") { playing = false; return; }
    if (now - due > 200) due = now;               // (the page was away)
    while (due <= now && lib._game_tick(world) < LENGTH) { lib._game_turn(world, hand[0], hand[1]); due += 1000 / 60; }
    draw();
    if (lib._game_tick(world) < LENGTH) { requestAnimationFrame(frame); return; }
    playing = false;
    if (replay) say(honey() === last ? `The same game, the same ${score(last)} honey, to the last bit. The program had nothing but 3,600 places of your hand.` : "Another result. That should not be: please tell us.");
    else { last = honey(); say(`The minute is over: ${score(last)} honey. Now let it be shown again.`); }
    at("again").disabled = last === null;
  }
  const ready = () => making ??= import("./page.mjs").then(m => m.default()).then(m => { lib = m; world = lib._game_new(); lib._game_start(world, 0, seed); draw(); })
    .catch(() => { making = null; say("The program could not be loaded. From a file on your disk a browser does not allow it; from a web server it does."); });
  function start(again) {
    replay = again; if (!again) { seed++; last = null; }
    lib._game_start(world, again ? 1 : 0, seed); at("again").disabled = true;
    say(again ? "This is your game once more. Nobody is steering." : "Go! Drink from the red flowers, bring it to the yellow hive, and keep away from the wasps.");
    due = performance.now(); if (!playing) { playing = true; requestAnimationFrame(frame); }
  }
  const point = e => { const r = at("field").getBoundingClientRect(); hand = [Math.max(0, Math.min(640, (e.clientX - r.left) / r.width * 640)), Math.max(0, Math.min(400, (e.clientY - r.top) / r.height * 440))]; };
  document.addEventListener("pointermove", e => { if (location.hash === "#play") point(e); });
  document.addEventListener("pointerdown", e => { if (e.target.id === "field") point(e); });
  document.addEventListener("click", async e => {
    if (e.target.id !== "go" && e.target.id !== "again") return;
    await ready(); if (lib) start(e.target.id === "again");
  });
  const opened = () => { if (location.hash === "#play") ready(); };
  addEventListener("hashchange", opened); opened();
})();
