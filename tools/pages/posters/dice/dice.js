// The host of topic "more": dice.ent as WebAssembly (dice.mjs, made by
// `ent build --shared --web dice.ent host.c -o dice.mjs`). Two tables play
// the same game; at the second one the reader may change something.
(() => {
  const at = id => document.getElementById(id), N = 24;
  const PIPS = { 1: [4], 2: [2, 6], 3: [2, 4, 6], 4: [0, 2, 6, 8], 5: [0, 2, 4, 6, 8], 6: [0, 2, 3, 5, 6, 8] };
  let lib, plain, other, round = 0, twice = -1, back = false, making, changed = [0, 0];
  const field = (w, name) => new Int32Array(lib.HEAPU8.buffer, lib["_dice_" + name](w), N);
  function die(face, i, hot) {
    const x = i % 12 * 34 + 2, y = Math.floor(i / 12) * 34 + 2;
    return `<rect x="${x}" y="${y}" width="29" height="29" rx="5" fill="${hot ? "#d1401a" : "#fff"}" stroke="#14181b" stroke-width="1.5"/>`
      + PIPS[face].map(p => `<circle cx="${x + 7 + p % 3 * 7.5}" cy="${y + 7 + Math.floor(p / 3) * 7.5}" r="2.6" fill="${hot ? "#fff" : "#14181b"}"/>`).join("");
  }
  function draw() {
    for (const [k, name] of ["shared", "own"].entries()) {
      const a = field(plain, name), b = field(other, name);
      at("t" + name).innerHTML = round ? Array.from(b, (f, i) => die(f, i, f !== a[i])).join("") : "";
      at("n" + name).textContent = round ? `${changed[k]} of ${round * N} throws are not what they were` : "";
    }
    at("rolls").textContent = !round ? "Throw the dice." : `Round ${round}.` + (twice >= 0 ? ` Player ${twice} threw once more.` : "") + (back ? " The last player begins." : "");
  }
  function fresh() {
    if (plain) { lib._dice_free(plain); lib._dice_free(other); }
    plain = lib._dice_new(N); other = lib._dice_new(N); round = 0; changed = [0, 0]; twice = -1; order();
  }
  function order() { field(other, "place").forEach((_, i, a) => a[i] = back ? N - 1 - i : i); }
  function play(more) {
    const m = new Uint8Array(lib.HEAPU8.buffer, lib._dice_more(other), N);
    twice = more; if (more >= 0) m[more] = 1;
    lib._dice_round(plain); lib._dice_round(other); round++;
    new Uint8Array(lib.HEAPU8.buffer, lib._dice_more(other), N).fill(0);
    for (const [k, name] of ["shared", "own"].entries()) { const a = field(plain, name), b = field(other, name); for (let i = 0; i < N; i++) changed[k] += a[i] !== b[i]; }
  }
  const ready = () => making ??= import("./dice.mjs").then(m => m.default()).then(m => { lib = m; fresh(); draw(); })
    .catch(() => { at("rolls").textContent = "The dice could not be loaded. From a file on your disk a browser does not allow it; from a web server it does."; });
  const act = { throw: () => play(-1), once: () => play(7), turn: () => { back = !back; order(); play(-1); }, again: () => { back = false; fresh(); } };
  document.addEventListener("click", async e => {
    if (!Object.hasOwn(act, e.target.id)) return;
    await ready(); if (!lib) return;
    act[e.target.id](); draw();
  });
  const opened = () => { if (location.hash === "#more") ready(); };
  addEventListener("hashchange", opened); opened();
})();
